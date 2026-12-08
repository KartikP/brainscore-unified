"""Score rows of the reference table again and compare them with the table (a maintainer tool).

    python tools/score_regression.py --tier small|medium|large [--rows <id>,...]
        [--pairs <subject>:<benchmark>,...] [--machine <type>] [--lanes <n>]
        --output <json> [--require-bit-for-bit]

The rows of a tier are in ``tests/fixtures/regression-tiers.json``; a row id is
``<kind>:<subject>:<benchmark>`` of ``tests/fixtures/reference-scores.json``. Without
``--rows`` and ``--pairs`` the command scores the tier's rows of the machine type
``--machine`` (default ``g5.4xlarge``). ``--rows`` and ``--pairs`` replace that selection
(the tier still gives the budget and the lanes). ``--pairs`` names pairs that the table does
not hold: each is scored and ``reported`` with its full-digit value (the first run of a new
row). The ``planned`` entries of a tier are listed in the output, not run.

Each row is scored in a new process with a new, empty result store (``RESULTCACHING_HOME``
is a new folder, removed after the row), as the runs of the table did. ``--lanes <n>``
(default: the tier's) runs n lanes; each lane is its own sequence of row processes, and each
row runs once. The thread record of each row is in the output.

Comparison: a ``reference`` row uses ``brainscore_core.environment_check.bit_for_bit_comparable``
between the row's environment (fingerprint and accelerator of its environment, the row's
``math_threads``) and the new score. The code commits are the code under test, so the
reference side takes the commits of the new score: the rule then requires them all known.
A comparable row is ``equal`` only when the two values are equal bit for bit, else
``different``; a row that is not comparable is ``not_comparable``, never ``equal``.
A ``production`` row with ``match`` true is compared as the slow test of the table does:
``|new - production_baseline| < tolerance`` gives ``within_tolerance``, else ``different``.
A row of mode ``report`` and a pair are scored and ``reported``; they never change the exit code.

Exit codes: 0 no difference; 1 a compared row is ``different`` or ``error``; 2 usage or setup
error (nothing is scored); 3 with ``--require-bit-for-bit``, a reference row is
``not_comparable`` (1 wins over 3). One failed row does not stop the other rows.

This file is not part of the ``brainscore`` package and not a public name.
"""
import argparse
import json
import queue
import threading
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Callable, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / 'tests' / 'fixtures' / 'reference-scores.json'
TIERS = ROOT / 'tests' / 'fixtures' / 'regression-tiers.json'
TIER_NAMES = ('small', 'medium', 'large')
STATUSES = ('equal', 'within_tolerance', 'different', 'not_comparable', 'reported', 'error')
DEFAULT_MACHINE = 'g5.4xlarge'
EXIT_OK, EXIT_DIFFERENT, EXIT_USAGE, EXIT_NOT_COMPARABLE = 0, 1, 2, 3


class SetupError(Exception):
    """A usage or setup error found before any row is scored (exit 2)."""


def row_id(row: dict) -> str:
    return f"{row['kind']}:{row['subject']}:{row['benchmark']}"


def comparable_row(row: dict) -> bool:
    """A row this tool can compare: every reference row, and a production row with ``match`` true."""
    if row['kind'] == 'reference':
        return True
    return row.get('match') is True and row.get('production_baseline') is not None


def load_table(path: Path = TABLE) -> dict:
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError) as error:
        raise SetupError(f'cannot read the table {path}: {error}')


def load_tiers(path: Path = TIERS) -> dict:
    try:
        return json.loads(Path(path).read_text())['tiers']
    except (OSError, ValueError, KeyError) as error:
        raise SetupError(f'cannot read the tiers {path}: {error}')


def _check(table: dict, tiers: dict) -> Dict[str, dict]:
    """``{id: tier entry}`` of every tier row; raises ``SetupError`` for a row of no comparison rule."""
    by_id = {row_id(row): row for row in table['scores']}
    entries = {}
    for name, tier in tiers.items():
        for entry in tier['rows']:
            row = by_id.get(entry['id'])
            if row is None:
                raise SetupError(f'tier {name}: row id not in the table: {entry["id"]}')
            if entry['mode'] not in ('compare', 'report'):
                raise SetupError(f'tier {name}: unknown mode {entry["mode"]!r} of {entry["id"]}')
            if entry['mode'] == 'compare' and not comparable_row(row):
                raise SetupError(f'tier {name}: {entry["id"]} has no comparison rule; give it mode report')
            entries[entry['id']] = entry
    return entries


def select_rows(table: dict, tiers: dict, tier: str, rows: Optional[List[str]] = None,
                pairs: Optional[List[str]] = None, machine: str = DEFAULT_MACHINE) -> List[dict]:
    """The rows to score, in order, each a table row (or a pair) with ``id`` and ``mode``.

    Raises ``SetupError`` for an unknown or repeated id, a row without a comparison rule
    that is not in a tier, a pair that the table holds, or an empty selection.
    """
    if tier not in tiers:
        raise SetupError(f'tier {tier!r} is not in the tiers file')
    by_id = {row_id(row): row for row in table['scores']}
    entries = _check(table, tiers)
    if rows is None and pairs is None:
        rows = [entry['id'] for entry in tiers[tier]['rows'] if entry['machine'] == machine]
    selected = []
    unknown = [identifier for identifier in rows or [] if identifier not in by_id]
    if unknown:
        raise SetupError(f'row ids not in the table: {", ".join(unknown)}')
    for identifier in rows or []:
        mode = entries[identifier]['mode'] if identifier in entries else 'compare'
        seconds = entries[identifier]['seconds'] if identifier in entries else None
        if mode == 'compare' and not comparable_row(by_id[identifier]):
            raise SetupError(f'{identifier} has no comparison rule (a production row without match true)')
        selected.append(dict(by_id[identifier], id=identifier, mode=mode, seconds=seconds))
    held = {(row['subject'], row['benchmark']) for row in table['scores']}
    for pair in pairs or []:
        subject, _, benchmark = pair.partition(':')
        if not subject or not benchmark:
            raise SetupError(f'a pair is <subject>:<benchmark>, not {pair!r}')
        if (subject, benchmark) in held:
            raise SetupError(f'the table holds the pair {pair}: use --rows')
        selected.append({'id': f'pair:{pair}', 'kind': 'pair', 'subject': subject,
                         'benchmark': benchmark, 'value': None, 'mode': 'report'})
    if not selected:
        raise SetupError(f'no row selected (tier {tier}, machine {machine})')
    if len({row['id'] for row in selected}) != len(selected):
        raise SetupError('a row id is given more than once')
    return selected


def compare(row: dict, environments: dict, scored: dict) -> dict:
    """The status of one scored row. ``scored`` has ``value_hex``, ``software`` and ``code_commits``."""
    from brainscore_core.environment_check import bit_for_bit_comparable
    new = float.fromhex(scored['value_hex'])
    if row['mode'] == 'report':
        return {'status': 'reported', 'comparable': False}
    if row['kind'] == 'reference':
        environment = environments.get(row['environment']) or {}
        reference = {'software': {'environment_fingerprint': environment.get('fingerprint'),
                                  'accelerator': environment.get('accelerator'),
                                  'math_threads': row.get('math_threads')},
                     'code_commits': scored.get('code_commits')}
        comparable = bit_for_bit_comparable(reference, scored)
        if not comparable:
            status = 'not_comparable'
        else:
            status = 'equal' if new.hex() == float(row['value']).hex() else 'different'
        return {'status': status, 'comparable': comparable}
    within = math.isfinite(new) and abs(new - row['production_baseline']) < row['tolerance']
    return {'status': 'within_tolerance' if within else 'different', 'comparable': False}


def _child_score(subject: str, benchmark: str, result_path: str) -> int:
    """Score one pair in this process and write the result (the new process of ``score_in_process``)."""
    try:
        import brainscore
        score = brainscore.score(subject, benchmark)
        result = {'value_hex': float(score).hex(),
                  'score_runtime_sec': score.attrs.get('runtime_sec'),
                  'software': dict(score.attrs.get('software') or {}),
                  'code_commits': dict(score.attrs.get('code_commits') or {})}
        code = 0
    except BaseException as error:  # the parent records the row as an error
        traceback.print_exc()
        result, code = {'error': f'{type(error).__name__}: {error}'}, 1
    Path(result_path).write_text(json.dumps(result))
    return code


def score_in_process(row: dict) -> dict:
    """Score one row in a new process with a new, empty result store. Raises on any failure."""
    work = Path(tempfile.mkdtemp(prefix='score-regression-'))
    try:
        store, result_path = work / 'store', work / 'result.json'
        store.mkdir()
        env = dict(os.environ, RESULTCACHING_HOME=str(store))
        completed = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), '--score-one',
             row['subject'], row['benchmark'], str(result_path)], env=env, check=False)
        result = json.loads(result_path.read_text()) if result_path.is_file() else {}
        if 'error' in result:
            raise RuntimeError(result['error'])
        if completed.returncode != 0 or 'value_hex' not in result:
            raise RuntimeError(f'the scoring process ended with exit code {completed.returncode}')
        return result
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _run_row(row: dict, environments: dict, scorer: Callable[[dict], dict], lane: int) -> dict:
    value = row.get('value')
    entry = {'id': row['id'], 'kind': row['kind'], 'mode': row['mode'], 'lane': lane,
             'table_value': value, 'table_value_hex': None if value is None else float(value).hex(),
             'new_value': None, 'tolerance': row.get('tolerance'), 'status': 'error', 'comparable': False,
             'expected_seconds': row.get('seconds')}
    start = time.monotonic()
    try:
        scored = scorer(row)
        entry['new_value'] = scored['value_hex']
        entry['new_value_decimal'] = repr(float.fromhex(scored['value_hex']))
        entry.update(compare(row, environments, scored))
        entry['score_runtime_sec'] = scored.get('score_runtime_sec')
        entry['software'] = {key: (scored.get('software') or {}).get(key)
                             for key in ('environment_fingerprint', 'accelerator', 'math_threads')}
        entry['code_commits'] = scored.get('code_commits')
    except Exception as error:
        entry['status'], entry['error'] = 'error', f'{type(error).__name__}: {error}'
    entry['runtime_sec'] = round(time.monotonic() - start, 2)
    print(f"{entry['status']:>16}  {entry['runtime_sec']:>9.1f}s  lane {lane}  {entry['id']}", flush=True)
    return entry


def run_rows(rows: List[dict], environments: dict, scorer: Callable[[dict], dict], lanes: int = 1) -> List[dict]:
    """Score the rows in ``lanes`` lanes; each lane takes the next row that no lane has taken."""
    waiting = queue.Queue()
    for index, row in enumerate(rows):
        waiting.put((index, row))
    results: List[Optional[dict]] = [None] * len(rows)

    def lane(number: int) -> None:
        while True:
            try:
                index, row = waiting.get_nowait()
            except queue.Empty:
                return
            results[index] = _run_row(row, environments, scorer, number)
    threads = [threading.Thread(target=lane, args=(number,)) for number in range(max(1, min(lanes, len(rows))))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return results


def exit_code(results: List[dict], require_bit_for_bit: bool) -> int:
    compared = [entry for entry in results if entry['mode'] == 'compare']
    if any(entry['status'] in ('different', 'error') for entry in compared):
        return EXIT_DIFFERENT
    if require_bit_for_bit and any(entry['kind'] == 'reference' and entry['status'] == 'not_comparable'
                                   for entry in compared):
        return EXIT_NOT_COMPARABLE
    return EXIT_OK


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Score rows of the reference table again and compare.')
    parser.add_argument('--tier', choices=TIER_NAMES, required=True)
    parser.add_argument('--rows', help='comma-separated row ids <kind>:<subject>:<benchmark>')
    parser.add_argument('--pairs', help='comma-separated pairs <subject>:<benchmark> that the table does not hold')
    parser.add_argument('--machine', default=DEFAULT_MACHINE, help='score only the tier rows of this machine type')
    parser.add_argument('--lanes', type=int, help="number of lanes (default: the tier's lanes)")
    parser.add_argument('--output', required=True, help='path of the output JSON')
    parser.add_argument('--require-bit-for-bit', action='store_true',
                        help='exit 3 when a reference row is not comparable bit for bit')
    return parser


def main(argv: Optional[List[str]] = None, scorer: Optional[Callable[[dict], dict]] = None,
         table_path: Path = TABLE, tiers_path: Path = TIERS) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ['--score-one'] and len(argv) == 4:
        return _child_score(*argv[1:])
    try:
        args = _parser().parse_args(argv)
    except SystemExit as error:
        return EXIT_USAGE if error.code else EXIT_OK
    try:
        table, tiers = load_table(table_path), load_tiers(tiers_path)
        requested, pairs = (None if text is None else [item.strip() for item in text.split(',') if item.strip()]
                            for text in (args.rows, args.pairs))
        if requested == [] or pairs == []:
            raise SetupError('--rows or --pairs names nothing')
        rows = select_rows(table, tiers, args.tier, requested, pairs, args.machine)
        lanes = tiers[args.tier].get('lanes', 1) if args.lanes is None else args.lanes
        if lanes < 1:
            raise SetupError('--lanes must be 1 or more')
        import brainscore_core.environment_check  # noqa: F401  (a setup error, before any scoring)
    except (SetupError, ImportError) as error:
        print(f'error: {error}', file=sys.stderr)
        return EXIT_USAGE
    planned = tiers[args.tier].get('planned', [])
    for item in planned:
        print(f"planned, not run: {item['name']} ({item.get('description')}, {item.get('machine')})", flush=True)
    start = time.monotonic()
    results = run_rows(rows, table['environments'], scorer or score_in_process, lanes)
    total = round(time.monotonic() - start, 2)
    first = next((entry for entry in results if 'software' in entry), {})
    code = exit_code(results, args.require_bit_for_bit)
    output = {
        'tier': args.tier,
        'selection': 'tier' if args.rows is None and args.pairs is None else 'rows',
        'machine': args.machine,
        'lanes': lanes,
        'budget_minutes': tiers[args.tier]['budget_minutes'],
        'code_commits': first.get('code_commits'),
        'environment_fingerprint': (first.get('software') or {}).get('environment_fingerprint'),
        'accelerator': (first.get('software') or {}).get('accelerator'),
        'math_threads': (first.get('software') or {}).get('math_threads'),
        'rows': results,
        'planned': [dict(item, status='planned, not run') for item in planned],
        'counts': {status: sum(entry['status'] == status for entry in results) for status in STATUSES},
        'total_runtime_sec': total,
        'within_budget': total <= tiers[args.tier]['budget_minutes'] * 60,
        'require_bit_for_bit': args.require_bit_for_bit,
        'exit_code': code,
    }
    Path(args.output).write_text(json.dumps(output, indent=2) + '\n')
    return code


if __name__ == '__main__':
    sys.exit(main())

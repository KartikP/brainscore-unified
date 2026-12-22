"""Score rows of the reference table again and compare them with the table (a maintainer tool).

    python tools/score_regression.py --tier small|medium|large [--rows <id>,...]
        [--pairs <subject>:<benchmark>,...] [--machine <type>] [--lanes <n>]
        [--row-timeout-factor <f>] [--candidate-table <path>] [--store-root <dir>]
        --output <json> [--require-bit-for-bit | --baseline <result.json>]

Rows: the tier's rows of ``--machine`` in ``tests/fixtures/regression-tiers.json``, or the ids
``<kind>:<subject>:<benchmark>`` of ``--rows``; ``--pairs`` adds pairs the table does not hold
(``reported``) to the rows of ``--rows``. ``--rows`` or ``--pairs`` replaces the tier's rows: ``--pairs``
alone scores only its pairs. A new process first records the environment; with ``--require-bit-for-bit`` a
fingerprint or accelerator that differs from a selected reference row stops the run (exit 3,
nothing scored). A ``planned`` entry of a tier is printed as "planned, not run" and listed in the
result; it is never scored and never changes the exit code (a planned legacy row is scored only
with ``--pairs``). Each row is scored in a new process with a new, empty result store (a new
folder under ``--store-root``) and the machine's default threads (inherited thread-count
variables are removed), stopped after the larger of ``--row-timeout-factor`` times its ``seconds``
and ``MIN_ROW_TIMEOUT_SEC`` (3600 s when not measured) (``error``).
The lane plan is fixed: all ``gpu_heavy`` rows in lane 0, so that two of them never run at the
same time. In a run of more than one lane, a ``different`` row is run again alone after the
lanes end; that run gives the verdict, and ``lane_effect`` says whether the two values differ.

A reference row is compared when its fingerprint, accelerator and thread record are stated and
equal on both sides and all four commits of the code under test are known; the commits of the
code under test and of the stored runs are recorded, not compared. A ``not_comparable`` row states why in
``not_comparable_reasons`` ("first" is the stored measurement, "second" this run). A production row by its tolerance,
against ``production_baseline`` when ``match`` is true, else against ``value``. A production row
with ``exact`` (``value_hex``, ``environment``, ``math_threads``) on a machine comparable with it is
also equal bit for bit to ``exact.value_hex``; the result holds ``tolerance_verdict`` and
``exact_verdict`` (``not_checked`` with ``exact_reason`` otherwise). ``drift`` is the
new value minus ``value``; ``leaderboard_delta`` the new value minus ``production_baseline``.
``--candidate-table`` writes a copy of the table with the new value of each ``different`` row and,
in a stated environment, an ``exact`` from this run for each production row without one. The
status is compared first: a row's ``expected_status`` is ``value`` (default) or ``N/A``. A compared
row that expects a value and returns N/A or a value that is not finite is ``error``; a row that
expects ``N/A`` is ``equal`` when N/A and ``different`` with a value. No value that is not finite is
written. Exit codes: 0 no difference; 1 a compared row is ``different`` or
``error``; 2 usage or setup error; 3 with ``--require-bit-for-bit``, a reference row is
``not_comparable``.

``--baseline`` (mode ``rebuild``; else ``image``): the result of an image pass of the same rows and
code commits (else exit 2, nothing scored). Each row is compared with its baseline value, not with
the table: ``equal`` (same bits), ``drift`` (an absolute difference of at most the row's class: its
``rebuild_tolerance``, else ``REBUILD_LIMIT``), ``changed`` (above it) or ``error`` (no value in this
pass or in the baseline). The
result is a report: exit 0, or 1 when a row is ``error``. Not part of the ``brainscore`` package and not a public name.
"""
import argparse
import copy
import functools
import importlib.util
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path
from typing import Callable, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / 'tests' / 'fixtures' / 'reference-scores.json'
TIERS = ROOT / 'tests' / 'fixtures' / 'regression-tiers.json'
TIER_NAMES = ('small', 'medium', 'large')
EXPECTED_STATUSES = ('value', 'N/A')
STATUSES = ('equal', 'within_tolerance', 'different', 'not_comparable', 'reported', 'error')
DEFAULT_MACHINE = 'g5.4xlarge'
UNMEASURED_TIMEOUT_SEC = 3600
# Owner decision of 2026-12-08: the time limit of a measured row is never less than this; a row
# on a cold machine first downloads and unpacks its data.
MIN_ROW_TIMEOUT_SEC = 300
UNMEASURED_PLAN_SEC = 600  # the lane plan's estimate of a row that has no measured seconds
REBUILD_VERDICTS = ('equal', 'drift', 'changed', 'error')
# Owner decision of 2026-12-08: in a rebuild the class of a row does not exceed 0.001; a row
# without ``rebuild_tolerance`` has this class (reference and production rows alike).
REBUILD_LIMIT = 0.001
EXIT_OK, EXIT_DIFFERENT, EXIT_USAGE, EXIT_NOT_COMPARABLE = 0, 1, 2, 3
PACKAGES = ('brainscore_core', 'brainscore', 'brainscore_vision', 'brainscore_language')
THREAD_VARIABLES = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                    'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS')


class SetupError(Exception):
    """A usage or setup error found before any row is scored (exit 2)."""


def row_id(row: dict) -> str:
    return f"{row['kind']}:{row['subject']}:{row['benchmark']}"


def comparable_row(row: dict) -> bool:
    """A row this tool can compare: a reference row, a production row with ``match`` true, or
    a production row with a stated tolerance."""
    if row['kind'] == 'reference':
        return True
    return ((row.get('match') is True and row.get('production_baseline') is not None)
            or bool(row.get('tolerance')) or row.get('expected_status') == 'N/A')


def check_row_rules(row: dict, environments: dict) -> None:
    """Raise ``SetupError`` for an ``expected_status`` or an ``exact`` that the tool cannot use."""
    if row.get('expected_status', 'value') not in EXPECTED_STATUSES:
        raise SetupError(f'{row_id(row)}: expected_status must be one of {", ".join(EXPECTED_STATUSES)}')
    limit = row.get('rebuild_tolerance', 0.0)
    if isinstance(limit, bool) or not isinstance(limit, (int, float)) or not 0 <= limit <= REBUILD_LIMIT:
        raise SetupError(f'{row_id(row)}: rebuild_tolerance must be a number from 0 to {REBUILD_LIMIT}')
    exact = row.get('exact')
    if exact is None:
        return
    if row['kind'] != 'production':
        raise SetupError(f'{row_id(row)}: only a production row can state exact')
    try:
        valid = math.isfinite(float.fromhex(exact['value_hex'])) and isinstance(exact['math_threads'], str)
    except (KeyError, TypeError, ValueError):
        valid = False
    if not valid or exact.get('environment') not in environments:
        raise SetupError(f'{row_id(row)}: exact needs a finite value_hex, math_threads and a key of environments')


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
    """The rows to score, in order, each a table row (or a pair) with ``id``, ``mode`` and ``seconds``."""
    if tier not in tiers:
        raise SetupError(f'tier {tier!r} is not in the tiers file')
    by_id = {row_id(row): row for row in table['scores']}
    entries = _check(table, tiers)
    if rows is None and pairs is None:
        rows = [entry['id'] for entry in tiers[tier]['rows'] if entry['machine'] == machine]
    selected = []
    unknown = [identifier for identifier in rows or [] if identifier not in by_id]
    planned = {f"{item['subject']}:{item['benchmark']}" for tier_entry in tiers.values()
               for item in tier_entry.get('planned', []) if 'subject' in item}
    held_planned = [identifier for identifier in unknown if identifier.partition(':')[2] in planned]
    if held_planned:
        raise SetupError(f'planned legacy rows, not in the table: {", ".join(held_planned)}; '
                         'score one with --pairs <subject>:<benchmark>')
    if unknown:
        raise SetupError(f'row ids not in the table: {", ".join(unknown)}')
    for identifier in rows or []:
        mode = entries[identifier]['mode'] if identifier in entries else 'compare'
        seconds = entries[identifier]['seconds'] if identifier in entries else None
        if mode == 'compare' and not comparable_row(by_id[identifier]):
            raise SetupError(f'{identifier} has no comparison rule (a production row without match true or a tolerance)')
        check_row_rules(by_id[identifier], table.get('environments') or {})
        runs = by_id[identifier].get('runs')
        selected.append(dict(by_id[identifier], id=identifier, mode=mode, seconds=seconds,
                             gpu_heavy=bool(entries.get(identifier, {}).get('gpu_heavy')),
                             table_run_commits=None if not runs else
                             {run: (table.get('runs', {}).get(run) or {}).get('commits') for run in runs}))
    held = {(row['subject'], row['benchmark']) for row in table['scores']}
    for pair in pairs or []:
        subject, _, benchmark = pair.rpartition(':')   # a subject can hold ':', a benchmark does not
        if not subject or not benchmark:
            raise SetupError(f'a pair is <subject>:<benchmark>, not {pair!r}')
        if (subject, benchmark) in held:
            raise SetupError(f'the table holds the pair {pair}: use --rows')
        selected.append({'id': f'pair:{pair}', 'kind': 'pair', 'subject': subject,
                         'benchmark': benchmark, 'value': None, 'mode': 'report', 'gpu_heavy': False,
                         'table_run_commits': None})
    if not selected:
        raise SetupError(f'no row selected (tier {tier}, machine {machine})')
    if len({row['id'] for row in selected}) != len(selected):
        raise SetupError('a row id is given more than once')
    return selected


COMMITS_NOTE = ('The commits of the code under test and of the stored runs were recorded and were '
                'not compared. A reference row is compared when its environment fingerprint, accelerator '
                'and thread record are stated and equal, and all four commits of the code under test are known.')


def _software_projection(name: str, math_threads, environments: dict) -> dict:
    """The environment values of a stored measurement: the fingerprint and the accelerator of its environment
    ``name``, and its math threads."""
    environment = environments.get(name) or {}
    return {'environment_fingerprint': environment.get('fingerprint'),
            'accelerator': environment.get('accelerator'), 'math_threads': math_threads}


def _reference_software(row: dict, environments: dict) -> dict:
    """The environment values of a reference row's stored measurement."""
    return _software_projection(row['environment'], row.get('math_threads'), environments)


def same_environment(first: dict, second: dict, keys=('environment_fingerprint', 'accelerator', 'math_threads')) -> bool:
    """Whether each of ``keys`` is stated and equal in the two ``software`` mappings. The rule of
    ``bit_for_bit_differences`` for a subset of its keys, which that function does not take."""
    from brainscore_core.environment_check import UNAVAILABLE
    return all(isinstance(first.get(key), str) and 'not stated' not in first[key]
               and not first[key].startswith(UNAVAILABLE) and first[key] == second.get(key) for key in keys)


def _differences(stored: dict, scored: dict) -> List[str]:
    """Why a stored measurement (first) and a scored row (second) may not be compared bit for bit; empty when
    they may: the core rule for the environment (the stored commits are left out) and every commit of the code
    under test known."""
    from brainscore_core.environment_check import bit_for_bit_differences
    return [*bit_for_bit_differences({'software': stored}, {'software': scored.get('software') or {}},
                                     commits_left_out=PACKAGES),
            *(f'code_commits of {package}: not known for the code under test.'
              for package in _unknown_commits(scored.get('code_commits')))]


def _unknown_commits(code_commits) -> List[str]:
    return [package for package in PACKAGES
            if not (isinstance((code_commits or {}).get(package), str) and code_commits[package])]


def commits_known(code_commits) -> bool:
    """Whether the commit of each of the four packages is known."""
    return not _unknown_commits(code_commits)


def compare(row: dict, environments: dict, scored: dict) -> dict:
    """The status of one scored row. ``scored`` has ``value_hex``, ``software`` and ``code_commits``."""
    new = float.fromhex(scored['value_hex'])
    if row['mode'] == 'report':
        return {'status': 'reported', 'comparable': False}
    same = row['value'] is not None and new.hex() == float(row['value']).hex()
    if row['kind'] == 'reference':
        differences = _differences(_reference_software(row, environments), scored)
        if differences:
            return {'status': 'not_comparable', 'comparable': False, 'not_comparable_reasons': differences}
        return {'status': 'equal' if same else 'different', 'comparable': True}
    anchor = row['production_baseline'] if row.get('match') is True else row['value']
    within = math.isfinite(new) and abs(new - anchor) < row['tolerance']
    result = {'tolerance_verdict': 'within_tolerance' if within else 'different', 'comparable': False}
    exact = row.get('exact')
    if exact is None:
        result.update(exact_verdict='not_checked', exact_reason='the row states no exact value')
    elif differences := _differences(_exact_software(exact, environments), scored):
        result.update(exact_verdict='not_checked',
                      exact_reason=f"the machine is not comparable with exact: {' '.join(differences)}")
    else:
        result.update(comparable=True,
                      exact_verdict='equal' if new.hex() == float.fromhex(exact['value_hex']).hex() else 'different')
    if not within or result['exact_verdict'] == 'different':
        result['status'] = 'different'
    else:
        result['status'] = 'equal' if same or result['exact_verdict'] == 'equal' else 'within_tolerance'
    return result


def _exact_software(exact: dict, environments: dict) -> dict:
    """The environment values of a production row's ``exact`` measurement."""
    return _software_projection(exact['environment'], exact.get('math_threads'), environments)


def environment_mismatch(rows: List[dict], environments: dict, probed: dict) -> List[str]:
    """The compared reference rows whose fingerprint or accelerator differs from the probed one."""
    software = probed.get('software') or {}
    return [row['id'] for row in rows if row['kind'] == 'reference' and row['mode'] == 'compare'
            and not same_environment(_reference_software(row, environments), software,
                                     keys=('environment_fingerprint', 'accelerator'))]


def _child(argv: List[str]) -> int:
    """The new process: ``--probe <result>`` records the environment; ``--score-one <subject>
    <benchmark> <result>`` scores one pair. Both write a JSON result and never raise."""
    result_path = argv[-1]
    try:
        if argv[0] == '--probe':
            try:
                import torch  # noqa: F401  (the accelerator is read only when torch is imported)
            except ImportError:
                pass
            for package in PACKAGES:
                __import__(package)
            from brainscore_core.environment_check import _score_environment
            result = _score_environment()
        else:
            import brainscore
            import brainscore_core.environment_check  # noqa: F401  (imported before the score)
            score = brainscore.score(argv[1], argv[2])
            result = {'value_hex': float(score).hex(),
                      'score_runtime_sec': score.attrs.get('runtime_sec'),
                      'status': score.attrs.get('status'), 'reason': score.attrs.get('reason'),
                      'software': dict(score.attrs.get('software') or {}),
                      'code_commits': _code_commits()}
        code = 0
    except BaseException as error:  # the parent records the failure
        traceback.print_exc()
        result, code = {'error': f'{type(error).__name__}: {error}'}, 1
    Path(result_path).write_text(json.dumps(result))
    return code


def _code_commits() -> dict:
    """The commits of all four packages, read from each package's folder without an import
    (``importlib.util.find_spec``): a score states ``'not imported'`` for a package that it did not import."""
    from brainscore_core.environment_check import code_commit
    commits = {}
    for package in PACKAGES:
        try:
            spec = importlib.util.find_spec(package)
        except (ImportError, ValueError):
            spec = None
        origin = spec.origin if spec is not None and spec.has_location else None
        commits[package] = code_commit(Path(origin).resolve().parent) if origin else None
    return commits


def machine_record() -> dict:
    """The CPU model, the kernel version and the NVIDIA driver version of this machine
    (``not stated`` when unread)."""
    cpu = None
    try:
        cpu = next((line.split(':', 1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
                    if line.startswith('model name')), None)
    except OSError:
        pass
    driver = None
    try:
        driver = subprocess.check_output(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'],
                                         text=True, timeout=60).split()[0]
    except Exception:  # no NVIDIA driver, or no answer
        pass
    return {'cpu_model': cpu or platform.processor() or 'not stated',
            'kernel_version': platform.release() or 'not stated', 'nvidia_driver': driver or 'not stated'}


def _in_new_process(arguments: List[str], timeout: float, store: bool, store_root: Optional[str] = None) -> dict:
    """Run ``_child`` in a new process (with a new, empty result store when ``store``, in a new
    folder under ``store_root``, default the system temporary folder); raise on failure."""
    work = Path(tempfile.mkdtemp(prefix='score-regression-', dir=store_root))
    try:
        result_path = work / 'result.json'
        env = {key: value for key, value in os.environ.items() if key not in THREAD_VARIABLES}
        if store:
            (work / 'store').mkdir()
            env['RESULTCACHING_HOME'] = str(work / 'store')
            env.pop('RESULTCACHING_DISABLE', None)
        try:
            completed = subprocess.run([sys.executable, str(Path(__file__).resolve()), *arguments,
                                        str(result_path)], env=env, check=False, timeout=timeout)
        except subprocess.TimeoutExpired:
            raise RuntimeError(f'stopped at the time limit of {timeout:.0f} s')
        result = json.loads(result_path.read_text()) if result_path.is_file() else {}
        if 'error' in result:
            raise RuntimeError(result['error'])
        if completed.returncode != 0:
            raise RuntimeError(f'the process ended with exit code {completed.returncode}')
        return result
    finally:
        shutil.rmtree(work, ignore_errors=True)


def probe_environment() -> dict:
    """``software`` and ``code_commits`` of this environment, read in a new process."""
    return _in_new_process(['--probe'], timeout=UNMEASURED_TIMEOUT_SEC, store=False)


def row_timeout(row: dict, timeout_factor: float = 3.0) -> float:
    """The time limit of a row: the larger of the factor times its seconds and ``MIN_ROW_TIMEOUT_SEC``."""
    if not row.get('seconds'):
        return UNMEASURED_TIMEOUT_SEC
    return max(timeout_factor * row['seconds'], MIN_ROW_TIMEOUT_SEC)


def score_in_process(row: dict, timeout_factor: float = 3.0, store_root: Optional[str] = None) -> dict:
    """Score one row in a new process with a new, empty result store. Raises on any failure."""
    timeout = row_timeout(row, timeout_factor)
    result = _in_new_process(['--score-one', row['subject'], row['benchmark']], timeout=timeout, store=True,
                             store_root=store_root)
    if 'value_hex' not in result:
        raise RuntimeError('the scoring process wrote no value')
    return result


def _entry(row: dict, lane: Optional[int]) -> dict:
    value = row.get('value')
    return {'id': row['id'], 'kind': row['kind'], 'mode': row['mode'], 'lane': lane,
            'expected_status': row.get('expected_status', 'value'),
            'table_value': value, 'table_value_hex': None if value is None else float(value).hex(),
            'new_value': None, 'drift': None, 'leaderboard_delta': None, 'tolerance': row.get('tolerance'),
            'status': 'error', 'comparable': False, 'expected_seconds': row.get('seconds'), 'runtime_sec': None,
            'gpu_heavy': row.get('gpu_heavy', False), 'code_commits': None,
            'table_run_commits': row.get('table_run_commits')}


def _run_row(row: dict, environments: dict, scorer: Callable[[dict], dict], lane: int) -> dict:
    entry = _entry(row, lane)
    start = time.monotonic()
    try:
        scored = scorer(row)
        new = float.fromhex(scored['value_hex'])
        expect_na = row['mode'] == 'compare' and row.get('expected_status') == 'N/A'
        if expect_na and scored.get('status') == 'N/A':
            entry.update(status='equal', reason=f"N/A, as expected: {scored.get('reason')}")
        elif scored.get('status') == 'N/A' or not math.isfinite(new):
            entry['reason'] = f"{scored.get('status') or 'not finite'} ({scored['value_hex']}): {scored.get('reason')}"
            entry['status'] = 'error' if row['mode'] == 'compare' else 'reported'
            if entry['status'] == 'error':
                entry['error'] = entry['reason']
        else:
            entry.update(new_value=scored['value_hex'], new_value_decimal=repr(new),
                         drift=None if row.get('value') is None else new - row['value'])
            if row['kind'] == 'production' and row.get('production_baseline') is not None:
                entry['leaderboard_delta'] = new - row['production_baseline']
            if expect_na:
                entry.update(status='different', reason='N/A is expected; the row gave a value')
            else:
                entry.update(compare(row, environments, scored))
        entry['score_runtime_sec'] = scored.get('score_runtime_sec')
        entry['software'] = {key: (scored.get('software') or {}).get(key)
                             for key in ('environment_fingerprint', 'accelerator', 'math_threads')}
        entry['stored_math_threads'] = row.get('math_threads', (row.get('exact') or {}).get('math_threads'))
        entry['code_commits'] = scored.get('code_commits')
    except Exception as error:
        entry['status'], entry['error'] = 'error', f'{type(error).__name__}: {error}'
    entry['runtime_sec'] = round(time.monotonic() - start, 2)
    print(f"{entry['status']:>16}  {entry['runtime_sec']:>9.1f}s  lane {lane}  {entry['id']}"
          + ''.join(f'\n{"":>18}{reason}' for reason in entry.get('not_comparable_reasons', ())), flush=True)
    return entry


def lane_plan(rows: List[dict], lanes: int) -> List[List[int]]:
    """The fixed plan: the row indices of each lane, in order. All ``gpu_heavy`` rows go to lane 0,
    so that two of them never run at the same time; each other row, in table order, goes to the
    lane of the fewest expected seconds (``UNMEASURED_PLAN_SEC`` for a row not measured)."""
    plan: List[List[int]] = [[] for _ in range(max(1, min(lanes, len(rows))))]
    load = [0.0] * len(plan)
    heavy = [index for index, row in enumerate(rows) if row.get('gpu_heavy')]
    for index in heavy + [index for index in range(len(rows)) if index not in heavy]:
        lane = 0 if index in heavy else min(range(len(plan)), key=lambda number: (load[number], number))
        plan[lane].append(index)
        load[lane] += rows[index].get('seconds') or UNMEASURED_PLAN_SEC
    return [sorted(indices) for indices in plan]


def run_rows(rows: List[dict], environments: dict, scorer: Callable[[dict], dict], lanes: int = 1) -> List[dict]:
    """Score the rows in the lanes of ``lane_plan``. With more than one lane, a ``different`` row is
    run again alone after the lanes end; that run gives the verdict."""
    plan = lane_plan(rows, lanes)
    results: List[Optional[dict]] = [None] * len(rows)

    def lane(number: int) -> None:
        for index in plan[number]:
            results[index] = _run_row(rows[index], environments, scorer, number)
    threads = [threading.Thread(target=lane, args=(number,)) for number in range(len(plan))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    for index, first in enumerate(results):
        if len(plan) > 1 and first['status'] == 'different':
            alone = _run_row(rows[index], environments, scorer, first['lane'])
            # an alone run that ends with an error keeps its status ``error`` (exit 1) and both values
            alone.update(alone_run=True, lane_value=first['new_value'], lane_status=first['status'],
                         lane_effect=None if alone['new_value'] is None else alone['new_value'] != first['new_value'])
            results[index] = alone
    return results


def exit_code(results: List[dict], require_bit_for_bit: bool) -> int:
    compared = [entry for entry in results if entry['mode'] == 'compare']
    if any(entry['status'] in ('different', 'error') for entry in compared):
        return EXIT_DIFFERENT
    if require_bit_for_bit and any(entry['kind'] == 'reference' and entry['status'] == 'not_comparable'
                                   for entry in compared):
        return EXIT_NOT_COMPARABLE
    return EXIT_OK


def _environment_key(environments: dict, software: dict) -> str:
    """The key of the environment with the fingerprint and accelerator of ``software``; a new
    entry ``candidate-<fingerprint>`` is added to ``environments`` when none has them."""
    for key, environment in environments.items():
        if same_environment({'environment_fingerprint': environment.get('fingerprint'),
                             'accelerator': environment.get('accelerator')}, software,
                            keys=('environment_fingerprint', 'accelerator')):
            return key
    key = base = f"candidate-{software['environment_fingerprint'][:12]}"
    number = 2
    while key in environments:   # an entry of this name with another accelerator: never reused
        key, number = f'{base}-{number}', number + 1
    environments[key] = ({'description': 'the machine of a score regression run (candidate)',
                                  'fingerprint': software['environment_fingerprint'],
                                  'accelerator': software['accelerator']})
    return key


def write_candidate_table(table: dict, results: List[dict], path: Path, rebuild: bool = False) -> Dict[str, List[str]]:
    """Write a copy of the table with the new value of each ``different`` row, and an ``exact``
    from this run for each production row without one that gave a finite value in a stated
    environment (fingerprint, accelerator and thread record). Return the ids of both. In a
    ``rebuild`` run, a ``drift`` or ``changed`` row gets the new value."""
    candidate = copy.deepcopy(table)
    if rebuild:
        candidate = {'rebuild_note': REBUILD_NOTE, **candidate}
    by_id = {entry['id']: entry for entry in results
             if entry['new_value'] is not None and math.isfinite(float.fromhex(entry['new_value']))}
    changed, exact = [], []
    for row in candidate['scores']:
        entry = by_id.get(row_id(row))
        if entry is None:
            continue
        if entry['status'] in (('drift', 'changed') if rebuild else ('different',)):
            row['value'] = float.fromhex(entry['new_value'])
            changed.append(entry['id'])
        software = entry.get('software') or {}   # equal to itself: each of the three values is stated
        if (row['kind'] == 'production' and 'exact' not in row and entry['status'] != 'error'
                and row.get('expected_status', 'value') == 'value' and same_environment(software, software)):
            row['exact'] = {'value_hex': entry['new_value'], 'math_threads': software['math_threads'],
                            'environment': _environment_key(candidate['environments'], software)}
            exact.append(entry['id'])
    Path(path).write_text(json.dumps(candidate, indent=1, ensure_ascii=False, allow_nan=False) + '\n')
    return {'changed_rows': sorted(changed), 'exact_rows': sorted(exact)}


REBUILD_NOTE = ('A rebuild run: the values come from a new environment. A person must add the entry of the '
                'new environment (fingerprint, accelerator, package list) before a commit.')


def load_baseline(path: str, rows: List[dict]) -> dict:
    """The result file of an image pass; raises ``SetupError`` when its rows differ from ``rows``."""
    try:
        baseline = json.loads(Path(path).read_text())
        ids = [entry['id'] for entry in baseline['rows']]
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise SetupError(f'cannot read the baseline {path}: {error}')
    if baseline.get('mode', 'image') != 'image' or baseline.get('exit_code') == EXIT_USAGE:
        raise SetupError('the baseline is not the result of an image pass that scored its rows')
    if sorted(ids) != sorted(row['id'] for row in rows):
        raise SetupError('the baseline rows differ from the selected rows')
    return baseline


def rebuild_verdict(row: dict, entry: dict, base: Optional[dict]) -> dict:
    """The drift line of one row: this pass against the baseline pass."""
    limit = row.get('rebuild_tolerance', REBUILD_LIMIT)
    line = {'id': entry['id'], 'baseline_hex': (base or {}).get('new_value'), 'new_hex': entry['new_value'],
            'difference': None, 'tolerance_class': limit}
    both_na = (entry['status'] == 'equal' and entry['new_value'] is None and (base or {}).get('status') == 'equal'
               and (base or {}).get('new_value') is None)
    if both_na:
        return dict(line, verdict='equal')
    if entry['status'] == 'error' or line['baseline_hex'] is None or line['new_hex'] is None:
        return dict(line, verdict='error')
    old, new = float.fromhex(line['baseline_hex']), float.fromhex(line['new_hex'])
    if not math.isfinite(old):
        return dict(line, verdict='error')
    line['difference'] = new - old
    if new.hex() == old.hex():
        return dict(line, verdict='equal')
    return dict(line, verdict='drift' if abs(new - old) <= limit else 'changed')


def apply_baseline(rows: List[dict], results: List[dict], baseline: dict) -> List[dict]:
    """Give each result its rebuild verdict as ``status`` (the table status is kept as
    ``table_status``); return the drift table."""
    by_id = {entry['id']: entry for entry in baseline['rows']}
    drift_table = []
    for row, entry in zip(rows, results):
        line = rebuild_verdict(row, entry, by_id.get(entry['id']))
        entry.update(table_status=entry['status'], status=line['verdict'], baseline_value=line['baseline_hex'],
                     baseline_difference=line['difference'], tolerance_class=line['tolerance_class'])
        drift_table.append(line)
    return drift_table


def package_differences(first: dict, second: dict) -> Optional[dict]:
    """``{name: [baseline, new]}`` of each version that differs; None when a file holds no versions."""
    if not first or not second:
        return None
    return {name: [first.get(name), second.get(name)] for name in sorted(set(first) | set(second))
            if first.get(name) != second.get(name)}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Score rows of the reference table again and compare.')
    parser.add_argument('--tier', choices=TIER_NAMES, required=True)
    parser.add_argument('--rows', help='comma-separated row ids <kind>:<subject>:<benchmark>')
    parser.add_argument('--pairs', help='comma-separated pairs <subject>:<benchmark> that the table does not hold')
    parser.add_argument('--machine', default=DEFAULT_MACHINE, help='score only the tier rows of this machine type')
    parser.add_argument('--lanes', type=int, help="number of lanes (default: the tier's lanes)")
    parser.add_argument('--row-timeout-factor', type=float, default=3.0,
                        help='stop a row after this factor times its seconds, at least '
                             f'{MIN_ROW_TIMEOUT_SEC} s (3600 s when not measured)')
    parser.add_argument('--candidate-table', help='write a copy of the table with the new values of different rows')
    parser.add_argument('--store-root', help='folder for the result store of each row (empty or new; '
                        'default: the system temporary folder)')
    parser.add_argument('--output', required=True, help='path of the output JSON')
    parser.add_argument('--require-bit-for-bit', action='store_true',
                        help='exit 3 when a reference row is not comparable bit for bit')
    parser.add_argument('--baseline', help='the result file of the image pass of the same rows and commits '
                        '(mode rebuild: compare each row with its baseline value, not with the table)')
    return parser


def main(argv: Optional[List[str]] = None, scorer: Optional[Callable[[dict], dict]] = None,
         probe: Optional[Callable[[], dict]] = None, table_path: Path = TABLE, tiers_path: Path = TIERS) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] in (['--probe'], ['--score-one']) and len(argv) in (2, 4):
        return _child(argv)
    try:
        args = _parser().parse_args(argv)
    except SystemExit as error:
        return EXIT_USAGE if error.code else EXIT_OK
    overwritten = _output_on_an_input(args.output, table_path, tiers_path, args.baseline)
    if overwritten:     # refused before any write: the error report would replace the input itself
        print(f'error: --output is {overwritten}; give another path', file=sys.stderr)
        return EXIT_USAGE
    output = {'tier': args.tier, 'machine': args.machine, 'require_bit_for_bit': args.require_bit_for_bit,
              'mode': 'rebuild' if args.baseline else 'image', 'rows': [], 'exit_code': EXIT_USAGE}
    try:
        table, tiers, rows, lanes, baseline, probed = _setup(args, probe, table_path, tiers_path)
    except (SetupError, ImportError, RuntimeError) as error:
        print(f'error: {error}', file=sys.stderr)
        output['error'] = str(error)
        Path(args.output).write_text(json.dumps(output, indent=2, allow_nan=False) + '\n')
        return EXIT_USAGE
    _state_run(output, args, table, tiers, rows, lanes, probed)
    start = time.monotonic()
    results, code = _score_rows(output, args, table, rows, lanes, probed, scorer)
    if baseline is not None:
        code = _compare_with_baseline(output, args, rows, results, baseline)
    total = round(time.monotonic() - start, 2)
    output.update({
        'rows': results,
        'counts': {status: sum(entry['status'] == status for entry in results)
                   for status in (REBUILD_VERDICTS if baseline is not None else STATUSES)},
        'total_runtime_sec': total,
        'within_budget': total <= tiers[args.tier]['budget_minutes'] * 60,
        'exit_code': code})
    if args.candidate_table:
        output['candidate_table'] = {'path': args.candidate_table,
                                     **write_candidate_table(table, results, args.candidate_table,
                                                             rebuild=baseline is not None)}
    Path(args.output).write_text(json.dumps(output, indent=2, allow_nan=False) + '\n')
    return code


def _output_on_an_input(output: str, table_path: Path, tiers_path: Path, baseline: Optional[str]) -> Optional[str]:
    """The input file that the path ``output`` names (the table, the tiers file or the baseline), or None.

    An output that exists is compared with each input as a file (``os.path.samefile``), so another name of the
    same file (a hard link, other letter case on a file system that ignores case) is found too; an output that
    does not exist yet is compared by its resolved path."""
    named = Path(output).resolve()
    for name, path in (('the reference table', table_path), ('the tiers file', tiers_path),
                       ('the baseline', baseline)):
        if path is None:
            continue
        if Path(path).resolve() == named or (named.exists() and Path(path).exists() and os.path.samefile(named, path)):
            return f'{name} {path}'
    return None


def _setup(args, probe, table_path: Path, tiers_path: Path) -> tuple:
    """``(table, tiers, rows, lanes, baseline, probed)`` of a run; a ``SetupError`` before any scoring."""
    if args.baseline and args.require_bit_for_bit:
        raise SetupError('--baseline compares two passes and is never bit for bit: '
                         'do not give --require-bit-for-bit')
    if args.candidate_table and Path(args.candidate_table).resolve() == Path(table_path).resolve():
        raise SetupError('--candidate-table is the table itself; give another path')
    table, tiers = load_table(table_path), load_tiers(tiers_path)
    requested, pairs = (None if text is None else [item.strip() for item in text.split(',') if item.strip()]
                        for text in (args.rows, args.pairs))
    if requested == [] or pairs == []:
        raise SetupError('--rows or --pairs names nothing')
    rows = select_rows(table, tiers, args.tier, requested, pairs, args.machine)
    lanes = tiers[args.tier].get('lanes', 1) if args.lanes is None else args.lanes
    if lanes < 1 or args.row_timeout_factor <= 0:
        raise SetupError('--lanes and --row-timeout-factor must be positive')
    if args.store_root:
        store_root = Path(args.store_root)
        if store_root.exists() and (not store_root.is_dir() or any(store_root.iterdir())):
            raise SetupError(f'--store-root {store_root} is not an empty folder')
        store_root.mkdir(parents=True, exist_ok=True)
    import brainscore_core.environment_check  # noqa: F401  (a setup error, before any scoring)
    baseline = load_baseline(args.baseline, rows) if args.baseline else None
    probed = (probe or probe_environment)()
    if baseline is not None and not (commits_known(probed.get('code_commits'))
                                     and baseline.get('code_commits') == probed.get('code_commits')):
        raise SetupError('the baseline has other code commits: a difference would not come from the packages only')
    return table, tiers, rows, lanes, baseline, probed


def _state_run(output: dict, args, table: dict, tiers: dict, rows: List[dict], lanes: int, probed: dict) -> None:
    """Add the selection, the environment and the plan of the run to ``output``; print the planned rows."""
    software = probed.get('software') or {}
    planned = tiers[args.tier].get('planned', [])
    output.update({
        'selection': 'tier' if args.rows is None and args.pairs is None else 'rows', 'lanes': lanes,
        'budget_minutes': tiers[args.tier]['budget_minutes'],
        'code_commits': probed.get('code_commits'), 'commits_note': COMMITS_NOTE,
        **{key: software.get(key) for key in ('environment_fingerprint', 'accelerator', 'math_threads')},
        'software_versions': {key: value for key, value in software.items()
                              if key not in ('environment_fingerprint', 'accelerator', 'math_threads')},
        **machine_record(), 'store_root': args.store_root,
        'lane_plan': [[rows[index]['id'] for index in lane] for lane in lane_plan(rows, lanes)],
        'environment_mismatch': environment_mismatch(rows, table['environments'], probed),
        'planned': [dict(item, status='planned, not run') for item in planned]})
    for item in planned:
        if 'subject' in item:   # a planned legacy row: never scored, never in the exit code
            print(f"planned, not run: {item['subject']}:{item['benchmark']}"
                  + (f" (hold: {item['hold']})" if item.get('hold') else ''), flush=True)
        else:
            print(f"planned, not run: {item['name']} ({item.get('description')}, {item.get('machine')})", flush=True)


def _score_rows(output: dict, args, table: dict, rows: List[dict], lanes: int, probed: dict,
                scorer: Optional[Callable[[dict], dict]]) -> tuple:
    """``(results, exit code)``: the rows scored, or none when the environment is not comparable and bit for bit
    is required."""
    if args.require_bit_for_bit and output['environment_mismatch']:
        # the probe compares neither threads nor commits: give those of the row and a stated value
        reasons = {row['id']: _differences(_reference_software(row, table['environments']), {
            'software': {**(probed.get('software') or {}), 'math_threads': row.get('math_threads')},
            'code_commits': dict.fromkeys(PACKAGES, 'not compared')})
            for row in rows if row['id'] in output['environment_mismatch']}
        print('\n  '.join(['error: the environment is not comparable with the reference rows; nothing is scored',
                           *dict.fromkeys(sum(reasons.values(), []))]), file=sys.stderr)
        other = [f"not scored: the environment is not comparable with {', '.join(reasons)}."]
        results = [dict(_entry(row, None), status='not_comparable', code_commits=probed.get('code_commits'),
                        not_comparable_reasons=reasons.get(row['id'], other)) for row in rows]
        code = EXIT_NOT_COMPARABLE
    else:
        scorer = scorer or functools.partial(score_in_process, timeout_factor=args.row_timeout_factor,
                                             store_root=args.store_root)
        results = run_rows(rows, table['environments'], scorer, lanes)
        code = exit_code(results, args.require_bit_for_bit)
    return results, code


def _compare_with_baseline(output: dict, args, rows: List[dict], results: List[dict], baseline: dict) -> int:
    """Add the drift table against ``baseline`` to ``output``; return the exit code of a rebuild run."""
    drift_table = apply_baseline(rows, results, baseline)
    code = EXIT_DIFFERENT if any(line['verdict'] == 'error' for line in drift_table) else EXIT_OK
    output.update(drift_table=drift_table,
                  baseline={'path': args.baseline, 'environment_fingerprint': baseline.get('environment_fingerprint'),
                            'accelerator': baseline.get('accelerator'), 'math_threads': baseline.get('math_threads')},
                  package_differences=package_differences(baseline.get('software_versions'),
                                                          output['software_versions']))
    return code


if __name__ == '__main__':
    sys.exit(main())

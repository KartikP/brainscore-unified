"""The score regression command (``tools/score_regression.py``) and its tiers, with a fake scorer.

Nothing is scored: the scorer of each test returns a value and an environment record.
"""
import importlib.util
import json
import math
import os
import re
import subprocess
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location('score_regression', ROOT / 'tools' / 'score_regression.py')
regression = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(regression)

TABLE = json.loads(regression.TABLE.read_text())
TIERS = json.loads(regression.TIERS.read_text())['tiers']
BY_ID = {regression.row_id(row): row for row in TABLE['scores']}
REFERENCE = 'reference:gpt2-small:LeBel2023-UTS03-encoding-smoke'
OTHER_REFERENCE = 'reference:clip-vit-b-32:MajajHong2015public.IT-pls'
PRODUCTION = 'production:legacy/alexnet:Rajalingham2018-i2n'
# The environment of the reference rows: the package list of install/lock-linux-py314-cu132.txt.
REFERENCE_KEY = 'reference-2026-12-27'
COMMITS = {'brainscore_core': 'a' * 40, 'brainscore': 'b' * 40,
           'brainscore_vision': 'c' * 40, 'brainscore_language': 'd' * 40}


def _environment(row, **change):
    """The software record of the row's own environment (comparable bit for bit), with changes."""
    environment = TABLE['environments'][row.get('environment', REFERENCE_KEY)]
    software = {'environment_fingerprint': environment['fingerprint'],
                'accelerator': environment.get('accelerator'), 'math_threads': row.get('math_threads')}
    software.update(change)
    return software


def _scorer(values=None, software=None, raises=()):
    """A fake scorer: the table value (or ``values[id]``), in the row's environment (or ``software``)."""
    seen = []

    def scorer(row):
        identifier = regression.row_id(row)
        seen.append(identifier)
        if identifier in raises:
            raise RuntimeError('weights not found')
        value = (values or {}).get(identifier, row['value'])
        return {'value_hex': float(value).hex(), 'score_runtime_sec': 1.0, 'code_commits': COMMITS,
                'software': (software or {}).get(identifier) or _environment(row)}
    scorer.seen = seen
    return scorer


REFERENCE_ENVIRONMENT = TABLE['environments'][REFERENCE_KEY]


def _probe(**change):
    """A fake probe of the environment: the reference machine, with changes."""
    software = {'environment_fingerprint': REFERENCE_ENVIRONMENT['fingerprint'],
                'accelerator': REFERENCE_ENVIRONMENT['accelerator'], 'math_threads': 'torch=8'}
    software.update(change)
    return lambda: {'software': software, 'code_commits': COMMITS}


def _main(argv, scorer, probe=None):
    return regression.main(argv, scorer=scorer, probe=probe or _probe())


def _run(tmp_path, rows, scorer, *flags, probe=None):
    output = tmp_path / 'out.json'
    code = _main(['--tier', 'large', '--rows', ','.join(rows), '--output', str(output), *flags], scorer, probe)
    return code, (json.loads(output.read_text()) if output.is_file() else None)


def _ids(name):
    return [entry['id'] for entry in TIERS[name]['rows']]


@pytest.mark.unit
def test_each_tier_id_names_exactly_one_table_row():
    for name in regression.TIER_NAMES:
        assert len(_ids(name)) == len(set(_ids(name))), name
        assert all(identifier in BY_ID for identifier in _ids(name)), name
        for entry in TIERS[name]['rows']:
            assert set(entry) - {'gpu_heavy'} == {'id', 'machine', 'mode', 'seconds'}, entry
            assert entry.get('gpu_heavy', True) is True, entry
            assert entry['mode'] in ('compare', 'report') and entry['machine'] == 'g5.4xlarge', entry
    ids = [regression.row_id(row) for row in TABLE['scores']]
    assert len(ids) == len(set(ids))
    regression.select_rows(TABLE, TIERS, 'large')          # the tiers pass the command's own check


@pytest.mark.unit
def test_tiers_are_cumulative_with_their_budgets_and_lanes():
    small, medium, large = (set(_ids(name)) for name in regression.TIER_NAMES)
    assert small <= medium <= large
    assert [TIERS[name]['budget_minutes'] for name in regression.TIER_NAMES] == [30, 150, 600]
    assert [TIERS[name]['lanes'] for name in regression.TIER_NAMES] == [1, 2, 2]
    assert len(small) == 12 and medium == set(BY_ID) and large == medium
    assert all(entry['seconds'] is not None for entry in TIERS['small']['rows'])
    blocks = [item for item in TIERS['large']['planned'] if 'name' in item]
    assert len(blocks) == 5 and not any('name' in item for item in TIERS['medium']['planned'])


@pytest.mark.unit
def test_a_production_row_without_match_true_is_compared_with_its_value_and_tolerance(tmp_path):
    hmax = [identifier for identifier in _ids('medium') if ':legacy/hmax:' in identifier]
    assert len(hmax) == 3
    for identifier in hmax:
        row = BY_ID[identifier]
        assert row.get('match') is not True and row['tolerance'] == 0.001 and row['evidence']
    assert all(entry['mode'] == 'compare' for name in regression.TIER_NAMES for entry in TIERS[name]['rows'])
    value = BY_ID[hmax[0]]['value']
    code, output = _run(tmp_path, hmax, _scorer(values={hmax[0]: value + 5.7e-5}))
    assert code == 0 and [row['status'] for row in output['rows']] == ['within_tolerance', 'equal', 'equal']
    assert output['rows'][0]['drift'] == pytest.approx(5.7e-5) and output['rows'][1]['drift'] == 0.0
    code, output = _run(tmp_path, hmax[:1], _scorer(values={hmax[0]: value + 0.002}))
    assert code == 1 and output['rows'][0]['status'] == 'different'


@pytest.mark.unit
def test_a_production_row_records_its_drift_from_the_stored_value(tmp_path):
    row = BY_ID[PRODUCTION]
    new = row['production_baseline'] + row['tolerance'] / 2
    code, output = _run(tmp_path, [PRODUCTION], _scorer(values={PRODUCTION: new}))
    assert code == 0 and output['rows'][0]['status'] == 'within_tolerance'
    assert output['rows'][0]['drift'] == new - row['value']


@pytest.mark.unit
def test_with_two_lanes_each_row_runs_exactly_once(tmp_path):
    scorer = _scorer()
    output = tmp_path / 'out.json'
    assert _main(['--tier', 'medium', '--output', str(output)], scorer) == 0
    assert sorted(scorer.seen) == sorted(_ids('medium'))
    result = json.loads(output.read_text())
    assert result['lanes'] == 2 and [row['id'] for row in result['rows']] == _ids('medium')
    assert {row['lane'] for row in result['rows']} <= {0, 1}
    assert all('math_threads' in row['software'] for row in result['rows'])


@pytest.mark.unit
def test_lanes_and_machine_options(tmp_path):
    scorer = _scorer()
    output = tmp_path / 'out.json'
    assert _main(['--tier', 'small', '--lanes', '3', '--output', str(output)], scorer) == 0
    assert sorted(scorer.seen) == sorted(_ids('small')) and json.loads(output.read_text())['lanes'] == 3
    scorer = _scorer()
    assert _main(['--tier', 'small', '--machine', 'g6e.8xlarge', '--output', str(output)],
                           scorer) == 2
    assert _main(['--tier', 'small', '--lanes', '0', '--output', str(output)], scorer) == 2
    assert scorer.seen == []


@pytest.mark.unit
def test_a_large_run_lists_the_planned_entries_and_does_not_run_them(tmp_path):
    scorer = _scorer()
    output = tmp_path / 'out.json'
    assert _main(['--tier', 'large', '--output', str(output)], scorer) == 0
    result = json.loads(output.read_text())
    assert len(scorer.seen) == 37 and len(result['planned']) == 5 + 74
    assert {item['status'] for item in result['planned']} == {'planned, not run'}


@pytest.mark.unit
def test_a_pair_the_table_does_not_hold_is_reported_with_its_full_digits(tmp_path):
    pair = 'resnet-18:MajajHong2015public.IT-pls'
    value = 0.12345678901234567
    scorer = _scorer(values={f'pair:{pair}': value})
    output = tmp_path / 'out.json'
    assert _main(['--tier', 'small', '--pairs', pair, '--output', str(output)], scorer) == 0
    row = json.loads(output.read_text())['rows'][0]
    assert scorer.seen == [f'pair:{pair}'] and row['status'] == 'reported' and row['table_value'] is None
    assert float.fromhex(row['new_value']) == value and float(row['new_value_decimal']) == value
    scorer = _scorer(raises={f'pair:{pair}'})                  # a failed pair never changes the exit code
    assert _main(['--tier', 'small', '--pairs', pair, '--output', str(output)], scorer) == 0
    scorer = _scorer()                                         # a pair in the table: use --rows
    assert _main(['--tier', 'small', '--pairs', 'gpt2-small:LeBel2023-UTS03-encoding-smoke',
                            '--output', str(output)], scorer) == 2
    assert scorer.seen == []


@pytest.mark.unit
def test_equal_rows_give_exit_0_and_the_output_keys(tmp_path):
    code, output = _run(tmp_path, [REFERENCE, PRODUCTION], _scorer())
    assert code == 0 and output['lanes'] == 2
    assert [row['status'] for row in output['rows']] == ['equal', 'equal']     # bit for bit equal to value
    assert output['code_commits'] == COMMITS and output['budget_minutes'] == 600
    assert output['environment_fingerprint'] == TABLE['environments'][REFERENCE_KEY]['fingerprint']
    assert {'accelerator', 'math_threads', 'total_runtime_sec', 'within_budget', 'counts', 'exit_code',
            'machine', 'lanes', 'planned'} <= set(output)
    row = output['rows'][0]
    assert {'id', 'table_value', 'new_value', 'status', 'runtime_sec'} <= set(row)
    assert row['new_value'] == float(BY_ID[REFERENCE]['value']).hex() and row['runtime_sec'] >= 0


@pytest.mark.unit
def test_a_value_different_in_the_last_bit_is_different_and_exits_1(tmp_path):
    value = BY_ID[REFERENCE]['value']
    moved = math.nextafter(value, 2.0)
    assert moved != value
    code, output = _run(tmp_path, [REFERENCE], _scorer(values={REFERENCE: moved}))
    assert code == 1 and output['rows'][0]['status'] == 'different'
    assert output['rows'][0]['new_value'] == moved.hex()


@pytest.mark.unit
def test_a_production_row_outside_its_tolerance_is_different(tmp_path):
    row = BY_ID[PRODUCTION]
    code, output = _run(tmp_path, [PRODUCTION],
                        _scorer(values={PRODUCTION: row['production_baseline'] + 2 * row['tolerance']}))
    assert code == 1 and output['rows'][0]['status'] == 'different'


@pytest.mark.unit
@pytest.mark.parametrize('change', [{'environment_fingerprint': 'f' * 64}, {'math_threads': 'torch=4'},
                                    {'accelerator': 'cpu'}, {'math_threads': 'pools=not stated,torch=8'}])
def test_a_reference_row_in_another_environment_is_not_comparable(tmp_path, change, capsys):
    row = BY_ID[REFERENCE]
    scorer = _scorer(software={REFERENCE: _environment(row, **change)})
    code, output = _run(tmp_path, [REFERENCE], scorer)          # the value is equal bit for bit
    assert code == 0 and output['rows'][0]['status'] == 'not_comparable'
    (name, value), = change.items()
    reason, = output['rows'][0]['not_comparable_reasons']       # one sentence, of the entry that differs
    assert reason.startswith(f'{name}: ') and reason in capsys.readouterr().out
    assert 'not stated in the second score' in reason if 'not stated' in value else repr(value) in reason
    code, output = _run(tmp_path, [REFERENCE], scorer, '--require-bit-for-bit')
    assert code == 3 and output['rows'][0]['status'] == 'not_comparable'
    code, output = _run(tmp_path, [REFERENCE], _scorer())
    assert output['rows'][0]['status'] == 'equal' and 'not_comparable_reasons' not in output['rows'][0]


@pytest.mark.unit
def test_an_unknown_code_commit_makes_a_row_not_comparable(tmp_path):
    plain = _scorer()

    def unknown_commit(row):
        result = plain(row)
        return dict(result, code_commits=dict(COMMITS, brainscore_vision=None))
    code, output = _run(tmp_path, [REFERENCE], unknown_commit, '--require-bit-for-bit')
    assert code == 3 and output['rows'][0]['status'] == 'not_comparable'
    assert output['rows'][0]['not_comparable_reasons'] == [
        'code_commits of brainscore_vision: not known for the code under test.']


@pytest.mark.unit
def test_a_row_whose_scorer_raises_is_an_error_and_the_others_still_run(tmp_path):
    scorer = _scorer(raises={REFERENCE})
    code, output = _run(tmp_path, [REFERENCE, OTHER_REFERENCE, PRODUCTION], scorer, '--lanes', '1')
    assert code == 1
    assert scorer.seen == [REFERENCE, OTHER_REFERENCE, PRODUCTION]
    assert [row['status'] for row in output['rows']] == ['error', 'equal', 'equal']
    assert 'weights not found' in output['rows'][0]['error']
    assert output['counts']['error'] == 1


@pytest.mark.unit
@pytest.mark.parametrize('rows', [[REFERENCE, 'reference:no-such-model:no-such-benchmark'],
                                  ['not-an-id'],
                                  [REFERENCE, REFERENCE]])
def test_a_row_that_cannot_be_selected_exits_2_before_any_scoring(tmp_path, rows):
    scorer = _scorer()
    code, output = _run(tmp_path, rows, scorer)
    assert code == 2 and scorer.seen == [] and output['exit_code'] == 2 and output['rows'] == []
    assert output['error']


@pytest.mark.unit
def test_a_usage_error_exits_2(tmp_path):
    scorer = _scorer()
    assert _main(['--tier', 'huge', '--output', str(tmp_path / 'o.json')], scorer) == 2
    assert _main(['--tier', 'small'], scorer) == 2
    assert scorer.seen == []


@pytest.mark.unit
def test_a_tier_scores_its_rows_in_order(tmp_path):
    scorer = _scorer()
    output = tmp_path / 'out.json'
    assert _main(['--tier', 'small', '--output', str(output)], scorer) == 0
    assert scorer.seen == _ids('small')
    assert json.loads(output.read_text())['selection'] == 'tier'


@pytest.mark.unit
def test_each_row_runs_in_a_new_process_with_a_new_store(monkeypatch):
    calls = []

    def fake_run(command, env, check, timeout):
        store = Path(env['RESULTCACHING_HOME'])
        assert store.is_dir() and not any(store.iterdir())
        calls.append((command, store))
        Path(command[-1]).write_text(json.dumps({'value_hex': (0.5).hex(), 'software': {}, 'code_commits': {}}))
        return type('Completed', (), {'returncode': 0})()
    monkeypatch.setattr(regression.subprocess, 'run', fake_run)
    rows = [dict(BY_ID[REFERENCE], seconds=10), dict(BY_ID[OTHER_REFERENCE], seconds=None)]
    assert [regression.score_in_process(row)['value_hex'] for row in rows] == [(0.5).hex()] * 2
    assert calls[0][1] != calls[1][1] and not any(store.exists() for _, store in calls)
    assert calls[0][0][2:5] == ['--score-one', 'gpt2-small', 'LeBel2023-UTS03-encoding-smoke']


@pytest.mark.unit
def test_a_failed_scoring_process_raises(monkeypatch):
    def fake_run(command, env, check, timeout):
        Path(command[-1]).write_text(json.dumps({'error': 'KeyError: x'}))
        return type('Completed', (), {'returncode': 1})()
    monkeypatch.setattr(regression.subprocess, 'run', fake_run)
    with pytest.raises(RuntimeError, match='KeyError: x'):
        regression.score_in_process(dict(BY_ID[REFERENCE], seconds=None))


@pytest.mark.unit
def test_the_row_time_limit_is_the_factor_times_the_seconds_with_a_floor():
    assert regression.MIN_ROW_TIMEOUT_SEC == 300
    assert regression.row_timeout({'seconds': 10}, 3.0) == 300       # 30 s is below the floor
    assert regression.row_timeout({'seconds': 125}, 3.0) == 375
    assert regression.row_timeout({'seconds': 125}, 2.0) == 300      # 250 s is below the floor
    assert regression.row_timeout({'seconds': None}, 3.0) == 3600    # not measured
    assert regression.row_timeout({}, 0.5) == 3600


@pytest.mark.unit
def test_the_medium_budget_is_a_cold_start_and_the_tier_file_passes_its_checks():
    tiers = regression.load_tiers()
    assert tiers['medium']['budget_minutes'] == 150 and '131 min' in tiers['medium']['budget_note']
    assert set(regression._check(regression.load_table(), tiers)) == set(_ids('large'))
    rows = regression.select_rows(regression.load_table(), tiers, 'medium')
    assert sorted(row['id'] for row in rows) == sorted(_ids('medium'))


@pytest.mark.unit
def test_each_tier_row_has_measured_seconds_and_the_same_seconds_in_each_tier():
    seconds = {}
    for name in regression.TIER_NAMES:
        for entry in TIERS[name]['rows']:
            assert isinstance(entry['seconds'], int) and entry['seconds'] > 0, (name, entry)
            assert seconds.setdefault(entry['id'], entry['seconds']) == entry['seconds'], (name, entry)
    assert len(seconds) == 37


@pytest.mark.unit
def test_a_row_process_at_its_time_limit_is_an_error(monkeypatch, tmp_path):
    limits = []       # (subject, benchmark, time limit) of each row process; lanes append in any order

    def fake_run(command, env, check, timeout):
        limits.append((command[3], command[4], timeout))
        raise subprocess.TimeoutExpired(command, timeout)
    monkeypatch.setattr(regression.subprocess, 'run', fake_run)
    for seconds in (10, None):
        with pytest.raises(RuntimeError, match='time limit'):
            regression.score_in_process(dict(BY_ID[REFERENCE], seconds=seconds), timeout_factor=3.0)
    assert [limit for _, _, limit in limits] == [regression.MIN_ROW_TIMEOUT_SEC, 3600]
    code, output = _run(tmp_path, [REFERENCE, OTHER_REFERENCE], None, '--row-timeout-factor', '2')
    assert code == 1 and [row['status'] for row in output['rows']] == ['error', 'error']
    by_row = {(subject, benchmark): limit for subject, benchmark, limit in limits[2:]}
    assert len(limits[2:]) == len(by_row) == 2
    assert by_row == {(BY_ID[REFERENCE]['subject'], BY_ID[REFERENCE]['benchmark']): 306,  # measured 153 s: 2 x 153 s
                      (BY_ID[OTHER_REFERENCE]['subject'], BY_ID[OTHER_REFERENCE]['benchmark']): 1408}  # measured 704 s: 2 x 704 s


@pytest.mark.unit
def test_a_row_whose_thread_record_differs_is_not_comparable_and_the_other_rows_run(tmp_path):
    row = BY_ID[REFERENCE]
    scorer = _scorer(software={REFERENCE: _environment(row, math_threads='openblas=8,openmp=8,torch=4')})
    code, output = _run(tmp_path, [REFERENCE, OTHER_REFERENCE], scorer, '--require-bit-for-bit')
    assert code == 3 and sorted(scorer.seen) == sorted([REFERENCE, OTHER_REFERENCE])     # two lanes: any order
    assert [entry['status'] for entry in output['rows']] == ['not_comparable', 'equal']
    assert output['rows'][0]['software']['math_threads'] != output['rows'][0]['stored_math_threads']


@pytest.mark.unit
@pytest.mark.parametrize('change', [{'environment_fingerprint': 'f' * 64}, {'accelerator': 'NVIDIA L40S'},
                                    {'environment_fingerprint': 'unavailable: no metadata'}])
def test_an_environment_that_is_not_comparable_stops_before_any_scoring(tmp_path, change, capsys):
    scorer = _scorer()
    code, output = _run(tmp_path, [REFERENCE, PRODUCTION], scorer, '--require-bit-for-bit',
                        probe=_probe(**change, math_threads='torch=1'))
    assert code == 3 and scorer.seen == []
    (reason,), (not_scored,) = (row['not_comparable_reasons'] for row in output['rows'])
    assert reason.startswith(f'{next(iter(change))}: ') and reason in capsys.readouterr().err   # never the threads
    assert not_scored == f'not scored: the environment is not comparable with {REFERENCE}.'
    assert [row['status'] for row in output['rows']] == ['not_comparable', 'not_comparable']
    assert output['environment_mismatch'] == [REFERENCE] and output['code_commits'] == COMMITS
    code, output = _run(tmp_path, [REFERENCE], scorer, probe=_probe(**change))   # without the flag: scored
    assert code == 0 and scorer.seen == [REFERENCE]


@pytest.mark.unit
def test_the_probe_compares_neither_commits_nor_threads(tmp_path):
    scorer = _scorer()
    probe = lambda: {'software': _probe(math_threads='torch=1')()['software'], 'code_commits': {'brainscore': None}}
    code, output = _run(tmp_path, [REFERENCE], scorer, '--require-bit-for-bit', probe=probe)
    assert code == 0 and output['environment_mismatch'] == [] and scorer.seen == [REFERENCE]


@pytest.mark.unit
def test_the_candidate_table_changes_only_the_different_rows(tmp_path):
    value = BY_ID[REFERENCE]['value']
    moved = math.nextafter(value, 2.0)
    candidate = tmp_path / 'candidate.json'
    code, output = _run(tmp_path, [REFERENCE, OTHER_REFERENCE], _scorer(values={REFERENCE: moved}),
                        '--candidate-table', str(candidate))
    assert code == 1 and output['candidate_table']['changed_rows'] == [REFERENCE]
    old, new = regression.TABLE.read_text().splitlines(), candidate.read_text().splitlines()
    changed = [(a, b) for a, b in zip(old, new) if a != b]
    assert len(old) == len(new) and changed == [(f'   "value": {value!r},', f'   "value": {moved!r},')]
    assert json.loads(regression.TABLE.read_text()) == TABLE      # the table in the checkout is unchanged


@pytest.mark.unit
def test_the_row_process_reads_every_commit_without_an_import_after_the_score(monkeypatch, tmp_path):
    """One package imported before the score and one never imported: the commit of each is read from
    its folder (the fake project's ``.git/HEAD``), and nothing is imported after the score."""
    import sys
    import types
    import brainscore_core.environment_check  # noqa: F401  (the row process imports it before the score)
    commit = 'e' * 40
    project = tmp_path / 'project'
    unimportable = "raise ImportError('imported')\n"
    for package, text in (('fake_imported_package', ''), ('fake_unimported_package', unimportable)):
        (project / package).mkdir(parents=True)
        (project / package / '__init__.py').write_text(text)
    (project / 'pyproject.toml').write_text('')
    (project / '.git').mkdir()
    (project / '.git' / 'HEAD').write_text(commit + '\n')
    monkeypatch.syspath_prepend(str(project))
    spec = importlib.util.spec_from_file_location('fake_imported_package',
                                                  project / 'fake_imported_package' / '__init__.py')
    imported = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(imported)
    monkeypatch.setitem(sys.modules, 'fake_imported_package', imported)
    monkeypatch.setattr(regression, 'PACKAGES', ('fake_imported_package', 'fake_unimported_package'))
    order = []

    def fake_score(subject, benchmark):
        order.append('score')
        value = type('Score', (float,), {})(0.25)
        value.attrs = {'runtime_sec': 2.0, 'software': {'math_threads': 'torch=8'},
                       'code_commits': {'fake_imported_package': 'x', 'fake_unimported_package': 'not imported'}}
        return value
    monkeypatch.setitem(sys.modules, 'brainscore', types.SimpleNamespace(score=fake_score))
    before = set(sys.modules)
    result_path = tmp_path / 'result.json'
    assert regression._child(['--score-one', 'gpt2-small', 'LeBel2023-UTS03-encoding-smoke', str(result_path)]) == 0
    result = json.loads(result_path.read_text())
    assert order == ['score'] and set(sys.modules) == before          # nothing is imported after the score
    assert result['code_commits'] == {'fake_imported_package': commit, 'fake_unimported_package': commit}
    assert result['software'] == {'math_threads': 'torch=8'} and result['value_hex'] == (0.25).hex()


@pytest.mark.unit
@pytest.mark.parametrize('status, value', [('N/A', math.nan), (None, math.nan), (None, math.inf)])
def test_a_compared_row_that_is_na_or_not_finite_is_an_error(tmp_path, status, value):
    def scorer(row):
        return dict(_scorer()(row), value_hex=float(value).hex(), status=status, reason='no recording')
    candidate = tmp_path / 'candidate.json'
    code, output = _run(tmp_path, [REFERENCE, PRODUCTION], scorer, '--candidate-table', str(candidate))
    assert code == 1 and [row['status'] for row in output['rows']] == ['error', 'error']
    assert all(row['drift'] is None and row['new_value'] is None for row in output['rows'])
    assert 'no recording' in output['rows'][0]['reason'] and output['candidate_table']['changed_rows'] == []
    text = (tmp_path / 'out.json').read_text() + candidate.read_text()
    assert not re.search(r'\b(NaN|Infinity)\b', text) and json.loads(candidate.read_text()) == TABLE


@pytest.mark.unit
def test_the_row_process_drops_inherited_thread_and_cache_variables(monkeypatch):
    for name in (*regression.THREAD_VARIABLES, 'RESULTCACHING_DISABLE'):
        monkeypatch.setenv(name, '1')
    seen = []

    def fake_run(command, env, check, timeout):
        seen.append(env)
        Path(command[-1]).write_text(json.dumps({'value_hex': (0.5).hex()}))
        return type('Completed', (), {'returncode': 0})()
    monkeypatch.setattr(regression.subprocess, 'run', fake_run)
    regression.score_in_process(dict(BY_ID[REFERENCE], seconds=None))
    assert not set(seen[0]) & {*regression.THREAD_VARIABLES, 'RESULTCACHING_DISABLE'}


@pytest.mark.unit
def test_a_candidate_table_that_is_the_table_itself_exits_2(tmp_path):
    scorer = _scorer()
    code, output = _run(tmp_path, [REFERENCE], scorer, '--candidate-table', str(regression.TABLE))
    assert code == 2 and scorer.seen == [] and 'table itself' in output['error']
    assert json.loads(regression.TABLE.read_text()) == TABLE


def _heavy_ids(name):
    return [entry['id'] for entry in TIERS[name]['rows'] if entry.get('gpu_heavy')]


@pytest.mark.unit
def test_the_gpu_heavy_rows_are_marked():
    assert len(_heavy_ids('medium')) == 5 and _heavy_ids('medium') == _heavy_ids('large')
    assert all(':blip2-opt-2.7b:' in identifier or ':legacy/hmax:' in identifier or ':qwen2.5-vl-3b:' in identifier
               for identifier in _heavy_ids('medium'))
    assert _heavy_ids('small') == ['reference:qwen2.5-vl-3b:Yeatman2021-lexical_decision_answer-image']


@pytest.mark.unit
def test_with_two_lanes_no_two_gpu_heavy_rows_overlap_and_the_plan_is_fixed(tmp_path):
    heavy, running, overlaps = set(_heavy_ids('medium')), [], []
    lock = threading.Lock()
    fake = _scorer()

    def scorer(row):
        identifier = regression.row_id(row)
        with lock:
            if identifier in heavy:
                overlaps.extend([identifier] if running else [])
                running.append(identifier)
        time.sleep(0.002)
        with lock:
            if identifier in heavy:
                running.remove(identifier)
        return fake(row)
    outputs = []
    for run in range(2):
        output = tmp_path / f'out{run}.json'
        assert _main(['--tier', 'medium', '--output', str(output)], scorer) == 0
        outputs.append(json.loads(output.read_text()))
    assert overlaps == [] and sorted(fake.seen) == sorted(_ids('medium') * 2)
    plan = outputs[0]['lane_plan']
    assert len(plan) == 2 and plan == outputs[1]['lane_plan'] and heavy <= set(plan[0])
    assert sorted(plan[0] + plan[1]) == sorted(_ids('medium'))
    for result in outputs:
        assert all(row['id'] in plan[row['lane']] for row in result['rows'])
        assert [row['id'] for row in result['rows']] == _ids('medium')


@pytest.mark.unit
def test_a_different_row_of_a_two_lane_run_is_run_again_alone(tmp_path):
    value = BY_ID[REFERENCE]['value']
    moved = math.nextafter(value, 2.0)
    calls = []

    def lane_only(row):        # different only in the lanes; equal when run alone
        calls.append(regression.row_id(row))
        moved_now = regression.row_id(row) == REFERENCE and calls.count(REFERENCE) == 1
        return _scorer(values={REFERENCE: moved} if moved_now else {})(row)
    code, output = _run(tmp_path, [REFERENCE, OTHER_REFERENCE], lane_only)
    row = output['rows'][0]
    assert code == 0 and calls.count(REFERENCE) == 2 and calls.count(OTHER_REFERENCE) == 1
    assert row['status'] == 'equal' and row['lane_effect'] is True and row['lane_status'] == 'different'
    assert row['lane_value'] == moved.hex() and row['new_value'] == float(value).hex()
    scorer = _scorer(values={REFERENCE: moved})
    code, output = _run(tmp_path, [REFERENCE, OTHER_REFERENCE], scorer)
    row = output['rows'][0]
    assert code == 1 and scorer.seen.count(REFERENCE) == 2
    assert row['status'] == 'different' and row['lane_effect'] is False and row['lane_value'] == row['new_value']
    assert 'lane_effect' not in output['rows'][1]


@pytest.mark.unit
def test_a_different_row_of_a_one_lane_run_is_not_run_again(tmp_path):
    scorer = _scorer(values={REFERENCE: math.nextafter(BY_ID[REFERENCE]['value'], 2.0)})
    code, output = _run(tmp_path, [REFERENCE, OTHER_REFERENCE], scorer, '--lanes', '1')
    assert code == 1 and scorer.seen == [REFERENCE, OTHER_REFERENCE]
    assert output['rows'][0]['status'] == 'different' and 'lane_effect' not in output['rows'][0]


@pytest.mark.unit
def test_each_row_store_is_a_new_folder_under_the_store_root(monkeypatch, tmp_path):
    root = tmp_path / 'stores'
    parents = []

    def fake_run(command, env, check, timeout):
        parents.append(Path(env['RESULTCACHING_HOME']).parent.parent)
        Path(command[-1]).write_text(json.dumps({'value_hex': (0.5).hex()}))
        return type('Completed', (), {'returncode': 0})()
    monkeypatch.setattr(regression.subprocess, 'run', fake_run)
    code, output = _run(tmp_path, [REFERENCE], None, '--store-root', str(root))
    assert parents == [root] and output['store_root'] == str(root) and code == 0   # no commits: not comparable
    (root / 'left').write_text('')
    scorer = _scorer()
    code, output = _run(tmp_path, [REFERENCE], scorer, '--store-root', str(root))
    assert code == 2 and scorer.seen == [] and 'not an empty folder' in output['error']


@pytest.mark.unit
def test_the_result_holds_the_machine_the_leaderboard_delta_and_the_table_run_commits(tmp_path):
    row = BY_ID[PRODUCTION]
    new = row['production_baseline'] + row['tolerance'] / 2
    code, output = _run(tmp_path, [PRODUCTION, REFERENCE], _scorer(values={PRODUCTION: new}))
    assert code == 0 and output['cpu_model'] and output['nvidia_driver'] and output['code_commits'] == COMMITS
    assert isinstance(output['kernel_version'], str) and output['kernel_version']
    production, reference = output['rows']
    assert production['leaderboard_delta'] == new - row['production_baseline'] and reference['leaderboard_delta'] is None
    assert production['table_run_commits'] is None
    runs = BY_ID[REFERENCE]['runs']
    assert reference['table_run_commits'] == {run: TABLE['runs'][run]['commits'] for run in runs}


@pytest.mark.unit
def test_a_reference_row_is_compared_without_its_stored_commits_and_without_made_up_commits(tmp_path, monkeypatch):
    import brainscore_core.environment_check as environment_check
    calls, rule = [], environment_check.bit_for_bit_differences

    def recorded(first, second, commits_left_out=()):
        calls.append((first, second, tuple(commits_left_out)))
        return rule(first, second, commits_left_out=commits_left_out)
    monkeypatch.setattr(environment_check, 'bit_for_bit_differences', recorded)
    stored = {run: TABLE['runs'][run]['commits'] for run in BY_ID[REFERENCE]['runs']}
    assert all(commits != COMMITS for commits in stored.values())          # the stored runs have other commits
    code, output = _run(tmp_path, [REFERENCE], _scorer())
    assert code == 0 and output['rows'][0]['status'] == 'equal'
    # the core rule sees no commits: the four packages are left out, none is made up
    assert calls and all('code_commits' not in first and 'code_commits' not in second
                         and left_out == regression.PACKAGES for first, second, left_out in calls)
    assert output['rows'][0]['code_commits'] == COMMITS and output['rows'][0]['table_run_commits'] == stored
    moved = math.nextafter(BY_ID[REFERENCE]['value'], 2.0)
    code, output = _run(tmp_path, [REFERENCE], _scorer(values={REFERENCE: moved}), '--require-bit-for-bit')
    assert code == 1 and output['rows'][0]['status'] == 'different'


@pytest.mark.unit
def test_the_result_says_that_the_commits_were_recorded_and_not_compared(tmp_path):
    code, output = _run(tmp_path, [REFERENCE], _scorer())
    assert 'were recorded and were not compared' in output['commits_note']
    code, output = _run(tmp_path, [REFERENCE], _scorer(), '--require-bit-for-bit',
                        probe=_probe(accelerator='cpu'))
    assert code == 3 and output['commits_note'] == regression.COMMITS_NOTE
    assert output['rows'][0]['code_commits'] == COMMITS and output['rows'][0]['table_run_commits']


@pytest.mark.unit
@pytest.mark.parametrize('side', ['stored', 'new'])
def test_a_thread_record_not_stated_on_one_side_is_not_comparable(side):
    row = dict(BY_ID[REFERENCE], id=REFERENCE, mode='compare')
    software = _environment(row)
    if side == 'stored':
        row['math_threads'] = 'pools=not stated,torch=8'
    else:
        software['math_threads'] = 'pools=not stated,torch=8'
    scored = {'value_hex': float(row['value']).hex(), 'software': software, 'code_commits': COMMITS}
    assert regression.compare(row, TABLE['environments'], scored)['status'] == 'not_comparable'
    assert regression.compare(dict(BY_ID[REFERENCE], id=REFERENCE, mode='compare'), TABLE['environments'],
                              dict(scored, software=_environment(BY_ID[REFERENCE])))['status'] == 'equal'


@pytest.mark.unit
@pytest.mark.parametrize('commits', [dict(COMMITS, brainscore=None), {k: v for k, v in COMMITS.items()
                                                                      if k != 'brainscore_language'}, {}, None])
def test_each_of_the_four_commits_must_be_known(commits):
    assert regression.commits_known(COMMITS) and not regression.commits_known(commits)


@pytest.mark.unit
def test_a_different_row_whose_alone_run_fails_is_an_error_with_both_values(tmp_path):
    moved = math.nextafter(BY_ID[REFERENCE]['value'], 2.0)
    calls = []

    def fails_alone(row):
        calls.append(regression.row_id(row))
        if regression.row_id(row) == REFERENCE and calls.count(REFERENCE) == 2:
            raise RuntimeError('stopped at the time limit of 10 s')
        return _scorer(values={REFERENCE: moved})(row)
    code, output = _run(tmp_path, [REFERENCE, OTHER_REFERENCE], fails_alone)
    row = output['rows'][0]
    assert code == 1 and calls.count(REFERENCE) == 2
    assert row['status'] == 'error' and row['alone_run'] and row['lane_status'] == 'different'
    assert row['lane_value'] == moved.hex() and row['new_value'] is None and 'time limit' in row['error']
    assert row['lane_effect'] is None


HMAX = 'production:legacy/hmax:MajajHong2015.IT-pls'
STATED = {'environment_fingerprint': REFERENCE_ENVIRONMENT['fingerprint'],
          'accelerator': REFERENCE_ENVIRONMENT['accelerator'], 'math_threads': 'torch=8'}


def _exact(value, math_threads='torch=8'):
    return {'value_hex': float(value).hex(), 'environment': REFERENCE_KEY, 'math_threads': math_threads}


def _run_table(tmp_path, change, rows, scorer, *flags):
    """``_run`` on a temporary copy of the table with no ``exact``; ``change`` maps a row id to the
    keys it gains."""
    table = json.loads(regression.TABLE.read_text())
    for row in table['scores']:
        row.pop('exact', None)
        row.update(change.get(regression.row_id(row), {}))
    path = tmp_path / 'table.json'
    path.write_text(json.dumps(table))
    output = tmp_path / 'out.json'
    code = regression.main(['--tier', 'large', '--rows', ','.join(rows), '--output', str(output), *flags],
                           scorer=scorer, probe=_probe(), table_path=path)
    return code, json.loads(output.read_text())


def _stated_scorer(values, software=STATED):
    return _scorer(values=values, software={identifier: software for identifier in values})


@pytest.mark.unit
def test_a_production_row_one_bit_off_its_exact_value_on_a_comparable_machine_is_different(tmp_path):
    row = BY_ID[PRODUCTION]
    new = row['production_baseline'] + row['tolerance'] / 2
    change = {PRODUCTION: {'exact': _exact(math.nextafter(new, 2.0))}}
    code, output = _run_table(tmp_path, change, [PRODUCTION], _stated_scorer({PRODUCTION: new}))
    entry = output['rows'][0]
    assert code == 1 and entry['status'] == 'different' and entry['comparable'] is True
    assert entry['tolerance_verdict'] == 'within_tolerance' and entry['exact_verdict'] == 'different'
    code, output = _run_table(tmp_path, {PRODUCTION: {'exact': _exact(new)}}, [PRODUCTION],
                              _stated_scorer({PRODUCTION: new}))
    assert code == 0 and output['rows'][0]['status'] == 'equal' and output['rows'][0]['exact_verdict'] == 'equal'


@pytest.mark.unit
@pytest.mark.parametrize('software, commits', [(dict(STATED, math_threads='torch=4'), COMMITS),
                                               (dict(STATED, accelerator='cpu'), COMMITS),
                                               (STATED, dict(COMMITS, brainscore_vision=None))])
def test_a_row_off_its_exact_value_on_a_machine_that_is_not_comparable_passes_on_tolerance(tmp_path, software, commits):
    row = BY_ID[PRODUCTION]
    new = row['production_baseline'] + row['tolerance'] / 2

    def scorer(table_row):
        return dict(_stated_scorer({PRODUCTION: new}, software)(table_row), code_commits=commits)
    code, output = _run_table(tmp_path, {PRODUCTION: {'exact': _exact(math.nextafter(new, 2.0))}},
                              [PRODUCTION], scorer)
    entry = output['rows'][0]
    assert code == 0 and entry['status'] == 'within_tolerance' and entry['comparable'] is False
    assert entry['exact_verdict'] == 'not_checked' and 'not comparable' in entry['exact_reason']
    assert entry['exact_reason'].endswith('.') and any(name in entry['exact_reason'] for name in (
        'math_threads: ', 'accelerator: ', 'code_commits of brainscore_vision: '))
    code, output = _run_table(tmp_path, {PRODUCTION: {'exact': _exact(new)}}, [PRODUCTION],
                              _stated_scorer({PRODUCTION: row['production_baseline'] + 0.001}, software))
    assert code == 1 and output['rows'][0]['tolerance_verdict'] == 'different'   # the tolerance check stays


@pytest.mark.unit
def test_an_hmax_row_is_bit_for_bit_with_its_exact_value_and_else_within_0_001(tmp_path):
    value = BY_ID[HMAX]['value']
    new = value + 5e-4
    code, output = _run_table(tmp_path, {HMAX: {'exact': _exact(new)}}, [HMAX], _stated_scorer({HMAX: new}))
    entry = output['rows'][0]
    assert code == 0 and entry['status'] == 'equal' and entry['exact_verdict'] == 'equal'
    assert entry['leaderboard_delta'] == new - BY_ID[HMAX]['production_baseline']
    code, output = _run_table(tmp_path, {HMAX: {'exact': _exact(new)}}, [HMAX],
                              _stated_scorer({HMAX: math.nextafter(new, 2.0)}))
    assert code == 1 and output['rows'][0]['exact_verdict'] == 'different'
    code, output = _run_table(tmp_path, {}, [HMAX], _stated_scorer({HMAX: new}))
    entry = output['rows'][0]
    assert code == 0 and entry['status'] == 'within_tolerance' and entry['exact_verdict'] == 'not_checked'
    code, output = _run_table(tmp_path, {}, [HMAX], _stated_scorer({HMAX: value + 0.002}))
    assert code == 1 and output['rows'][0]['status'] == 'different'


@pytest.mark.unit
def test_a_row_that_expects_na_passes_with_na_and_is_different_with_a_value(tmp_path):
    def na(row):
        return dict(_scorer()(row), value_hex=math.nan.hex(), status='N/A', reason='no recording')
    for identifier in (PRODUCTION, REFERENCE):
        change = {identifier: {'expected_status': 'N/A'}}
        code, output = _run_table(tmp_path, change, [identifier], na)
        entry = output['rows'][0]
        assert code == 0 and entry['status'] == 'equal' and entry['expected_status'] == 'N/A'
        assert entry['new_value'] is None and 'no recording' in entry['reason']
        code, output = _run_table(tmp_path, change, [identifier], _scorer())
        assert code == 1 and output['rows'][0]['status'] == 'different'
    code, output = _run_table(tmp_path, {PRODUCTION: {'expected_status': 'value'}}, [PRODUCTION], na)
    assert code == 1 and output['rows'][0]['status'] == 'error'


@pytest.mark.unit
@pytest.mark.parametrize('change', [{'expected_status': 'n/a'}, {'exact': dict(_exact(0.5), environment='other')},
                                    {'exact': {'value_hex': 'nan', 'environment': REFERENCE_KEY,
                                               'math_threads': 'torch=8'}},
                                    {'exact': {'value_hex': (0.5).hex(), 'environment': REFERENCE_KEY}}])
def test_a_row_with_an_unusable_expected_status_or_exact_exits_2_before_any_scoring(tmp_path, change):
    scorer = _scorer()
    code, output = _run_table(tmp_path, {PRODUCTION: change}, [PRODUCTION], scorer)
    assert code == 2 and scorer.seen == [] and output['error']
    scorer = _scorer()
    code, output = _run_table(tmp_path, {REFERENCE: {'exact': _exact(0.5)}}, [REFERENCE], scorer)
    assert code == 2 and scorer.seen == [] and 'only a production row' in output['error']


@pytest.mark.unit
def test_the_candidate_table_gains_exact_only_in_a_stated_environment_and_only_for_rows_without_one(tmp_path):
    other = 'production:legacy/alexnet:MajajHong2015.IT-pls'
    rows = [PRODUCTION, HMAX, other, REFERENCE]
    scorer = _scorer(software={PRODUCTION: STATED, HMAX: STATED})       # ``other`` runs in a not stated one
    candidate = tmp_path / 'candidate.json'
    code, output = _run_table(tmp_path, {HMAX: {'exact': _exact(BY_ID[HMAX]['value'], 'torch=4')}}, rows, scorer,
                              '--candidate-table', str(candidate))
    assert code == 0 and output['candidate_table']['exact_rows'] == [PRODUCTION]
    written = {regression.row_id(row): row for row in json.loads(candidate.read_text())['scores']}
    assert written[PRODUCTION]['exact'] == _exact(BY_ID[PRODUCTION]['value'])
    assert written[HMAX]['exact']['math_threads'] == 'torch=4'          # an exact row keeps its own
    assert 'exact' not in written[other] and 'exact' not in written[REFERENCE]
    assert json.loads(regression.TABLE.read_text()) == TABLE            # the table in the checkout is unchanged
    new_machine = dict(STATED, environment_fingerprint='e' * 64)
    code, output = _run_table(tmp_path, {}, [PRODUCTION], _scorer(software={PRODUCTION: new_machine}),
                              '--candidate-table', str(candidate))
    table = json.loads(candidate.read_text())
    assert table['scores'][[regression.row_id(row) for row in table['scores']].index(PRODUCTION)]['exact'][
        'environment'] == 'candidate-eeeeeeeeeeee'
    assert table['environments']['candidate-eeeeeeeeeeee'] == {
        'description': 'the machine of a score regression run (candidate)', 'fingerprint': 'e' * 64,
        'accelerator': STATED['accelerator']}


@pytest.mark.unit
def test_the_present_rows_state_usable_keys_and_compare_as_before(tmp_path):
    assert not any('expected_status' in row for row in TABLE['scores'])
    for row in TABLE['scores']:
        regression.check_row_rules(row, TABLE['environments'])
    output = tmp_path / 'out.json'
    assert _main(['--tier', 'medium', '--output', str(output)], _scorer()) == 0
    rows = json.loads(output.read_text())['rows']
    assert len(rows) == 37 and {row['status'] for row in rows} == {'equal'}
    assert all(row['expected_status'] == 'value' for row in rows)
    for row in rows:
        if row['kind'] == 'production':
            assert row['tolerance_verdict'] == 'within_tolerance' and row['exact_verdict'] == 'not_checked'


def _stored_measurement(row):
    """What a scorer returns when a row gives its stored measurement again: the bits, the environment and the threads
    of ``value`` (a reference row) or of ``exact`` (a production row)."""
    exact = row.get('exact')
    stored = exact or {'value_hex': float(row['value']).hex(), 'environment': row['environment'],
                       'math_threads': row['math_threads']}
    environment = TABLE['environments'][stored['environment']]
    return {'value_hex': stored['value_hex'], 'code_commits': COMMITS,
            'software': {'environment_fingerprint': environment['fingerprint'],
                         'accelerator': environment['accelerator'], 'math_threads': stored['math_threads']}}


@pytest.mark.unit
def test_on_the_reference_machine_each_of_the_37_rows_is_compared_bit_for_bit(tmp_path):
    rows = regression.select_rows(TABLE, TIERS, 'medium')
    assert len(rows) == 37
    assert regression.environment_mismatch(rows, TABLE['environments'], _probe()()) == []
    output = tmp_path / 'out.json'
    assert _main(['--tier', 'medium', '--output', str(output), '--require-bit-for-bit'], _stored_measurement) == 0
    results = json.loads(output.read_text())['rows']
    assert len(results) == 37
    for entry in results:
        assert entry['status'] == 'equal' and entry['comparable'] is True, entry['id']
        if entry['kind'] == 'production':
            assert entry['exact_verdict'] == 'equal', entry['id']
            assert entry['tolerance_verdict'] == 'within_tolerance', entry['id']

    def one_bit_off(row):
        stored = _stored_measurement(row)
        return dict(stored, value_hex=math.nextafter(float.fromhex(stored['value_hex']), 2.0).hex())
    assert _main(['--tier', 'medium', '--output', str(output), '--require-bit-for-bit'], one_bit_off) == 1
    assert {entry['status'] for entry in json.loads(output.read_text())['rows']} == {'different'}


def _image_pass(tmp_path, rows, scorer=None, table_change=None):
    """The result file of an image pass of ``rows`` (the baseline of a rebuild pass)."""
    folder = tmp_path / 'image'
    folder.mkdir(exist_ok=True)
    code, output = _run_table(folder, table_change or {}, rows, scorer or _scorer())
    assert output['mode'] == 'image' and output['exit_code'] == code
    return folder / 'out.json'


def _rebuild(tmp_path, rows, scorer, baseline, change=None, *flags):
    return _run_table(tmp_path, change or {}, rows, scorer, '--baseline', str(baseline), *flags)


@pytest.mark.unit
def test_a_rebuild_gives_equal_drift_and_changed_inside_and_outside_the_row_class(tmp_path):
    rows = [PRODUCTION, HMAX, REFERENCE]
    baseline = _image_pass(tmp_path, rows)
    inside = BY_ID[PRODUCTION]['value'] + 5e-4      # the leaderboard tolerance (0.01) is not used
    outside = BY_ID[HMAX]['value'] + 0.002
    code, output = _rebuild(tmp_path, rows, _scorer(values={PRODUCTION: inside, HMAX: outside}), baseline)
    assert code == 0 and output['mode'] == 'rebuild'
    assert [row['status'] for row in output['rows']] == ['drift', 'changed', 'equal']
    assert output['rows'][1]['table_status'] == 'different'      # the table verdict is kept, not used
    line = output['drift_table'][0]
    assert line == {'id': PRODUCTION, 'baseline_hex': float(BY_ID[PRODUCTION]['value']).hex(),
                    'new_hex': inside.hex(), 'difference': inside - BY_ID[PRODUCTION]['value'],
                    'tolerance_class': regression.REBUILD_LIMIT, 'verdict': 'drift'}
    assert output['counts'] == {'equal': 1, 'drift': 1, 'changed': 1, 'error': 0}
    assert [row['tolerance_class'] for row in output['rows']] == [0.001] * 3
    assert output['baseline']['environment_fingerprint'] == output['environment_fingerprint']
    assert output['package_differences'] is None      # the fake probe records no versions


@pytest.mark.unit
def test_a_row_in_a_rebuild_uses_its_rebuild_tolerance_or_the_limit_0_001(tmp_path):
    value = BY_ID[REFERENCE]['value']
    one_bit, far = math.nextafter(value, 2.0), value + 0.0011
    baseline = _image_pass(tmp_path, [REFERENCE])
    stated = {REFERENCE: {'rebuild_tolerance': 1e-6}}
    for new, verdict in ((value, 'equal'), (one_bit, 'drift'), (far, 'changed')):
        code, output = _rebuild(tmp_path, [REFERENCE], _scorer(values={REFERENCE: new}), baseline, stated)
        assert code == 0 and output['rows'][0]['status'] == verdict and output['rows'][0]['tolerance_class'] == 1e-6
    for new, verdict in ((value, 'equal'), (one_bit, 'drift'), (value + 9e-4, 'drift'), (far, 'changed')):
        code, output = _rebuild(tmp_path, [REFERENCE], _scorer(values={REFERENCE: new}), baseline)
        line = output['drift_table'][0]
        assert code == 0 and line['verdict'] == verdict and line['tolerance_class'] == 0.001
    assert line['difference'] == far - value and 'not_stated_note' not in output
    for bad in (-1, 0.002, math.inf, 'small'):
        scorer = _scorer()
        code, output = _run_table(tmp_path, {REFERENCE: {'rebuild_tolerance': bad}}, [REFERENCE], scorer)
        assert code == 2 and scorer.seen == [] and 'rebuild_tolerance' in output['error'], bad


@pytest.mark.unit
def test_a_rebuild_row_without_a_value_on_either_side_is_an_error(tmp_path):
    rows = [REFERENCE, OTHER_REFERENCE]
    baseline = _image_pass(tmp_path, rows, _scorer(raises={OTHER_REFERENCE}))
    code, output = _rebuild(tmp_path, rows, _scorer(raises={REFERENCE}), baseline)
    assert code == 1 and [row['status'] for row in output['rows']] == ['error', 'error']
    code, output = _rebuild(tmp_path, rows[:1], _scorer(), _image_pass(tmp_path, rows[:1]))
    assert code == 0


@pytest.mark.unit
def test_a_baseline_of_other_commits_or_rows_or_with_bit_for_bit_exits_2_before_any_scoring(tmp_path):
    baseline = _image_pass(tmp_path, [REFERENCE, PRODUCTION])
    written = json.loads(baseline.read_text())
    other_commit = tmp_path / 'other-commit.json'
    other_commit.write_text(json.dumps(dict(written, code_commits=dict(COMMITS, brainscore='e' * 40))))
    rebuilt = tmp_path / 'rebuilt.json'
    rebuilt.write_text(json.dumps(dict(written, mode='rebuild')))
    cases = [([REFERENCE], baseline, ()), ([REFERENCE, PRODUCTION], other_commit, ()),
             ([REFERENCE, PRODUCTION], rebuilt, ()), ([REFERENCE, PRODUCTION], tmp_path / 'none.json', ()),
             ([REFERENCE, PRODUCTION], baseline, ('--require-bit-for-bit',))]
    for rows, path, flags in cases:
        scorer = _scorer()
        code, output = _rebuild(tmp_path, rows, scorer, path, None, *flags)
        assert code == 2 and scorer.seen == [] and output['error'] and output['mode'] == 'rebuild', path


@pytest.mark.unit
def test_a_rebuild_reports_the_package_differences_and_a_candidate_table_with_a_note(tmp_path):
    rows = [REFERENCE, OTHER_REFERENCE, PRODUCTION]
    baseline = _image_pass(tmp_path, rows)
    written = json.loads(baseline.read_text())
    written['software_versions'] = {'numpy': '1.26.4', 'torch': '2.6.0'}
    baseline.write_text(json.dumps(written))
    moved = math.nextafter(BY_ID[REFERENCE]['value'], 2.0)
    far = BY_ID[PRODUCTION]['value'] + 1.0
    probe = lambda: dict(_probe()(), software=dict(_probe()()['software'], numpy='2.0.0', torch='2.6.0'))
    candidate = tmp_path / 'candidate.json'
    output_path = tmp_path / 'out.json'
    code = regression.main(['--tier', 'large', '--rows', ','.join(rows), '--output', str(output_path),
                            '--baseline', str(baseline), '--candidate-table', str(candidate)],
                           scorer=_scorer(values={REFERENCE: moved, PRODUCTION: far}), probe=probe)
    output = json.loads(output_path.read_text())
    assert code == 0 and output['package_differences'] == {'numpy': ['1.26.4', '2.0.0']}
    assert output['candidate_table']['changed_rows'] == sorted([REFERENCE, PRODUCTION])
    table = json.loads(candidate.read_text())
    assert list(table)[0] == 'rebuild_note' and 'new environment' in table['rebuild_note']
    values = {regression.row_id(row): row['value'] for row in table['scores']}
    assert values[REFERENCE] == moved and values[PRODUCTION] == far
    assert values[OTHER_REFERENCE] == BY_ID[OTHER_REFERENCE]['value']
    assert json.loads(regression.TABLE.read_text()) == TABLE


@pytest.mark.unit
def test_a_candidate_key_of_another_accelerator_is_never_reused():
    environments = {'candidate-eeeeeeeeeeee': {'fingerprint': 'e' * 64, 'accelerator': 'NVIDIA L4'}}
    key = regression._environment_key(environments, dict(STATED, environment_fingerprint='e' * 64))
    assert key == 'candidate-eeeeeeeeeeee-2' and environments[key]['accelerator'] == STATED['accelerator']
    assert environments['candidate-eeeeeeeeeeee']['accelerator'] == 'NVIDIA L4'
    assert regression._environment_key(environments, dict(STATED, environment_fingerprint='e' * 64)) == key


@pytest.mark.unit
def test_the_stored_thread_record_of_a_production_row_falls_back_to_its_exact(tmp_path):
    code, output = _run_table(tmp_path, {PRODUCTION: {'exact': _exact(0.5, 'torch=4')}}, [PRODUCTION], _scorer())
    assert output['rows'][0]['stored_math_threads'] == 'torch=4'
    code, output = _run_table(tmp_path, {}, [REFERENCE], _scorer())
    assert output['rows'][0]['stored_math_threads'] == BY_ID[REFERENCE]['math_threads']


PRODUCTION_VALUES = ROOT / 'tests' / 'fixtures' / 'production-values.csv'
VALUE_COLUMNS = ['model', 'benchmark', 'benchmark_version', 'value', 'tolerance', 'source', 'date',
                 'production_model_id', 'value_kind', 'note']
EXPORT_SOURCE = 'joined_db_scores_all.csv (production database export; newest row 2026-05-21)'


def _value_lines():
    import csv
    with PRODUCTION_VALUES.open(newline='') as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == VALUE_COLUMNS
        return list(reader)


def _planned_legacy(name=None):
    return [item for tier, entry in TIERS.items() if name in (None, tier)
            for item in entry.get('planned', []) if 'subject' in item]


@pytest.mark.unit
def test_the_production_values_file_has_79_unique_pairs_of_finite_or_empty_numbers():
    lines = _value_lines()
    assert len(lines) == 79
    pairs = [(line['model'], line['benchmark'], line['benchmark_version']) for line in lines]
    assert len(set(pairs)) == 79 and len({pair[:2] for pair in pairs}) == 79
    for line in lines:
        for key in ('value', 'tolerance'):
            assert line[key] == '' or math.isfinite(float(line[key])), line
        assert line['benchmark_version'].isdigit(), line
    assert sum(line['value'] == '' for line in lines) == 4
    assert sum(line['tolerance'] == '' for line in lines) == 10        # 4 with no value, 6 of regnet_y_400mf
    assert all(line['source'] == ('' if line['value'] == '' else EXPORT_SOURCE) for line in lines)


@pytest.mark.unit
def test_each_production_value_line_names_its_production_model_id():
    lines = _value_lines()
    # a pair with a production value has the id of its model; the 4 pairs with none have no id
    for line in lines:
        assert (line['production_model_id'] == '') is (line['value'] == ''), line
        assert line['production_model_id'] == '' or line['production_model_id'].isdigit(), line
    models = {}
    for line in lines:
        if line['production_model_id']:
            models.setdefault(line['model'], set()).add(line['production_model_id'])
    assert all(len(ids) == 1 for ids in models.values()), models
    assert models['CORnet-S'] == {'849'}
    assert all(line['note'] == '5 production models have this name (ids 533,836,848,849,1526); '
               'the public one is used' for line in lines if line['model'] == 'CORnet-S')


@pytest.mark.unit
def test_each_planned_legacy_entry_has_exactly_one_line_in_the_production_values_and_the_reverse():
    lines = {(f"legacy/{line['model']}", line['benchmark'], int(line['benchmark_version'])): line
             for line in _value_lines()}
    entries = _planned_legacy()
    keys = [(item['subject'], item['benchmark'], item['benchmark_version']) for item in entries]
    assert len(keys) == len(set(keys)) == 79 and set(keys) == set(lines)
    for item, key in zip(entries, keys):
        assert set(item) - {'hold'} == {'subject', 'benchmark', 'benchmark_version', 'production'}, item
        assert item['production'] is (lines[key]['value'] != ''), item
        if not item['production']:
            assert 'production_baseline' in item['hold'], item
    holds = {(item['subject'], item['benchmark']) for item in entries if 'hold' in item}
    assert len(holds) == 10
    regnet = {('legacy/regnet_y_400mf', item['benchmark']) for item in entries
              if item['subject'] == 'legacy/regnet_y_400mf'}
    unknown = {(item['subject'], item['benchmark']) for item in entries if not item['production']}
    assert len(regnet) == 6 and len(unknown) == 4 and holds == regnet | unknown
    # their production values differ at the fifth decimal: no hold
    v1 = {line['model']: float(line['value']) for line in lines.values()
          if line['benchmark'] == 'FreemanZiemba2013.V1-pls'}
    assert v1['shufflenet_v2_x1_0'] == 0.2049691159939282
    assert v1['convnext_large:fb_in22k_ft_in1k'] == 0.2049361885222521
    for subject in ('legacy/shufflenet_v2_x1_0', 'legacy/convnext_large:fb_in22k_ft_in1k'):
        assert (subject, 'FreemanZiemba2013.V1-pls') not in holds
        assert (subject, 'FreemanZiemba2013.V2-pls') not in holds


@pytest.mark.unit
def test_the_tiers_note_states_the_export_and_the_pairs_without_a_production_value():
    note = json.loads(regression.TIERS.read_text())['note']
    assert 'production database export whose newest row is 2026-05-21, not from the live database' in note
    assert ('75 of the 79 pairs have a production value; 4 have none and are compared with our own '
            'stored value only') in note
    assert 'production_model_id' in note
    for path in (regression.TIERS, PRODUCTION_VALUES):
        assert "owner's value" not in path.read_text()


@pytest.mark.unit
def test_the_planned_legacy_entries_are_planned_only_and_the_tier_rows_keep_their_content():
    assert [len(_planned_legacy(name)) for name in regression.TIER_NAMES] == [1, 4, 74]
    assert len(_ids('small')) == 12 and len(_ids('medium')) == 37 and set(_ids('large')) == set(_ids('medium'))
    held = {(row['subject'], row['benchmark']) for row in TABLE['scores']}
    tier_ids = {identifier for name in regression.TIER_NAMES for identifier in _ids(name)}
    for item in _planned_legacy():
        assert (item['subject'], item['benchmark']) not in held, item
        assert not any(identifier.endswith(f":{item['subject']}:{item['benchmark']}") for identifier in tier_ids)
    moves = json.loads(regression.TIERS.read_text())['pending_moves']
    assert len(moves) == 6 and all(move['id'] in _ids('medium') and move['to'] == 'large' for move in moves)
    assert {move['note'] for move in moves} == {
        "moves to large when the 5 new small and medium rows enter their tiers; needs the owner's word"}


@pytest.mark.unit
@pytest.mark.parametrize('tier', regression.TIER_NAMES)
def test_a_planned_entry_is_never_scored_and_never_changes_the_exit_code(tmp_path, tier, capsys):
    scorer = _scorer()
    output = tmp_path / 'out.json'
    assert _main(['--tier', tier, '--output', str(output)], scorer) == 0
    result = json.loads(output.read_text())
    planned = [item for item in result['planned'] if 'subject' in item]
    assert len(planned) == len(_planned_legacy(tier))
    assert {item['status'] for item in result['planned']} == {'planned, not run'}
    assert len(scorer.seen) == len(_ids(tier)) and not any(
        identifier.partition(':')[2] == f"{item['subject']}:{item['benchmark']}"
        for identifier in scorer.seen for item in planned)
    printed = capsys.readouterr().out
    assert all(f"planned, not run: {item['subject']}:{item['benchmark']}" in printed for item in planned)


@pytest.mark.unit
@pytest.mark.parametrize('identifier', ['production:legacy/distilgpt2:Pereira2018.243sentences-ridge',
                                        'reference:legacy/convnext_large:fb_in22k_ft_in1k:FreemanZiemba2013.V1-pls'])
def test_a_planned_legacy_id_in_rows_exits_2_and_names_pairs(tmp_path, identifier, capsys):
    scorer = _scorer()
    code, output = _run(tmp_path, [identifier], scorer)
    assert code == 2 and scorer.seen == [] and '--pairs' in output['error'] and identifier in output['error']
    assert '--pairs' in capsys.readouterr().err


@pytest.mark.unit
def test_a_planned_legacy_pair_whose_subject_holds_a_colon_is_scored_with_pairs(tmp_path):
    pair = 'legacy/convnext_large:fb_in22k_ft_in1k:FreemanZiemba2013.V1-pls'
    scorer = _scorer(values={f'pair:{pair}': 0.2})
    output = tmp_path / 'out.json'
    assert _main(['--tier', 'large', '--pairs', pair, '--output', str(output)], scorer) == 0
    row = json.loads(output.read_text())['rows'][0]
    assert row['status'] == 'reported' and scorer.seen == [f'pair:{pair}']
    selected = regression.select_rows(TABLE, TIERS, 'large', None, [pair])
    assert (selected[0]['subject'], selected[0]['benchmark']) == (
        'legacy/convnext_large:fb_in22k_ft_in1k', 'FreemanZiemba2013.V1-pls')


@pytest.mark.unit
def test_the_evidence_texts_for_another_environment_and_the_hmax_rows():
    evidence = json.loads(regression.TIERS.read_text())['evidence']
    assert evidence['other_environment'] == [
        'Stored on an A10G, run on an A10G: 11 of 11 cells equal bit for bit. The stored runs came from four '
        'different environment fingerprints and several code commits; the run used a fifth fingerprint.',
        'Stored on an L40S, run on an A10G: 8 of 8 cells differ, by 1.6e-8 to 4.4e-5. The stored runs also used '
        'older code (unified `86f3d358`), so the GPU type and the code change are not separated.']
    assert evidence['source'] == (
        "the coordinator's records `cloud_verify/board_cells_at_risk_2026-12-08/RESULT.md` and "
        "`cloud_verify/board_cells_at_risk_14_2026-12-08/RESULT.md` (19 cells; not in a repository)")
    hmax = [row for row in TABLE['scores'] if row['subject'] == 'legacy/hmax' and row.get('tolerance') == 0.001]
    assert len(hmax) == 3 and all(row['evidence'].endswith(
        'in the proof of 2026-12-08 the three rows were equal to the first proof on the same environment; '
        '0.001 is the fallback for a machine that is not comparable') for row in hmax)


@pytest.mark.unit
@pytest.mark.parametrize('overwritten', ['table', 'tiers', 'baseline'])
def test_an_output_that_is_an_input_exits_2_and_leaves_the_input_as_it_was(tmp_path, overwritten):
    table, tiers, baseline = tmp_path / 'table.json', tmp_path / 'tiers.json', tmp_path / 'baseline.json'
    table.write_text(regression.TABLE.read_text())
    tiers.write_text(regression.TIERS.read_text())
    baseline.write_text('{"rows": []}\n')
    paths = {'table': table, 'tiers': tiers, 'baseline': baseline}
    before = {name: path.read_bytes() for name, path in paths.items()}
    scorer = _scorer()
    flags = ['--baseline', str(baseline)] if overwritten == 'baseline' else []
    code = regression.main(['--tier', 'large', '--rows', REFERENCE, '--output', str(paths[overwritten]), *flags],
                           scorer=scorer, probe=_probe(), table_path=table, tiers_path=tiers)
    assert code == 2 and scorer.seen == []
    assert {name: path.read_bytes() for name, path in paths.items()} == before


@pytest.mark.unit
@pytest.mark.parametrize('overwritten', ['table', 'tiers', 'baseline', None])
def test_an_output_that_is_a_hard_link_to_an_input_exits_2(tmp_path, overwritten):
    """Another name of the same file is the same input: the check compares the files, not their names."""
    table, tiers, baseline = tmp_path / 'table.json', tmp_path / 'tiers.json', tmp_path / 'baseline.json'
    table.write_text(regression.TABLE.read_text())
    tiers.write_text(regression.TIERS.read_text())
    baseline.write_text('{"rows": []}\n')
    paths = {'table': table, 'tiers': tiers, 'baseline': baseline}
    before = {name: path.read_bytes() for name, path in paths.items()}
    output = tmp_path / 'other-name.json'
    if overwritten is not None:
        os.link(paths[overwritten], output)
    flags = ['--baseline', str(baseline)] if overwritten == 'baseline' else []
    scorer = _scorer()
    code = regression.main(['--tier', 'large', '--rows', REFERENCE, '--output', str(output), *flags],
                           scorer=scorer, probe=_probe(), table_path=table, tiers_path=tiers)
    assert {name: path.read_bytes() for name, path in paths.items()} == before
    if overwritten is None:      # another file: scored and written as before
        assert code in (0, 1) and scorer.seen and json.loads(output.read_text())['rows']
    else:
        assert code == 2 and scorer.seen == []

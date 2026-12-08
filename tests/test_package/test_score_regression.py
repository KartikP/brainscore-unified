"""The score regression command (``tools/score_regression.py``) and its tiers, with a fake scorer.

Nothing is scored: the scorer of each test returns a value and an environment record.
"""
import importlib.util
import json
import math
import re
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
COMMITS = {'brainscore_core': 'a' * 40, 'brainscore': 'b' * 40,
           'brainscore_vision': 'c' * 40, 'brainscore_language': 'd' * 40}


def _environment(row, **change):
    """The software record of the row's own environment (comparable bit for bit), with changes."""
    environment = TABLE['environments'][row.get('environment', 'reference-2026-11-15')]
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


def _run(tmp_path, rows, scorer, *flags):
    output = tmp_path / 'out.json'
    code = regression.main(['--tier', 'large', '--rows', ','.join(rows), '--output', str(output), *flags],
                           scorer=scorer)
    return code, (json.loads(output.read_text()) if output.is_file() else None)


def _ids(name):
    return [entry['id'] for entry in TIERS[name]['rows']]


@pytest.mark.unit
def test_each_tier_id_names_exactly_one_table_row():
    for name in regression.TIER_NAMES:
        assert len(_ids(name)) == len(set(_ids(name))), name
        assert all(identifier in BY_ID for identifier in _ids(name)), name
        for entry in TIERS[name]['rows']:
            assert set(entry) == {'id', 'machine', 'mode', 'seconds'}, entry
            assert entry['mode'] in ('compare', 'report') and entry['machine'] == 'g5.4xlarge', entry
    ids = [regression.row_id(row) for row in TABLE['scores']]
    assert len(ids) == len(set(ids))
    regression.select_rows(TABLE, TIERS, 'large')          # the tiers pass the command's own check


@pytest.mark.unit
def test_tiers_are_cumulative_with_their_budgets_and_lanes():
    small, medium, large = (set(_ids(name)) for name in regression.TIER_NAMES)
    assert small <= medium <= large
    assert [TIERS[name]['budget_minutes'] for name in regression.TIER_NAMES] == [30, 120, 600]
    assert [TIERS[name]['lanes'] for name in regression.TIER_NAMES] == [1, 2, 2]
    assert len(small) == 12 and medium == set(BY_ID) and large == medium
    assert all(entry['seconds'] is not None for entry in TIERS['small']['rows'])
    assert len(TIERS['large']['planned']) == 5 and 'planned' not in TIERS['medium']


@pytest.mark.unit
def test_a_production_row_without_match_true_is_reported_and_never_changes_the_exit_code(tmp_path):
    for name in regression.TIER_NAMES:
        for entry in TIERS[name]['rows']:
            row = BY_ID[entry['id']]
            expected = 'compare' if row['kind'] == 'reference' or row.get('match') is True else 'report'
            assert entry['mode'] == expected, (name, entry['id'])
    hmax = [entry['id'] for entry in TIERS['medium']['rows'] if entry['mode'] == 'report']
    assert len(hmax) == 3 and all(':legacy/hmax:' in identifier for identifier in hmax)
    output = tmp_path / 'out.json'
    scorer = _scorer(values={identifier: 99.0 for identifier in hmax}, raises={hmax[0]})
    assert regression.main(['--tier', 'medium', '--output', str(output)], scorer=scorer) == 0
    statuses = {row['id']: row['status'] for row in json.loads(output.read_text())['rows']}
    assert [statuses[identifier] for identifier in hmax] == ['error', 'reported', 'reported']


@pytest.mark.unit
def test_with_two_lanes_each_row_runs_exactly_once(tmp_path):
    scorer = _scorer()
    output = tmp_path / 'out.json'
    assert regression.main(['--tier', 'medium', '--output', str(output)], scorer=scorer) == 0
    assert sorted(scorer.seen) == sorted(_ids('medium'))
    result = json.loads(output.read_text())
    assert result['lanes'] == 2 and [row['id'] for row in result['rows']] == _ids('medium')
    assert {row['lane'] for row in result['rows']} <= {0, 1}
    assert all('math_threads' in row['software'] for row in result['rows'])


@pytest.mark.unit
def test_lanes_and_machine_options(tmp_path):
    scorer = _scorer()
    output = tmp_path / 'out.json'
    assert regression.main(['--tier', 'small', '--lanes', '3', '--output', str(output)], scorer=scorer) == 0
    assert sorted(scorer.seen) == sorted(_ids('small')) and json.loads(output.read_text())['lanes'] == 3
    scorer = _scorer()
    assert regression.main(['--tier', 'small', '--machine', 'g6e.8xlarge', '--output', str(output)],
                           scorer=scorer) == 2
    assert regression.main(['--tier', 'small', '--lanes', '0', '--output', str(output)], scorer=scorer) == 2
    assert scorer.seen == []


@pytest.mark.unit
def test_a_large_run_lists_the_planned_entries_and_does_not_run_them(tmp_path):
    scorer = _scorer()
    output = tmp_path / 'out.json'
    assert regression.main(['--tier', 'large', '--output', str(output)], scorer=scorer) == 0
    result = json.loads(output.read_text())
    assert len(scorer.seen) == 37 and len(result['planned']) == 5
    assert {item['status'] for item in result['planned']} == {'planned, not run'}


@pytest.mark.unit
def test_a_pair_the_table_does_not_hold_is_reported_with_its_full_digits(tmp_path):
    pair = 'resnet-18:MajajHong2015public.IT-pls'
    value = 0.12345678901234567
    scorer = _scorer(values={f'pair:{pair}': value})
    output = tmp_path / 'out.json'
    assert regression.main(['--tier', 'small', '--pairs', pair, '--output', str(output)], scorer=scorer) == 0
    row = json.loads(output.read_text())['rows'][0]
    assert scorer.seen == [f'pair:{pair}'] and row['status'] == 'reported' and row['table_value'] is None
    assert float.fromhex(row['new_value']) == value and float(row['new_value_decimal']) == value
    scorer = _scorer(raises={f'pair:{pair}'})                  # a failed pair never changes the exit code
    assert regression.main(['--tier', 'small', '--pairs', pair, '--output', str(output)], scorer=scorer) == 0
    scorer = _scorer()                                         # a pair in the table: use --rows
    assert regression.main(['--tier', 'small', '--pairs', 'gpt2-small:LeBel2023-UTS03-encoding-smoke',
                            '--output', str(output)], scorer=scorer) == 2
    assert scorer.seen == []


@pytest.mark.unit
def test_equal_rows_give_exit_0_and_the_output_keys(tmp_path):
    code, output = _run(tmp_path, [REFERENCE, PRODUCTION], _scorer())
    assert code == 0 and output['lanes'] == 2
    assert [row['status'] for row in output['rows']] == ['equal', 'within_tolerance']
    assert output['code_commits'] == COMMITS and output['budget_minutes'] == 600
    assert output['environment_fingerprint'] == TABLE['environments']['reference-2026-11-15']['fingerprint']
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
def test_a_reference_row_in_another_environment_is_not_comparable(tmp_path, change):
    row = BY_ID[REFERENCE]
    scorer = _scorer(software={REFERENCE: _environment(row, **change)})
    code, output = _run(tmp_path, [REFERENCE], scorer)          # the value is equal bit for bit
    assert code == 0 and output['rows'][0]['status'] == 'not_comparable'
    code, output = _run(tmp_path, [REFERENCE], scorer, '--require-bit-for-bit')
    assert code == 3 and output['rows'][0]['status'] == 'not_comparable'


@pytest.mark.unit
def test_an_unknown_code_commit_makes_a_row_not_comparable(tmp_path):
    plain = _scorer()

    def unknown_commit(row):
        result = plain(row)
        return dict(result, code_commits=dict(COMMITS, brainscore_vision=None))
    code, output = _run(tmp_path, [REFERENCE], unknown_commit, '--require-bit-for-bit')
    assert code == 3 and output['rows'][0]['status'] == 'not_comparable'


@pytest.mark.unit
def test_a_row_whose_scorer_raises_is_an_error_and_the_others_still_run(tmp_path):
    scorer = _scorer(raises={REFERENCE})
    code, output = _run(tmp_path, [REFERENCE, OTHER_REFERENCE, PRODUCTION], scorer, '--lanes', '1')
    assert code == 1
    assert scorer.seen == [REFERENCE, OTHER_REFERENCE, PRODUCTION]
    assert [row['status'] for row in output['rows']] == ['error', 'equal', 'within_tolerance']
    assert 'weights not found' in output['rows'][0]['error']
    assert output['counts']['error'] == 1


@pytest.mark.unit
@pytest.mark.parametrize('rows', [[REFERENCE, 'reference:no-such-model:no-such-benchmark'],
                                  ['not-an-id'],
                                  [REFERENCE, REFERENCE]])
def test_a_row_that_cannot_be_selected_exits_2_before_any_scoring(tmp_path, rows):
    scorer = _scorer()
    code, output = _run(tmp_path, rows, scorer)
    assert code == 2 and scorer.seen == [] and output is None


@pytest.mark.unit
def test_a_usage_error_exits_2(tmp_path):
    scorer = _scorer()
    assert regression.main(['--tier', 'huge', '--output', str(tmp_path / 'o.json')], scorer=scorer) == 2
    assert regression.main(['--tier', 'small'], scorer=scorer) == 2
    assert scorer.seen == []


@pytest.mark.unit
def test_a_tier_scores_its_rows_in_order(tmp_path):
    scorer = _scorer()
    output = tmp_path / 'out.json'
    assert regression.main(['--tier', 'small', '--output', str(output)], scorer=scorer) == 0
    assert scorer.seen == _ids('small')
    assert json.loads(output.read_text())['selection'] == 'tier'


@pytest.mark.unit
def test_each_row_runs_in_a_new_process_with_a_new_store(monkeypatch):
    calls = []

    def fake_run(command, env, check):
        store = Path(env['RESULTCACHING_HOME'])
        assert store.is_dir() and not any(store.iterdir())
        calls.append((command, store))
        Path(command[-1]).write_text(json.dumps({'value_hex': (0.5).hex(), 'software': {}, 'code_commits': {}}))
        return type('Completed', (), {'returncode': 0})()
    monkeypatch.setattr(regression.subprocess, 'run', fake_run)
    rows = [BY_ID[REFERENCE], BY_ID[OTHER_REFERENCE]]
    assert [regression.score_in_process(row)['value_hex'] for row in rows] == [(0.5).hex()] * 2
    assert calls[0][1] != calls[1][1] and not any(store.exists() for _, store in calls)
    assert calls[0][0][2:5] == ['--score-one', 'gpt2-small', 'LeBel2023-UTS03-encoding-smoke']


@pytest.mark.unit
def test_a_failed_scoring_process_raises(monkeypatch):
    def fake_run(command, env, check):
        Path(command[-1]).write_text(json.dumps({'error': 'KeyError: x'}))
        return type('Completed', (), {'returncode': 1})()
    monkeypatch.setattr(regression.subprocess, 'run', fake_run)
    with pytest.raises(RuntimeError, match='KeyError: x'):
        regression.score_in_process(BY_ID[REFERENCE])

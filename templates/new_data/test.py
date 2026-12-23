"""Tests are the spec. Data should: register under both ids, load, and be shaped so a
benchmark can actually use it.

The last part is what these check hardest. A stimulus set and an assembly can each look
fine alone and still be unusable together — mismatched ids, a missing modality column, a
single coord that never becomes a MultiIndex. Every assertion below corresponds to a real
failure mode, named in its message.
"""
import os

os.environ.setdefault('RESULTCACHING_DISABLE', '1')

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def brainscore_home(tmp_path, monkeypatch):
    """The example loader writes its images to the data home: use a temporary one."""
    monkeypatch.setenv('BRAINSCORE_DATA_HOME', str(tmp_path))


def test_registered_under_both_ids():
    import brainscore
    assert 'your-stimuli' in brainscore.stimulus_set_registry
    assert 'your-measurements' in brainscore.data_registry


def check_dispatchable(stimuli):
    """A stimulus set a session can send: a recognized column, and real files or inline text."""
    assert len(stimuli) > 0
    assert 'stimulus_id' in stimuli.columns

    # A column feeds a channel only when it is in the catalog's column table;
    # without one, a session sends the subject nothing.
    from brainscore_core.io_catalog import stimulus_columns
    columns = stimulus_columns()
    present = set(columns) & set(stimuli.columns)
    assert present, (
        f'no recognized modality column in {list(stimuli.columns)}; a model cannot '
        f'tell what kind of data this is')
    file_backed = {column for column in present if columns[column] != 'text'}
    inline = present - file_backed                      # text carries its content in the table

    if file_backed:
        # Only file-backed modalities need paths on disk: a real model opens them.
        assert hasattr(stimuli, 'stimulus_paths'), (
            'file-backed stimuli need a stimulus_paths mapping')
        for stimulus_id in stimuli['stimulus_id'].values:
            path = stimuli.stimulus_paths[stimulus_id]
            assert os.path.exists(path), (
                f'stimulus_paths[{stimulus_id!r}] -> missing {path}')
    else:
        column = sorted(inline)[0]
        values = [str(v).strip() for v in stimuli[column].values]
        assert all(values), f'empty {column!r} values; inline stimuli carry their content'


def test_stimulus_set_is_loadable_and_dispatchable():
    import brainscore
    check_dispatchable(brainscore.load_stimulus_set('your-stimuli'))


def test_assembly_is_loadable_and_well_formed():
    import brainscore
    assembly = brainscore.load_dataset('your-measurements')

    assert 'presentation' in assembly.dims and 'neuroid' in assembly.dims
    assert np.isfinite(np.asarray(assembly.values)).all(), 'measurements contain NaN/inf'

    # `assembly['name']` reads both plain coords and MultiIndex levels; `.coords` alone
    # under-reports, which is how missing metadata goes unnoticed.
    for coord in ('stimulus_id', 'neuroid_id'):
        assert assembly[coord] is not None

    # Two coords per axis, or brainio never builds the MultiIndex and metrics later fail
    # with "no stimulus_id on the presentation axis".
    levels = set(assembly.indexes['presentation'].names or [])
    assert len(levels) >= 2, (
        f'presentation axis carries {levels}; give it at least two coords so the '
        f'MultiIndex is built')


def test_assembly_and_stimulus_set_agree():
    """The pairing benchmarks depend on, and the easiest thing to get subtly wrong.

    A subset check is NOT enough. A model predicts one row per stimulus in the set, so
    if the assembly is missing even one measurement the prediction and target have
    different lengths and the metric fails — while a subset assertion happily passes.
    That is the shape of a half-finished data conversion, so check for it exactly.
    """
    import brainscore
    check_agrees(brainscore.load_stimulus_set('your-stimuli'), brainscore.load_dataset('your-measurements'))


def check_agrees(stimuli, assembly):
    """One row per stimulus, or one row per trial with a `repetition` coord, and the same ids."""
    in_stimuli = np.asarray(stimuli['stimulus_id'].values).astype(str).tolist()
    in_assembly = np.asarray(assembly['stimulus_id'].values).astype(str).tolist()

    assert len(set(in_stimuli)) == len(in_stimuli), 'duplicate stimulus_id in the stimulus set'
    try:            # repeated trials: one row per (stimulus_id, repetition)
        rows = list(zip(in_assembly, np.asarray(assembly['repetition'].values).tolist()))
    except KeyError:
        rows = in_assembly
    assert len(set(rows)) == len(rows), (
        'duplicate stimulus_id in the assembly. For repeated trials, give each row a '
        '`repetition` coord on presentation (0, 1, ...); each (stimulus_id, repetition) once')
    assert set(in_assembly) == set(in_stimuli), (
        f'stimulus_id sets differ — measured but not shown: '
        f'{sorted(set(in_assembly) - set(in_stimuli))[:5]}; '
        f'shown but not measured: {sorted(set(in_stimuli) - set(in_assembly))[:5]}. '
        f'If your dataset genuinely measures only a subset, filter the stimulus set to '
        f'the measured ids so a model is never asked to predict rows you cannot score.')


def test_carries_the_coord_metrics_stratify_on():
    """Cross-validated metrics split by a presentation coord and fail loudly without it."""
    import brainscore
    assembly = brainscore.load_dataset('your-measurements')
    try:
        values = np.asarray(assembly['object_name'].values)
    except KeyError:                                          # pragma: no cover
        pytest.fail("no 'object_name' on the presentation axis; cross-validated metrics "
                    "stratify on it and raise 'Expected stratification coordinate'. "
                    "Rename to match your metric if you use a different coord.")
    assert len(set(values)) >= 2, 'stratification needs at least two categories'


def test_participant_choices_match_the_stimuli():
    """Behavioral data: one row per (participant, trial), the chosen label as the value."""
    import brainscore
    stimuli = brainscore.load_stimulus_set('your-stimuli')
    choices = brainscore.load_dataset('your-choices')
    assert set(np.asarray(choices['stimulus_id'].values).astype(str)) <= set(stimuli['stimulus_id'])
    assert len(set(np.asarray(choices['participant'].values))) >= 2
    assert set(np.unique(choices.values)) <= {'alpha', 'beta', 'gamma', 'delta'}

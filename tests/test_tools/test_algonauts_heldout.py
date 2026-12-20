"""Unit tests for the Algonauts held-out prediction path + Codabench bundler.

The heavy feature extraction + real ridge fit run on EC2 (need the downloaded
stimuli/assembly). These cover the data-free submission .zip layout; the ridge
is tested in ``tests/test_metrics/test_encoding.py``.
"""
import zipfile

import numpy as np
import pytest

from brainscore_core.supported_data_standards.brainio.assemblies import NeuroidAssembly
from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet

# The Codabench submission bundler is an operational driver, not library code — it
# deliberately does not ship (see test_data_plugins.py, which forbids it inside the
# benchmark package). Import it INSIDE the fixture rather than at module scope: a
# module-level importorskip raises during collection, which would take any other
# test of this module down with it on a checkout lacking the local driver.
_BUNDLER_NAMES = ('build_submission', 'write_submission_zip',
                  'SCHAEFER_N_PARCELS', 'SPLIT_NPY_NAME')


@pytest.fixture(scope='class')
def bundler():
    """Import the local submission bundler, or skip just the tests that need it.

    The bundler is an operational driver that deliberately does not ship (see
    test_data_plugins.py, which forbids it inside the benchmark package). Importing it
    at MODULE scope would raise Skipped during collection and take any other test of
    this module down with it — silently dropping coverage on exactly the clean external
    checkout we care about. Binding here keeps that blast radius to one class.
    """
    module = pytest.importorskip(
        'experiments.algonauts2025.submit_codabench',
        reason='submission bundler is a local operational driver, not part of the package')
    globals().update({name: getattr(module, name) for name in _BUNDLER_NAMES})
    return module


@pytest.mark.usefixtures('bundler')
class TestWriteSubmissionZip:
    """Core formatter: in-memory nested dict -> Codabench zip (nested .npy)."""

    def _nested(self, subs, episodes, n_tr=8):
        return {
            f'sub-{s:02d}': {
                epi: np.random.RandomState(s * 10 + i).randn(
                    n_tr + i, SCHAEFER_N_PARCELS).astype('float32')
                for i, epi in enumerate(episodes)}
            for s in subs}

    def test_zip_contains_single_nested_npy(self, tmp_path):
        nested = self._nested([1, 2, 3, 5],
                              ['friends_s07e01a', 'friends_s07e01b'])
        out = tmp_path / 'submission.zip'
        write_submission_zip(nested, out, 'friends_s7')
        assert out.exists()
        with zipfile.ZipFile(out) as zf:
            names = zf.namelist()
            assert names == [SPLIT_NPY_NAME['friends_s7']]  # exactly one .npy
            zf.extractall(tmp_path / 'x')
        loaded = np.load(
            tmp_path / 'x' / SPLIT_NPY_NAME['friends_s7'],
            allow_pickle=True).item()
        # round-trips the nested structure: {sub: {episode: (n_TRs, 1000)}}
        assert set(loaded) == {'sub-01', 'sub-02', 'sub-03', 'sub-05'}
        assert set(loaded['sub-01']) == {'friends_s07e01a', 'friends_s07e01b'}
        arr = loaded['sub-01']['friends_s07e01a']
        assert arr.shape == (8, SCHAEFER_N_PARCELS)
        assert arr.dtype == np.float32

    def test_ood_split_uses_ood_npy_name(self, tmp_path):
        nested = self._nested([1], ['chaplin1', 'mononoke'])
        out = tmp_path / 'ood.zip'
        write_submission_zip(nested, out, 'ood')
        with zipfile.ZipFile(out) as zf:
            assert zf.namelist() == [SPLIT_NPY_NAME['ood']]

    def test_unknown_split_raises(self, tmp_path):
        with pytest.raises(ValueError, match='split must be one of'):
            write_submission_zip(self._nested([1], ['e1']),
                                 tmp_path / 'x.zip', 'friends_s99')

    def test_wrong_parcel_count_raises(self, tmp_path):
        bad = {'sub-01': {'e1': np.zeros((5, 999), dtype='float32')}}
        with pytest.raises(ValueError, match='1000'):
            write_submission_zip(bad, tmp_path / 'x.zip', 'ood')

    def test_empty_episode_dict_raises(self, tmp_path):
        with pytest.raises(ValueError, match='empty'):
            write_submission_zip({'sub-01': {}}, tmp_path / 'x.zip', 'ood')


@pytest.mark.usefixtures('bundler')
class TestBuildSubmission:
    """Assembles per-subject episode-dict .npy files into the nested zip."""

    def _write_subject(self, d, split, sub, episodes, n_tr=8):
        episode_dict = {
            epi: np.random.RandomState(sub * 10 + i).randn(
                n_tr, SCHAEFER_N_PARCELS).astype('float32')
            for i, epi in enumerate(episodes)}
        np.save(d / f'sub-{sub:02d}_{split}.npy', episode_dict,
                allow_pickle=True)

    def test_assembles_subjects_into_nested_zip(self, tmp_path):
        for s in (1, 2):
            self._write_subject(tmp_path, 'friends_s7', s,
                                ['friends_s07e01a', 'friends_s07e02a'])
        out = tmp_path / 'sub.zip'
        nested = build_submission(tmp_path, out, 'friends_s7', subjects=(1, 2))
        assert set(nested) == {'sub-01', 'sub-02'}
        assert set(nested['sub-01']) == {'friends_s07e01a', 'friends_s07e02a'}
        with zipfile.ZipFile(out) as zf:
            assert zf.namelist() == [SPLIT_NPY_NAME['friends_s7']]

    def test_missing_subject_raises(self, tmp_path):
        self._write_subject(tmp_path, 'ood', 1, ['chaplin1'])
        with pytest.raises(FileNotFoundError, match='sub-02'):
            build_submission(tmp_path, tmp_path / 'o.zip', 'ood', subjects=(1, 2))

    def test_wrong_parcel_count_raises(self, tmp_path):
        np.save(tmp_path / 'sub-01_ood.npy',
                {'chaplin1': np.zeros((5, 999), dtype='float32')},
                allow_pickle=True)
        with pytest.raises(ValueError, match='1000'):
            build_submission(tmp_path, tmp_path / 'o.zip', 'ood', subjects=(1,))


def test_a_subject_that_predicts_the_units_of_a_space_is_refused_before_any_prediction(tmp_path):
    """Algonauts 2025 has no direct step: core's check refuses a subject with a ``units:`` trait before any input."""
    from brainscore_core.compatibility import CompatibilityError
    from brainscore_core.contract import Subject
    from brainscore.benchmarks.algonauts2025.benchmark import Algonauts2025
    from brainscore.tools.algonauts2025_predictions import generate_predictions

    class DirectSubject(Subject):
        identifier = 'direct-subject'
        in_channels = frozenset({'vision:image'})
        out_channels = frozenset({'neural:V1', 'neural:V4', 'neural:IT'})
        traits = frozenset({'units:fsaverage5'})

        def participate(self, session):
            pytest.fail('the subject received a session')

    held_out = Algonauts2025(identifier='Algonauts2025-test', split='friends_s7', participant=1, stimulus_window=1,
                             hrf_delay=0, assembly_root=tmp_path)
    with pytest.raises(CompatibilityError, match='has no direct step for fsaverage5'):
        generate_predictions(DirectSubject(), held_out, tmp_path / 'predictions')
    assert not (tmp_path / 'predictions').exists()


@pytest.mark.integration
def test_algonauts_prediction_uses_training_svd(tmp_path, monkeypatch):
    """The held-out reduction is the basis fitted on the training films.

    Training features vary along the first unit only; held-out features vary
    mostly along the second. A basis fitted on held-out rows would keep the
    second unit and lose the signal.
    """
    from brainscore.benchmarks.algonauts2025.benchmark import (
        Algonauts2025,
    )
    from brainscore.benchmarks.algonauts2025 import benchmark as algonauts
    from brainscore.tools.algonauts2025_predictions import generate_predictions
    tables = {}
    # Each benchmark shows its own table: one row per scan, in assembly order.
    monkeypatch.setattr(algonauts, 'per_scan_stimuli',
                        lambda stimulus_set, n_scans, media, split, *args: tables[split])
    monkeypatch.setattr(algonauts, 'load_stimulus_set', lambda *args, **kwargs: None)
    rng = np.random.default_rng(0)
    n_runs, per_run = 8, 4
    signal = rng.choice([-3.0, -2.0, 2.0, 3.0], size=n_runs * per_run).astype(np.float32)
    train_features = np.stack([signal, np.zeros_like(signal)], axis=1)
    test_features = np.array([[1, 10], [-1, 10], [1, -10], [-1, -10]], dtype=np.float32)
    train = Algonauts2025(identifier='Algonauts2025-test', participant=1, stimulus_window=1, hrf_delay=0,
        excluded_samples_start=0, excluded_samples_end=0, assembly_root=tmp_path)
    test = Algonauts2025(identifier='Algonauts2025-test', split='friends_s7', participant=1, stimulus_window=1, hrf_delay=0,
                                  assembly_root=tmp_path)
    for benchmark, features, runs in (
            (train, train_features, [f'run{i // per_run}' for i in range(n_runs * per_run)]),
            (test, test_features, ['clip'] * 4)):
        benchmark.LAYER_DIM_CAP = 1
        benchmark.BANDED_ALPHA_GRID = (1e-2,)
        ids = [f'{benchmark._split}{i}' for i in range(len(features))]
        stimuli = StimulusSet({'stimulus_id': ids, 'frame_id': ids, 'clip_id': runs,
                               't_within_run': list(range(len(runs))),
                               'sentence': ['x'] * len(features)})
        stimuli.identifier = benchmark._split
        tables[benchmark._split] = stimuli
        coords = {'stimulus_id': ('presentation', runs),
                  't_within_run': ('presentation', list(range(len(runs)))),
                  'neuroid_id': ('neuroid', ['target'])}
        if benchmark is train:
            coords['run'] = ('presentation', runs)
        benchmark._assembly = NeuroidAssembly(features[:, :1], dims=['presentation', 'neuroid'],
                                              coords=coords)

    from brainscore_core.contract import Subject
    from brainscore_core.streaming import StreamEvent
    from brainscore_core.streaming_helpers import drain_session_inputs, session_stimuli

    class FixedSubject(Subject):  # the benchmark reads it through participate only
        identifier = 'fixed-subject'
        in_channels = frozenset({'vision:image'})
        out_channels = frozenset({'neural:V1', 'neural:V4', 'neural:IT'})

        def participate(self, session):
            stimuli = session_stimuli(session, drain_session_inputs(session))
            features = train_features if stimuli.identifier == 'friends' else test_features
            for channel in session.outputs:
                session.respond(StreamEvent(channel, NeuroidAssembly(
                    features, dims=['presentation', 'neuroid'], coords={
                        'stimulus_id': ('presentation', list(stimuli['stimulus_id'])),
                        'neuroid_id': ('neuroid', ['u0', 'u1'])}), t_ms=None))

    result = generate_predictions(FixedSubject(), test, tmp_path, train_benchmark=train)
    np.testing.assert_allclose(result['predictions'].ravel(), [1, -1, 1, -1], atol=1e-3)
    np.testing.assert_array_equal(np.load(result['path']), result['predictions'])
    assert result['bands'] == ['IT', 'V1', 'V4']
    assert result['penalties']['tuples'] == [
        {'penalties': {'IT': 1e-2, 'V1': 1e-2, 'V4': 1e-2}, 'n_parcels': 1}]

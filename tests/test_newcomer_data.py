import os
import tempfile

os.environ.setdefault("RESULTCACHING_DISABLE", "1")
os.environ.setdefault("BRAINSCORE_HOME", tempfile.mkdtemp(prefix="newcomer-home-"))

import numpy as np

import brainscore
import brainscore.data.newcomer_exercise  # noqa: F401  registers the plugin


def test_loaders_return_benchmark_usable_data():
    stimuli = brainscore.load_stimulus_set('newcomer-stimuli')
    recording = brainscore.load_dataset('newcomer-recording')
    choices = brainscore.load_dataset('newcomer-choices')
    assert len(stimuli) == 12 and all(os.path.isfile(p) for p in stimuli.stimulus_paths.values())
    assert dict(recording.sizes) == {'presentation': 12, 'neuroid': 6}
    assert list(recording['stimulus_id'].values) == list(stimuli['stimulus_id'])
    assert choices.sizes['presentation'] == 48
    assert len(brainscore.load_stimulus_set('newcomer-fit-stimuli')) == 24


def test_recording_is_linear_in_the_known_feature():
    stimuli = brainscore.load_stimulus_set('newcomer-stimuli')
    recording = brainscore.load_dataset('newcomer-recording')
    r = np.corrcoef(stimuli['level'].values, recording.values[:, 0])[0, 1]
    assert r > 0.95

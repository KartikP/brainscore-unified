"""Tests are the spec. A model should: register + load by model identifier, declare the right
channels, accept a recording target, and actually return an assembly from a session.

That last one matters. Registration and channel checks pass even when the model cannot
run — they never touch the backbone. The session smoke below (the path every benchmark
takes, through participate) is what catches a registration that is wired up wrong.
Keep it as you swap in your own model.
"""
import os

# Set BEFORE anything imports brainscore. Feature extraction otherwise writes to
# ~/.result_caching, and a template smoke test has no business depending on the state
# of the user's home directory — that path can be missing, read-only, or (as on one
# machine here) a symlink to an unmounted drive, and the test then fails with a
# FileNotFoundError that has nothing to do with the model being registered.
os.environ.setdefault('RESULTCACHING_DISABLE', '1')


import numpy as np
import pytest


@pytest.fixture(scope='module')
def tiny_stimuli(tmp_path_factory):
    """Four half-second tones on disk, as a StimulusSet. Replace with your own stimuli."""
    from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet
    from scipy.io import wavfile
    directory, rows = tmp_path_factory.mktemp('your_model_test'), []
    for i in range(4):
        wave = np.sin(2 * np.pi * 220 * (i + 1) * np.arange(8000) / 16000)
        wavfile.write(directory / f'stim{i}.wav', 16000, (wave * 20000).astype(np.int16))
        # The column name 'audio_path' says that this is sound: the model gets the column that names its input.
        rows.append({'stimulus_id': f'stim{i}', 'audio_path': str(directory / f'stim{i}.wav')})
    stimuli = StimulusSet(rows)
    stimuli.stimulus_paths = {row['stimulus_id']: row['audio_path'] for row in rows}
    stimuli.identifier = 'your-model-test-stimuli'
    return stimuli


def test_registered_and_loads():
    import brainscore
    assert 'your-model' in brainscore.model_registry
    model = brainscore.load_model('your-model')
    assert model.identifier == 'your-model'


def test_in_channels():
    import brainscore
    model = brainscore.load_model('your-model')
    # in_channels is derived from the extractor mapping.
    assert 'audio' in model.in_channels   # TODO: match your extractor mapping



def test_session_returns_an_assembly(tiny_stimuli):
    """The one test that proves the registration actually works end to end."""
    import brainscore
    from brainscore_core.streaming_helpers import neural_response
    model = brainscore.load_model('your-model')
    assembly = neural_response(model, tiny_stimuli, ['neural:A1'])   # TODO: your region

    assert 'presentation' in assembly.dims and 'neuroid' in assembly.dims
    assert assembly.sizes['presentation'] == len(tiny_stimuli)
    assert assembly.sizes['neuroid'] > 0, 'recorded zero units — check region_layer_map'
    assert np.isfinite(np.asarray(assembly.values)).all(), 'activations contain NaN/inf'


def test_multi_region_carries_provenance(tiny_stimuli):
    """Several regions recorded in one session each arrive on their own channel.

    Only meaningful once region_layer_map has more than one entry; skipped otherwise.
    """
    import brainscore
    model = brainscore.load_model('your-model')
    regions = list(model.region_layer_map)
    if len(regions) < 2:
        pytest.skip('add a second region to region_layer_map to exercise this')
    from brainscore_core.streaming_helpers import stimulus_session
    session = stimulus_session(tiny_stimuli, [f'neural:{region}' for region in regions[:2]])
    model.participate(session)
    for region in regions[:2]:   # each region arrives on its own channel, with its layer
        assembly = session.collect(f'neural:{region}')
        assert assembly.sizes['neuroid'] > 0
        assert len(set(np.asarray(assembly['layer'].values).astype(str))) >= 1

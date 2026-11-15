import os
import tempfile

os.environ.setdefault("RESULTCACHING_DISABLE", "1")
os.environ.setdefault("BRAINSCORE_HOME", tempfile.mkdtemp(prefix="newcomer-home-"))

import numpy as np

import brainscore
import brainscore.data.newcomer_exercise  # noqa: F401  stimuli for the session
import brainscore.models.newcomer_cnn  # noqa: F401
from brainscore_core.streaming_helpers import neural_response


def test_image_model_registered_and_records_two_regions():
    model = brainscore.load_model('newcomer-cnn')
    assert {'neural:V1', 'neural:IT', 'behavior:choice'} <= set(model.out_channels)
    stimuli = brainscore.load_stimulus_set('newcomer-stimuli')
    for region in ('V1', 'IT'):
        assembly = neural_response(model, stimuli, [f'neural:{region}'])
        assert assembly.sizes['presentation'] == 12 and np.isfinite(assembly.values).all()


def test_two_input_model_takes_text_too():
    import pandas as pd
    from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet
    model = brainscore.load_model('newcomer-cnn-text')
    assert {'vision:image', 'text'} <= set(model.in_channels)
    words = StimulusSet(pd.DataFrame({'stimulus_id': ['a', 'b'], 'sentence': ['a cat', 'the zebra']}))
    words.identifier = 'newcomer-two-sentences'
    assert neural_response(model, words, ['neural:language']).sizes['presentation'] == 2

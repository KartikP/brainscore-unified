"""TRIBE v2 (README.md): ``tribe-v2`` predicts the vertices of fsaverage5 itself (``units:fsaverage5``);
``tribe-v2-fitted`` gives the same prediction as the features of a benchmark's fit. Both take the clip alone. The
network runs in its own environment as a second process (``predict.py``, ``TRIBE_V2_PYTHON``) and is never imported
here.
"""
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from brainscore_core.contract import Subject
from brainscore.model_helpers.direct import responds_in

PROGRAM = Path(__file__).with_name('predict.py')    # runs in the environment of the model
CHECKPOINT = 'facebook/tribev2'
VERTICES = 20484
TIME = ('TRIBE v2 predicts each vertex for each second (1 Hz) of a window of 100 s; its fMRI target was shifted by '
        '5 s in training, so the delay is inside the model. Each clip is shown alone from 0 s, and the value of a clip '
        'is the mean of the predictions of the seconds that hold the clip (the model drops the seconds with no event). '
        'Chosen from the configuration of the release, on no row of a Brain-Score benchmark.')
TRAINING_DATA = ('BOLD Moments (the data of Lahner2024; its test-set videos are in the training runs of TRIBE v2, which '
                 'are split by run), CNeuroMod (Algonauts 2025), Lebel2023 and Wen2017: 25 participants of 4 studies.')
_ENVIRONMENT = {}       # the versions of the last prediction, from predict.py


def _predict(stimuli) -> np.ndarray:
    """``(clips, 20484)``: the prediction of the second process for each clip."""
    python = os.environ.get('TRIBE_V2_PYTHON')
    if not python:
        raise RuntimeError('tribe-v2 runs in its own environment: set TRIBE_V2_PYTHON to the Python of an '
                           'environment with the packages of model_environment.txt (README.md of tribe_v2)')
    with tempfile.TemporaryDirectory(prefix='tribe-v2-') as folder:
        request, output = Path(folder) / 'request.json', Path(folder) / 'prediction.npy'
        request.write_text(json.dumps({
            'clips': [[str(stimulus_id), str(path)] for stimulus_id, path in zip(stimuli['stimulus_id'],
                                                                                  stimuli['vision:video'])],
            'checkpoint': CHECKPOINT,
            'cache': os.environ.get('TRIBE_V2_CACHE', str(Path.home() / '.cache' / 'tribe-v2'))}))
        subprocess.run([python, str(PROGRAM), str(request), str(output)], check=True)
        values = np.load(output)
        _ENVIRONMENT.clear()
        _ENVIRONMENT.update(json.loads(output.with_suffix('.json').read_text()))
    if values.shape != (len(stimuli), VERTICES):
        raise ValueError(f'tribe-v2: the second process gave the shape {values.shape}; expected '
                         f'({len(stimuli)}, {VERTICES})')
    return values


def _environment() -> dict:
    return dict(_ENVIRONMENT)


tribe_v2 = responds_in('fsaverage5', identifier='tribe-v2', regions=('IT',), inputs={'vision:video'}, time=TIME,
                       training_data=TRAINING_DATA, environment=_environment)(_predict)


class TribeV2Fitted(Subject):
    """The prediction as the features of a benchmark's fit."""
    identifier = 'tribe-v2-fitted'
    in_channels = {'vision:video'}
    out_channels = {'neural:IT'}

    def participate(self, session) -> None:
        import pandas as pd
        from brainscore_core.compatibility import ExecutionNotFeasibleError
        from brainscore_core.score_metadata import note_session
        from brainscore_core.streaming import StreamEvent
        from brainscore_core.streaming_helpers import drain_session_inputs
        from brainscore_core.supported_data_standards.brainio.assemblies import NeuroidAssembly
        if set(session.outputs or ()) != {'neural:IT'}:
            raise ExecutionNotFeasibleError(
                f'tribe-v2-fitted answers only neural:IT; got {sorted(session.outputs or ())}.',
                channels=set(session.outputs or ()) - {'neural:IT'})
        clips = {event.meta['stimulus_id']: event.payload for event in drain_session_inputs(session)}
        values = _predict(pd.DataFrame({'stimulus_id': list(clips), 'vision:video': list(clips.values())}))
        note_session(session, provenance={'subject': self.identifier, 'environment': _environment()})
        session.respond(StreamEvent('neural:IT', NeuroidAssembly(values, dims=['presentation', 'neuroid'], coords={
            'stimulus_id': ('presentation', list(clips)), 'stimulus_index': ('presentation', np.arange(len(clips))),
            'neuroid_id': ('neuroid', [f'fsaverage5.{i}' for i in range(VERTICES)]),
            'layer': ('neuroid', ['prediction'] * VERTICES)}), None, {}))


def tribe_v2_fitted():
    return TribeV2Fitted()

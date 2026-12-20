"""A model that predicts brain responses itself, in the units of a brain space (``responds_in``).

The model folder writes one function, ``predict(stimuli) -> array``, and registers the decorated name::

    @responds_in('fsaverage5', identifier='my-model', regions=('IT',), inputs={'vision:video'},
                 time='...', training_data='...')
    def my_model(stimuli):          # stimulus_id and one column for each input taken in
        ...                         # (rows, units of fsaverage5); with participants: {participant: array}

    model_registry['my-model'] = my_model

The subject declares the trait ``units:<space>`` and answers each requested region with one ``NeuroidAssembly``
whose ``neuroid`` axis names ``space``, ``index`` and, for own heads, ``participant``. The rules for the writer:
``docs/guides/whole_brain.md``, "A model that predicts brain units".
"""
from copy import deepcopy
from typing import Callable, Iterable, Optional

import numpy as np

from brainscore_core.contract import Subject
from brainscore_core.compatibility import ExecutionNotFeasibleError
from brainscore_core.streaming import StreamEvent
from brainscore_core.supported_data_standards.brainio.assemblies import NeuroidAssembly
import pandas as pd

__all__ = ['responds_in']

# The spaces of version 1 and their count of units.
_SPACES = {'fsaverage5': 2 * 10242, 'fsaverage6': 2 * 40962, 'fsaverage': 2 * 163842}


def responds_in(space: str, *, identifier: str, regions: Iterable[str], inputs: Iterable[str], time: str,
                training_data: str, participants: Optional[Iterable[str]] = None,
                environment: Optional[Callable] = None) -> Callable:
    """Make ``predict(stimuli)`` the registry factory of a subject that predicts the units of ``space``.

    ``time``: the delay, the reduction to one value for each stimulus, and the rows it was chosen on.
    ``training_data``: the data sets the model was trained on. ``participants``: the names of own heads (``None``:
    a group prediction). ``environment``: a function whose mapping the provenance states after each prediction.
    """
    if space not in _SPACES:
        raise ValueError(f'responds_in knows the spaces {sorted(_SPACES)}; got {space!r}')
    for name, value in (('identifier', identifier), ('time', time), ('training_data', training_data)):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f'responds_in needs {name}, a sentence; got {value!r}')
    if isinstance(regions, str):        # tuple('IT') would be the regions 'I' and 'T'
        raise TypeError(f'responds_in takes the regions as a collection of names, for example '
                        f'regions=({regions!r},); got the string {regions!r}')
    regions, inputs = tuple(regions), frozenset(inputs)
    if not regions or not inputs:
        raise ValueError('responds_in needs the regions the subject answers and the inputs it takes in')
    heads = None if participants is None else tuple(participants)
    facts = {'space': space, 'participants': 'group' if heads is None else list(heads), 'time': time,
             'training_data': training_data}

    def decorate(predict: Callable) -> Callable:
        def build():
            return _Direct(predict, identifier, frozenset(f'neural:{region}' for region in regions), inputs, heads,
                           facts, environment)
        for attribute in ('__module__', '__name__', '__qualname__', '__doc__'):
            setattr(build, attribute, getattr(predict, attribute, None))
        return build
    return decorate


class _Direct(Subject):
    """The subject that ``responds_in`` builds (module docstring)."""

    def __init__(self, predict, identifier, outputs, inputs, heads, facts, environment):
        self._predict, self._identifier, self._outputs, self._inputs = predict, identifier, outputs, inputs
        self._heads, self._facts, self._environment = heads, facts, environment

    @property
    def identifier(self):
        return self._identifier

    @property
    def in_channels(self):
        return set(self._inputs)

    @property
    def out_channels(self):
        return set(self._outputs)

    @property
    def traits(self):
        return {f'units:{self._facts["space"]}'}

    def participate(self, session) -> None:
        from brainscore_core.score_metadata import note_session
        from brainscore_core.streaming_helpers import drain_session_inputs
        outputs = set(session.outputs or ())
        if not outputs or outputs - self._outputs:
            raise ExecutionNotFeasibleError(
                f'{self._identifier} answers {sorted(self._outputs)}; the session asks {sorted(outputs)}.',
                channels=outputs - self._outputs)
        stimuli = _table(drain_session_inputs(session))
        response = self._response(self._predict(stimuli), stimuli)
        entry = {'subject': self._identifier, 'registration': deepcopy(self._facts)}
        if self._environment is not None:
            entry['environment'] = dict(self._environment())
        note_session(session, provenance=entry)
        for channel in sorted(outputs):
            session.respond(StreamEvent(channel, response.copy(), None, {'provenance': deepcopy(self._facts)}))

    def _response(self, predicted, stimuli):
        """One assembly of every head; a wrong form is refused."""
        space, size, rows = self._facts['space'], _SPACES[self._facts['space']], len(stimuli)
        if self._heads is None:
            heads = {None: predicted}
        elif not isinstance(predicted, dict) or set(predicted) != set(self._heads):
            raise ValueError(f'{self._identifier} states the heads {list(self._heads)}; its function gives '
                             f'{sorted(predicted) if isinstance(predicted, dict) else type(predicted).__name__}')
        else:
            heads = {head: predicted[head] for head in self._heads}
        blocks = []
        for head, values in heads.items():
            values = np.asarray(values)
            if values.shape != (rows, size) or values.dtype.kind != 'f':
                raise ValueError(f'{self._identifier}: the prediction{"" if head is None else f" of {head!r}"} '
                                 f'holds floats (rows, units of {space}) = ({rows}, {size}); got the shape '
                                 f'{values.shape} and the dtype {values.dtype}')
            blocks.append(values)
        coords = {'stimulus_id': ('presentation', list(stimuli['stimulus_id'])),
                  'stimulus_index': ('presentation', np.arange(rows)),
                  'neuroid_id': ('neuroid', [f'{space}.{i}' if head is None else f'{head}.{space}.{i}'
                                             for head in heads for i in range(size)]),
                  'space': ('neuroid', np.full(size * len(heads), space)),
                  'index': ('neuroid', np.tile(np.arange(size, dtype=np.int64), len(heads)))}
        if self._heads is not None:
            coords['participant'] = ('neuroid', np.repeat(list(heads), size))
        response = NeuroidAssembly(np.concatenate(blocks, axis=1), dims=['presentation', 'neuroid'], coords=coords)
        response.attrs['provenance'] = deepcopy(self._facts)
        return response


def _table(events):
    """The stimuli of a session: ``stimulus_id`` and one column for each input channel, in session order."""
    rows = {}
    for event in events:
        key = event.meta.get('stimulus_index', event.meta.get('stimulus_id'))
        rows.setdefault(key, {'stimulus_id': event.meta.get('stimulus_id')})[event.channel] = event.payload
    if not rows:
        raise ValueError('the session gave no input: a direct prediction needs at least one stimulus')
    return pd.DataFrame(list(rows.values()))

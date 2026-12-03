"""The one class of a voxel benchmark: a region's fMRI responses to stimuli, predicted by a fit per participant.

A benchmark plugin builds it by a constructor call and gives it its parts, as the general classes of
brainscore_vision (``benchmark_helpers/neural_common.py``). The class does the steps that are the same for
every such benchmark; the parts do the steps that belong to one data set:

1. ``data(participant, stimuli)`` reads one participant, once for the benchmark object, before the first
   run. It returns a mapping with ``facts`` (what the score states for the participant), the rows of its
   target, and what the fit and the value read (for example ``target``, ``test``, ``ceiling``). The rows are
   ``stimulus_id`` (the stimulus of each target row, in row order, from the shared stimuli), or, for a
   participant with its own stimuli (a time series: one row per scan), ``stimuli`` (its table), ``rows`` (the
   target row of each stimulus row) and ``n_rows``; a target row with no stimulus (a scan with nothing shown)
   gets features 0. A participant that does not count returns ``facts`` and ``excluded`` (the reason) instead.
2. The class asks the subject for ``neural:<region>`` on the inputs the plugin states (``inputs``: image,
   video, sound), in one session over the stimuli, or one session per ``rows_per_session`` rows; it averages
   the time bins and puts the rows in table order. ``reduce(values)`` (optional) reduces each layer of each
   session before the next session runs. A response without a ``layer`` coordinate is one layer, named
   ``response``.
3. ``features(values, layers, stimuli)`` (optional) turns the response into the features of the fit, once for
   the shared stimuli and once for each participant's own; without it the features are the response.
4. ``fit(features, layers, part)`` gets the rows of the participant's target and returns
   ``(held-out r per voxel, facts)``. The time steps of a time series (the response delay, the split by runs)
   are the plugin's parts, built from ``brainscore.temporal``.
5. ``value(benchmark, r, part)`` returns ``(value, median r, ceiling, facts)`` of the participant; ``value``
   and ``ceiling`` are ``None`` when the benchmark measures no ceiling.
6. The benchmark value is the mean of the values of the participants that count (the mean of their median r
   with no ceiling); ``raw`` and ``ceiling`` are the means of their median r and ceiling. ``stated(layers,
   fitted)`` gives the attributes the score states beside the common ones; ``fitted`` maps each participant
   that counts to ``(part, r)``.
"""
from typing import Callable, Iterable, Optional

import numpy as np

from brainscore_core.benchmarks import BenchmarkBase
from brainscore_core.execution_plan import ExecutionPlan
from brainscore_core.metrics import Score
from brainscore.benchmarks._score import benchmark_score, not_estimated


class VoxelBenchmark(BenchmarkBase):
    """A region's responses to images, predicted per participant (module docstring).

    Args:
        identifier: the registry key.
        region: the requested region (``neural:<region>``).
        participants: the participants scored.
        stimuli: returns the shared stimulus set (with participants' own stimuli: a table whose first row is
            the probe of the memory check); called at first use, so construction reads no data.
        data, features, fit, value, stated, reduce: the parts (module docstring).
        bibtex: the reference of the data.
        inputs: the input channels the benchmark sends.
        rows_per_session: the rows of one session; ``None``: one session over all rows.
        version, metric: the benchmark version and the name of the score's metric.
    """

    trial_memory = 'none'

    def __init__(self, identifier: str, *, region: str, participants: Iterable[str], stimuli: Callable,
                 data: Callable, fit: Callable, value: Callable, stated: Callable, bibtex: str,
                 features: Optional[Callable] = None, inputs: Iterable[str] = ('vision:image',),
                 rows_per_session: Optional[int] = None, reduce: Optional[Callable] = None, version: int = 1,
                 metric: str = 'median_per_voxel_pearson_r'):
        self._region = region
        self.required_input_channels = frozenset(inputs)
        self.requested_output_channels = frozenset({f'neural:{region}'})
        self._participants = tuple(participants)
        self._stimuli, self._stimulus_set, self._parts = stimuli, None, None
        self._data, self._features, self._fit, self._value, self._stated = data, features, fit, value, stated
        self._rows_per_session, self._reduce, self._metric = rows_per_session, reduce, metric
        super().__init__(identifier=identifier, version=version, parent='neural', ceiling=not_estimated(),
                         bibtex=bibtex)

    @property
    def stimulus_set(self):
        if self._stimulus_set is None:
            self._stimulus_set = self._stimuli()
        return self._stimulus_set

    @property
    def execution_plan(self) -> ExecutionPlan:
        stimuli = self.stimulus_set
        return ExecutionPlan(n_extraction_presentations=self._rows_per_session or len(stimuli), metric_category='ridge',
                             runs_ceiling_metric=False, probe_stimuli=stimuli.iloc[:1])

    def _response(self, subject, stimuli) -> tuple:
        """``(response in the table order of ``stimuli``, layer of each column)``: one session over every row, or
        one per ``rows_per_session`` rows with each layer reduced (``reduce``) before the next session."""
        from brainscore_core.streaming_helpers import neural_response
        step = self._rows_per_session or len(stimuli)
        blocks, layers = [], None
        for start in range(0, len(stimuli), step):
            chunk = stimuli
            if step < len(stimuli):
                chunk = stimuli.iloc[start:start + step]
                chunk.identifier = f'{stimuli.identifier}-{start}'
            response = neural_response(subject, chunk, [f'neural:{self._region}'])
            if 'time_bin' in response.dims:
                response = response.mean('time_bin')
            response = response.transpose('presentation', 'neuroid')
            try:                        # a coordinate, or a level of the neuroid index
                layers = np.asarray(response['layer'].values).astype(str)
            except KeyError:
                layers = np.full(response.sizes['neuroid'], 'response')
            rows = _rows(np.asarray(response['stimulus_id'].values).astype(str), chunk['stimulus_id'],
                         'the response (a response answers every stimulus shown)')
            values = np.asarray(response.values)[rows]
            if self._reduce is not None:
                reduced = {layer: self._reduce(values[:, layers == layer]) for layer in dict.fromkeys(layers)}
                values = np.concatenate(list(reduced.values()), axis=1)
                layers = np.concatenate([np.full(block.shape[1], layer) for layer, block in reduced.items()])
            blocks.append(values)
        return (blocks[0] if len(blocks) == 1 else np.concatenate(blocks)), layers

    def _features_of(self, subject, stimuli) -> tuple:
        features, layers = self._response(subject, stimuli)
        if self._features is not None:
            features = self._features(features, layers, stimuli)
        return features, layers

    def __call__(self, subject) -> Score:
        stimuli = self.stimulus_set
        if self._parts is None:      # read once, before the first run
            self._parts = {participant: self._data(participant, stimuli) for participant in self._participants}
        parts = self._parts
        shared = None
        by_participant, fitted, values, raws, ceilings = {}, {}, [], [], []
        for participant, part in parts.items():
            if 'excluded' in part:
                by_participant[participant] = dict(part['facts'], excluded=part['excluded'])
                continue
            if 'rows' in part:          # the participant's own stimuli, placed on its target rows
                own, layers = self._features_of(subject, part['stimuli'])
                features = np.zeros((part['n_rows'], own.shape[1]), own.dtype)
                features[part['rows']] = own
            else:
                if shared is None:
                    shared = self._features_of(subject, stimuli)
                order = np.asarray(stimuli['stimulus_id']).astype(str)
                features, layers = shared[0][_rows(order, part['stimulus_id'], 'the stimulus set')], shared[1]
            r, fit_facts = self._fit(features, layers, part)
            value, median_r, ceiling, facts = self._value(self, r, part)
            entry = {**part['facts'], **fit_facts}
            if value is not None:
                entry['value'] = value
            entry['median_r'] = median_r
            by_participant[participant] = {**entry, **facts}
            fitted[participant] = (part, r)
            values.append(value)
            raws.append(median_r)
            ceilings.append(ceiling)
        if not fitted:
            raise ValueError(f'no participant counts in {self._region}: nothing to score ({by_participant}).')
        if None in ceilings and any(ceiling is not None for ceiling in ceilings):
            raise ValueError(f'some participants of {self.identifier} have a ceiling and some none: {ceilings}')
        measured = None not in ceilings        # else no ceiling: the raw score, benchmark.ceiling not_estimated()
        return benchmark_score(
            self, value=float(np.mean(values)) if measured else None, raw=float(np.mean(raws)),
            ceiling=Score(float(np.mean(ceilings))) if measured else None, metric=self._metric,
            participants=sorted(fitted),
            per_participant=by_participant, region=self._region,
            **self._stated(list(dict.fromkeys(layers)), fitted))


def _rows(have, wanted, who: str) -> np.ndarray:
    """The row of each wanted stimulus identifier in ``have``."""
    place = {stimulus_id: row for row, stimulus_id in enumerate(have)}
    missing = [stimulus_id for stimulus_id in wanted if stimulus_id not in place]
    if missing:
        raise ValueError(f'{who} has no row for {len(missing)} images (for example {missing[0]}).')
    return np.array([place[stimulus_id] for stimulus_id in wanted])

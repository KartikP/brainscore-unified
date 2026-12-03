"""The one class of a voxel benchmark: a region's fMRI responses to images, predicted by a fit per participant.

A benchmark plugin builds it by a constructor call and gives it its parts, as the general classes of
brainscore_vision (``benchmark_helpers/neural_common.py``). The class does the steps that are the same for
every such benchmark; the parts do the steps that belong to one data set:

1. ``data(participant, stimuli)`` reads one participant before the run. It returns a mapping with
   ``stimulus_id`` (the image of each target row, in row order) and ``facts`` (what the score states for the
   participant), and what the fit and the value read (for example ``target``, ``test``, ``ceiling``). A
   participant that does not count returns ``facts`` and ``excluded`` (the reason) instead.
2. The class asks the subject for ``neural:<region>`` on ``vision:image`` in one session over every image,
   averages the time bins, and puts the rows in stimulus-set order. A response without a ``layer``
   coordinate is one layer, named ``response``.
3. ``features(values, layers, stimuli)`` (optional) turns the response into the features of the fit once for
   all participants; without it the features are the response.
4. ``fit(features, layers, part)`` gets the rows of the participant's images and returns
   ``(held-out r per voxel, facts)``.
5. ``value(benchmark, r, part)`` returns ``(value, median r, ceiling, facts)`` of the participant.
6. The benchmark value is the mean of the values of the participants that count; ``raw`` and ``ceiling`` are
   the means of their median r and ceiling. ``stated(layers, fitted)`` gives the attributes the score states
   beside the common ones; ``fitted`` maps each participant that counts to ``(part, r)``.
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
        stimuli: returns the stimulus set; called at first use, so construction reads no data.
        data, features, fit, value, stated: the parts (module docstring).
        bibtex: the reference of the data.
    """

    trial_memory = 'none'
    required_input_channels = frozenset({'vision:image'})

    def __init__(self, identifier: str, *, region: str, participants: Iterable[str], stimuli: Callable,
                 data: Callable, fit: Callable, value: Callable, stated: Callable, bibtex: str,
                 features: Optional[Callable] = None):
        self._region = region
        self.requested_output_channels = frozenset({f'neural:{region}'})
        self._participants = tuple(participants)
        self._stimuli, self._stimulus_set = stimuli, None
        self._data, self._features, self._fit, self._value, self._stated = data, features, fit, value, stated
        super().__init__(identifier=identifier, version=1, parent='neural', ceiling=not_estimated(), bibtex=bibtex)

    @property
    def stimulus_set(self):
        if self._stimulus_set is None:
            self._stimulus_set = self._stimuli()
        return self._stimulus_set

    @property
    def execution_plan(self) -> ExecutionPlan:
        stimuli = self.stimulus_set
        return ExecutionPlan(n_extraction_presentations=len(stimuli), metric_category='ridge',
                             runs_ceiling_metric=False, probe_stimuli=stimuli.iloc[:1])

    def _response(self, subject) -> tuple:
        """``(response in stimulus-set order, layer of each column)``: one session over every image."""
        from brainscore_core.streaming_helpers import neural_response
        response = neural_response(subject, self.stimulus_set, [f'neural:{self._region}'])
        if 'time_bin' in response.dims:
            response = response.mean('time_bin')
        response = response.transpose('presentation', 'neuroid')
        try:                        # a coordinate, or a level of the neuroid index
            layers = np.asarray(response['layer'].values).astype(str)
        except KeyError:
            layers = np.full(response.sizes['neuroid'], 'response')
        rows = _rows(np.asarray(response['stimulus_id'].values).astype(str), self.stimulus_set['stimulus_id'],
                     'the response (a response answers every image shown)')
        return np.asarray(response.values)[rows], layers

    def __call__(self, subject) -> Score:
        stimuli = self.stimulus_set
        parts = {participant: self._data(participant, stimuli) for participant in self._participants}  # before the run
        features, layers = self._response(subject)
        if self._features is not None:
            features = self._features(features, layers, stimuli)
        order = np.asarray(stimuli['stimulus_id']).astype(str)
        by_participant, fitted, values, raws, ceilings = {}, {}, [], [], []
        for participant, part in parts.items():
            if 'excluded' in part:
                by_participant[participant] = dict(part['facts'], excluded=part['excluded'])
                continue
            r, fit_facts = self._fit(features[_rows(order, part['stimulus_id'], 'the stimulus set')], layers, part)
            value, median_r, ceiling, facts = self._value(self, r, part)
            by_participant[participant] = dict(part['facts'], **fit_facts, value=value, median_r=median_r, **facts)
            fitted[participant] = (part, r)
            values.append(value)
            raws.append(median_r)
            ceilings.append(ceiling)
        if not fitted:
            raise ValueError(f'no participant counts in {self._region}: nothing to score ({by_participant}).')
        return benchmark_score(
            self, value=float(np.mean(values)), raw=float(np.mean(raws)), ceiling=Score(float(np.mean(ceilings))),
            metric='median_per_voxel_pearson_r', participants=sorted(fitted), per_participant=by_participant,
            region=self._region, **self._stated(list(dict.fromkeys(layers)), fitted))


def _rows(have, wanted, who: str) -> np.ndarray:
    """The row of each wanted stimulus identifier in ``have``."""
    place = {stimulus_id: row for row, stimulus_id in enumerate(have)}
    missing = [stimulus_id for stimulus_id in wanted if stimulus_id not in place]
    if missing:
        raise ValueError(f'{who} has no row for {len(missing)} images (for example {missing[0]}).')
    return np.array([place[stimulus_id] for stimulus_id in wanted])

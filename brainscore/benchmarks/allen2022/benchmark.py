"""Natural Scenes Dataset fMRI benchmark on the whole cortex (Allen et al. 2022, Nature Neuroscience 25:116-126).

Eight participants saw natural scene images (COCO), each image up to three times, in 30 to 40 sessions of
7T fMRI; the images spanned 8.4 degrees of visual angle. The data are the single-trial responses on the
fsaverage surface (version 3, betas_fithrf_GLMdenoise_RR), packaged locally with
``package_data('allen2022-nsd')``.

``Allen2022-fMRI-nsd-cortex`` asks ``neural:cortex`` on ``vision:image``. The target is every cortex vertex
of a participant with a reliable response, inside and outside the four regions of the brainscore_vision
Allen2022 benchmarks. The model's ``cortex`` selector names its layers, as many as it wants. The region is
one band (Contract Rule 5.1a): each layer is centred and scaled to the same total variance on the training
images, so a wide layer does not outweigh a narrow one, and one ridge with one penalty for all vertices of a
participant maps the whole response to the vertices. The penalty is chosen on one held-out fold of training
images. No layer is reduced: the fit is done on the image-by-image products of the response, which hold the
same information for a ridge.

The benchmark uses a part of the data set: 515 of the 1,000 shared images, and none of the about 9,000 images
that only one participant saw.

The images, the split, the vertex rule and the steps of the target are those of the brainscore_vision
Allen2022 surface benchmarks. For each participant:

1. Images: the 515 shared images that all 8 participants saw three times; 412 for the fit, 103 for the
   score (the split of the hosted stimulus sets).
2. Target: per image and vertex, the mean of the repetitions that have data; each repetition z-scored per
   vertex within its session; then z-scored per vertex with the mean and standard deviation over the training
   images; a value without data is 0.
3. Vertices: those whose released NSD noise ceiling, for the mean of 3 repetitions, is above 30 percent.
4. Fit: the model's features for ``cortex`` (one ``participate`` session over the 515 images), one fit on the
   training images; Pearson r per vertex on the test images.
5. Ceiling: the internal consistency of the responses to the test images, as the ceiling of the
   brainscore_vision Allen2022 benchmarks computes it: per vertex, each repetition against the mean of the
   other two, Pearson r over the 103 test images, Spearman-Brown corrected for two halves, the mean of the
   three splits; then the median over the vertices. So the ceiling comes from the same images, the same
   vertices, the same correlation and the same median as the model's r.
6. Score: (median over the vertices of r) squared, divided by the ceiling. The internal consistency is a
   reliability, a share of variance, so the squared r is divided by it: the form of brainscore_vision
   (``explained_variance``, brainscore_vision pull request 2169).

The benchmark value is the mean over the participants; each participant's value, raw median r, ceiling and
counts are on the score, and ``per_vertex`` holds the r and the internal consistency of each selected vertex.
"""
import warnings
from functools import partial

import numpy as np

from brainscore_core.benchmarks import BenchmarkBase
from brainscore_core.execution_plan import ExecutionPlan
from brainscore_core.metrics import Score, per_unit_pearson
from brainscore import load_dataset, load_stimulus_set
from brainscore.benchmarks._score import benchmark_score, not_estimated, voxel_score
from brainscore.metrics.encoding import (
    NormalEquations, cross_validated_r, grid_search, group_kfold, ridge)

BIBTEX = """@article{allen_massive_2022,
    title = {A massive 7T fMRI dataset to bridge cognitive neuroscience and artificial intelligence},
    volume = {25},
    doi = {10.1038/s41593-021-00962-x},
    journal = {Nature Neuroscience},
    author = {Allen, Emily J. and St-Yves, Ghislain and Wu, Yihan and Breedlove, Jesse L.
              and Prince, Jacob S. and Dowdle, Logan T. and Nau, Matthias and Caron, Brad
              and Pestilli, Franco and Charest, Ian and Hutchinson, J. Benjamin
              and Naselaris, Thomas and Kay, Kendrick},
    year = {2022},
    pages = {116--126},
}"""

DATA = 'allen2022-nsd'
PARTICIPANTS = tuple(f'subj{number:02d}' for number in range(1, 9))
REPETITIONS = 3
NC_THRESHOLD = 30.0                 # percent, as the brainscore_vision Allen2022 benchmarks
ALPHA_GRID = tuple(float(10.0 ** (e / 2)) for e in range(-8, 9))    # the response has unit mean variance
STATED = {
    'responses': 'NSD single-trial responses on the fsaverage surface, version 3 (betas_fithrf_GLMdenoise_RR), '
                 'z-scored per vertex within each session',
    'target': 'mean of the repetitions of each image that have data, then z-scored per vertex with the mean and '
              'standard deviation over the training images; a value without data is 0',
    'voxel_selection': f'released NSD noise ceiling for the mean of {REPETITIONS} repetitions above '
                       f'{NC_THRESHOLD:g} percent, in the whole cortex',
    'split': 'the 515 shared images that all 8 participants saw three times: 412 for the fit, 103 for the score '
             '(the split of the brainscore_vision Allen2022 benchmarks); penalties on one held-out fold of '
             'training images',
    'ceiling_method': 'internal consistency of the test repetitions: per vertex, each repetition against the mean '
                      'of the other two over the test images, Pearson r, Spearman-Brown corrected, the mean of the '
                      'three splits; the median over the vertices (the internal_consistency ceiling of the '
                      'brainscore_vision Allen2022 benchmarks)',
    'normalization': 'per participant (median over vertices of r) ** 2 / ceiling: the ceiling is a reliability, a '
                     'share of variance (explained_variance of brainscore_vision)',
    'fit': 'one ridge on the whole response for cortex, each layer scaled to the same total variance on the '
           'training images, no reduction; one penalty for all vertices of a participant',
    'subset': 'a part of the data set: 515 of the 1,000 shared images, none of the images of one participant only',
    'visual_degrees': 8.4,
}


class Allen2022Cortex(BenchmarkBase):
    """Predict the responses of the reliable cortex vertices to natural scenes (module docstring).

    Args:
        participants: the participants scored.
        identifier: the registry key.
        root: the packaged folder (default: the place ``package_data`` writes).
    """

    trial_memory = 'none'
    required_input_channels = frozenset({'vision:image'})
    requested_output_channels = frozenset({'neural:cortex'})

    def __init__(self, participants=PARTICIPANTS, *, identifier: str, root=None):
        self._participants = tuple(participants)
        self._root = root
        self._stimulus_set = None
        super().__init__(identifier=identifier, version=1, parent='neural', ceiling=not_estimated(), bibtex=BIBTEX)

    @property
    def stimulus_set(self):
        if self._stimulus_set is None:
            self._stimulus_set = load_stimulus_set(DATA)
        return self._stimulus_set

    @property
    def execution_plan(self) -> ExecutionPlan:
        stimuli = self.stimulus_set
        return ExecutionPlan(n_extraction_presentations=len(stimuli), metric_category='ridge',
                             runs_ceiling_metric=False, probe_stimuli=stimuli.iloc[:1])

    def _target(self, participant: str) -> dict:
        """The target, the test rows and the ceilings of one participant (steps 1-3); rows in stimulus-set order."""
        stimuli = self.stimulus_set
        trials = load_dataset(DATA, participant, NC_THRESHOLD, root=self._root)
        image = trials['stimulus_id'].values.astype(str)
        cube = np.stack([trials.values[trials['repetition'].values == repetition][
            _rows(image[trials['repetition'].values == repetition], stimuli['stimulus_id'], participant)]
            for repetition in range(1, REPETITIONS + 1)], axis=1)                # images x repetitions x vertices
        if np.isnan(cube).all(axis=2).any():
            raise ValueError(f'{participant} lacks a repetition of one of the {len(stimuli)} images: the packaged '
                             'files are not those of the NSD experiment.')
        test = stimuli['split'].values == 'test'
        with np.errstate(invalid='ignore'), warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)     # a vertex without data: its mean is NaN, then 0
            target = np.nanmean(cube, axis=1)
            spread = np.nanstd(target[~test], axis=0)
            target = np.nan_to_num((target - np.nanmean(target[~test], axis=0)) / np.where(spread > 0, spread, 1))
        return {'target': target, 'test': test,
                'ceiling': _internal_consistency(cube[test]),
                'vertex': trials['vertex'].values,
                'facts': {'n_vertices_selected': int(target.shape[1]), 'n_images_fitted': int((~test).sum()),
                          'n_images_scored': int(test.sum()),
                          'n_vertices_without_data_in_a_repetition': int(np.isnan(cube).any(axis=(0, 1)).sum())}}

    def _features(self, subject) -> tuple:
        """``(features in stimulus-set order, layer of each feature)``: the model's response for ``cortex``, one
        session over every image. A response without a ``layer`` coordinate is one layer."""
        from brainscore_core.streaming_helpers import neural_response
        response = neural_response(subject, self.stimulus_set, ['neural:cortex'])
        if 'time_bin' in response.dims:
            response = response.mean('time_bin')
        response = response.transpose('presentation', 'neuroid')
        try:                        # a coordinate, or a level of the neuroid index
            layers = np.asarray(response['layer'].values).astype(str)
        except KeyError:
            layers = np.full(response.sizes['neuroid'], 'response')
        rows = _rows(np.asarray(response['stimulus_id'].values).astype(str), self.stimulus_set['stimulus_id'],
                     'the response')
        return np.asarray(response.values)[rows], layers

    def _fit(self, response, part) -> np.ndarray:
        """Held-out r per vertex: one fit on the training images (step 4)."""
        train, test = ~part['test'], part['test']
        fit = ridge(grid_search([(alpha,) for alpha in ALPHA_GRID], partial(group_kfold, n_splits=5, n_used=1)),
                    NormalEquations())
        r, _ = cross_validated_r(response, part['target'], [(train, test)], fit,
                                 groups=np.arange(len(train)))       # each image is its own group
        return r

    def __call__(self, subject) -> Score:
        parts = {participant: self._target(participant) for participant in self._participants}  # data before the run
        features, layers = self._features(subject)
        response = _one_band(features, layers, ~next(iter(parts.values()))['test'])
        values, by_participant, per_vertex = {}, {}, {}
        for participant, part in parts.items():
            score = voxel_score(self, self._fit(response, part))           # the median r and the counts
            median_r, ceiling = float(score.attrs['raw']), float(np.nanmedian(part['ceiling']))
            values[participant] = median_r ** 2 / ceiling
            per_vertex[participant] = {'vertex': part['vertex'], 'r': score.attrs['per_voxel_r'],
                                       'ceiling': part['ceiling']}
            by_participant[participant] = dict(
                part['facts'], value=values[participant], median_r=median_r, ceiling=ceiling,
                n_vertices_scored=score.attrs['n_voxels_scored'])
        return benchmark_score(
            self, value=float(np.mean(list(values.values()))),
            raw=float(np.mean([facts['median_r'] for facts in by_participant.values()])),
            ceiling=Score(float(np.mean([facts['ceiling'] for facts in by_participant.values()]))),
            metric='median_per_voxel_pearson_r', ceiling_aggregation='median_over_vertices',
            participants=sorted(values), per_participant=by_participant, per_vertex=per_vertex, region='cortex',
            layers=list(dict.fromkeys(layers)), **STATED)


def _rows(have, wanted, who: str) -> np.ndarray:
    """The row of each wanted stimulus identifier in ``have``."""
    place = {stimulus_id: row for row, stimulus_id in enumerate(have)}
    missing = [stimulus_id for stimulus_id in wanted if stimulus_id not in place]
    if missing:
        raise ValueError(f'{who} has no row for {len(missing)} images (for example {missing[0]}).')
    return np.array([place[stimulus_id] for stimulus_id in wanted])


def _one_band(features: np.ndarray, layers: np.ndarray, train: np.ndarray) -> np.ndarray:
    """The response as one band of at most as many columns as images, equal for a ridge to the layers side by
    side, each centred and scaled to unit mean variance on the training rows.

    A ridge reads its features only through the products of rows. The products of each layer are summed, and
    the columns returned have those same products. So no layer is cut, and the fit does not grow with the
    count of layers or units.
    """
    products = np.zeros((len(features), len(features)))
    names = list(dict.fromkeys(layers))
    for name in names:
        layer = np.asarray(features[:, layers == name], dtype=np.float64)
        layer -= layer[train].mean(axis=0)
        of_layer = layer @ layer.T
        spread = np.trace(of_layer[np.ix_(train, train)]) / train.sum()
        if spread > 0:                                  # a layer that is constant over the images adds nothing
            products += of_layer / spread
    values, vectors = np.linalg.eigh(products / len(names))
    keep = values > values.max() * 1e-12
    return vectors[:, keep] * np.sqrt(values[keep])


def _internal_consistency(by_repetition: np.ndarray) -> np.ndarray:
    """Per vertex, how well one repetition predicts the mean of the others over the images (images x
    repetitions x vertices): Pearson r, Spearman-Brown corrected for two halves, the mean over the splits
    (one per repetition). A vertex without data in a repetition of some images uses its other images."""
    corrected = []
    for alone in range(by_repetition.shape[1]):
        one = by_repetition[:, alone]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)         # a vertex with no data in the other repetitions
            rest = np.nanmean(np.delete(by_repetition, alone, axis=1), axis=1)
        r = per_unit_pearson(one, rest)
        for vertex in np.flatnonzero(np.isnan(one).any(axis=0) | np.isnan(rest).any(axis=0)):
            rows = np.isfinite(one[:, vertex]) & np.isfinite(rest[:, vertex])
            r[vertex] = (per_unit_pearson(one[rows, vertex:vertex + 1], rest[rows, vertex:vertex + 1])[0]
                         if rows.sum() > 2 else np.nan)
        corrected.append(2 * r / (1 + r))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmean(corrected, axis=0)

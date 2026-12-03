"""Natural Scenes Dataset fMRI benchmark on the whole cortex (Allen et al. 2022, Nature Neuroscience 25:116-126).

Eight participants saw natural scene images (COCO), each image up to three times, in 30 to 40 sessions of
7T fMRI; the images spanned 8.4 degrees of visual angle. The data are the single-trial responses on the
fsaverage surface (version 3, betas_fithrf_GLMdenoise_RR), packaged locally with
``package_data('allen2022-nsd')``.

``Allen2022-fMRI-nsd-cortex-shared515`` asks ``neural:cortex`` on ``vision:image``. The target is every cortex vertex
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
   images. A training image without data counts as 0, the mean; a test image without data is left out of the
   r of that vertex.
3. Vertices: those whose released NSD noise ceiling, for the mean of 3 repetitions, is above 30 percent.
4. Fit: the model's features for ``cortex`` (one ``participate`` session over the 515 images), one fit on
   the training images; Pearson r per vertex on the test images. Each layer is reduced to its image-by-image
   products and then dropped. ``Allen2022Cortex(..., layers_per_pass=1)`` asks the response one layer at a
   time, so the run holds one layer, not the whole response, with the same values (a subject that answers
   in one event, as a legacy model, gives the same values too). The registered benchmarks ask the whole
   response (the default, ``None``) until the parts are proven on real models.
5. Ceiling: the internal consistency of the responses to the test images, the idea of the ceiling of the
   brainscore_vision Allen2022 benchmarks, computed for the mean of three repetitions: per vertex, the mean
   of the Pearson r between each pair of repetitions over the 103 test images, then the Spearman-Brown step
   for three repetitions; then the median over the vertices. So the ceiling comes from the same images, the
   same vertices, the same correlation and the same median as the model's r.
6. Score: (median over the vertices of r) squared, with the sign of the median, divided by the ceiling. The
   internal consistency is a reliability, a share of variance, so the squared r is divided by it: the form
   of brainscore_vision (``explained_variance``, brainscore_vision pull request 2169).

Three points differ from brainscore_vision on purpose (owner, 2026-12-03), because each is more exact:
brainscore_vision applies the Spearman-Brown step for two equal halves to one repetition against the mean of
two, which gives a ceiling 2 to 5 percent below the reliability of the mean of three; it squares a negative
median r into a positive score; and it scores a missing response as the value 0.

The benchmark value is the mean over the participants; each participant's value, raw median r, ceiling and
counts are on the score. ``per_vertex`` holds, for each participant, the r and the internal consistency of each
selected vertex with its hemisphere and its vertex number on the fsaverage surface (for a brain map), and for
the test images the model's prediction and the measured response of each vertex
(test images x vertices), so that a score of any set of vertices can be computed later with no model run.

``Allen2022-fMRI-nsd-cortex-shared1000`` (``n_images=1000``) has the same steps on more images and fewer
participants: the 1,000 shared images (800 for the fit, 200 for the score, the split of the hosted sets of the
brainscore_vision benchmarks on these images) of participants 1, 2, 5 and 7, who saw each of them three times.

``Allen2022Cortex(..., all_vertices=True)`` is the same benchmark with a map of the whole surface: the fit, the
penalty and the score are those of the reliable vertices (step 3), equal to the benchmark without the option;
the other vertices are then predicted with the penalty chosen there, and ``per_vertex`` holds every vertex, with
``selected`` true for the reliable ones. A vertex below the limit has a ceiling near 0: read its r, not a
normalized value.

The full form (``Allen2022CortexOwnImages``, ``Allen2022-fMRI-nsd-cortex-full``; reserved by the owner for gated
scoring, which the code does not mark yet: no gate is built): participants 1, 2, 5 and 7 saw each of their 10,000
images three times, the 1,000 shared and about 9,000 that no other participant saw. The fit is on a participant's
own images, the score on the 1,000 shared images; the target, the vertex rule, the ceiling (the internal
consistency of the shared images' repetitions) and the value are those of steps 2 to 6. The images come from the
NSD image file (``package_data('allen2022-nsd-images')``), the responses of the own images from
``allen2022-nsd-means``. With about 10,000 images, the response of the cortex selector of a large model does not
fit in memory, so this form asks it in parts (``layers_per_pass='memory'``: as many layers per pass as the host
memory holds) and multiplies each layer in blocks of ``COLUMN_BLOCK`` units; the sums of the band then run in
another order than in the other forms, which agree with it to rounding. The score states what differs
(``differs_from_the_shared_forms``) and holds the per-vertex values in ``per_participant``.
"""
import functools
import warnings
from typing import Optional
from functools import partial

import numpy as np

from brainscore_core.metrics import per_unit_pearson
from brainscore import load_dataset, load_stimulus_set
from brainscore.benchmarks import VoxelBenchmark, voxel_score
from brainscore.benchmarks._voxel_benchmark import _rows
from brainscore.metrics.encoding import (
    NormalEquations, grid_search, group_kfold, ridge)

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
# The participants who saw each image of a form three times.
WITH_EVERY_IMAGE = {515: PARTICIPANTS, 1000: ('subj01', 'subj02', 'subj05', 'subj07')}
NC_THRESHOLD = 30.0                 # percent, as the brainscore_vision Allen2022 benchmarks
MAP_BLOCK = 50_000                  # vertices of one solve outside the selected ones (all_vertices)
COLUMN_BLOCK = 16_384               # units of one product in the form with own images (10,000 x 16,384 x 8 B = 1.3 GB)
OWN_IMAGES_PARTICIPANTS = ('subj01', 'subj02', 'subj05', 'subj07')     # each saw its 10,000 images three times
OWN_IMAGES = 10_000
SHARED_IMAGES = 1_000               # the shared images of the packaged repetitions (shared_per_rep.npy)
ALPHA_GRID = tuple(float(10.0 ** (e / 2)) for e in range(-8, 9))    # the response has unit mean variance
STATED = {
    'responses': 'NSD single-trial responses on the fsaverage surface, version 3 (betas_fithrf_GLMdenoise_RR), '
                 'z-scored per vertex within each session',
    'target': 'mean of the repetitions of each image that have data, then z-scored per vertex with the mean and '
              'standard deviation over the training images; a training image without data is 0, a test image '
              'without data is left out of the r of that vertex',
    'voxel_selection': f'released NSD noise ceiling for the mean of {REPETITIONS} repetitions above '
                       f'{NC_THRESHOLD:g} percent, in the whole cortex',
    'split': 'the 515 shared images that all 8 participants saw three times: 412 for the fit, 103 for the score '
             '(the split of the brainscore_vision Allen2022 benchmarks); penalties on one held-out fold of '
             'training images',
    'ceiling_method': 'internal consistency of the test repetitions for the mean of three: per vertex, the mean '
                      'of the Pearson r between each pair of repetitions over the test images, Spearman-Brown for '
                      'three repetitions; the median over the vertices',
    'normalization': 'per participant sign(m) * m ** 2 / ceiling, m the median over vertices of r: the ceiling is '
                     'a reliability, a share of variance (explained_variance of brainscore_vision, with the sign kept)',
    'median_of_vertex_values': 'per participant, beside the value: the median over the selected vertices of sign(r) * r ** 2 / '
                               'the internal consistency of that vertex (vertices with one above 0)',
    'differs_from_brainscore_vision': 'the Spearman-Brown step is for three repetitions (there: for two halves, on '
                                      'one repetition against two); the sign of a negative median r is kept; a '
                                      'test image without data is left out, not scored as 0',
    'fit': 'one ridge on the whole response for cortex, each layer scaled to the same total variance on the '
           'training images, no reduction; one penalty for all vertices of a participant',
    'subset': 'a part of the data set: 515 of the 1,000 shared images, none of the images of one participant only',
    'visual_degrees': 8.4,
    'space': 'fsaverage surface, 163,842 vertices per hemisphere; `vertex` counts the left hemisphere, then the '
             'right; the atlas labels of each vertex are in `vertices.npz` of the packaged data',
}


def Allen2022Cortex(participants=None, *, identifier: str, root=None,
                    all_vertices: bool = False, n_images: int = 515,
                    layers_per_pass: Optional[int] = None) -> VoxelBenchmark:
    """Predict the responses of the reliable cortex vertices to natural scenes (module docstring).

    Args:
        participants: the participants scored (default: all 8 for 515 images, the 4 with every shared image
            for 1000).
        identifier: the registry key.
        root: the packaged folder (default: the place ``package_data`` writes).
        all_vertices: also predict the vertices below the noise ceiling limit, for a map of the whole
            surface. The score does not change (module docstring).
        layers_per_pass: ask the response in parts of this many layers (step 4); None: the whole response.
        n_images: 515 (the shared images that all 8 participants saw three times) or 1000 (every shared image;
            for participants 1, 2, 5 and 7).
    """
    if n_images not in WITH_EVERY_IMAGE:
        raise ValueError(f'n_images is {n_images!r}; the forms are {sorted(WITH_EVERY_IMAGE)}.')
    participants = WITH_EVERY_IMAGE[n_images] if participants is None else participants
    return VoxelBenchmark(identifier, region='cortex', participants=participants, bibtex=BIBTEX,
                          stimuli=partial(load_stimulus_set, DATA, n_images),
                          data=partial(_data, root=root, all_vertices=all_vertices),
                          consume=_one_band, layers_per_pass=layers_per_pass,
                          # The fit sees at most one column per image; the band makes a float64 copy of one layer
                          # (or one part) at a time (part_copy_bytes); the plan states the participants' data.
                          execution_plan={'metric_feature_width': n_images, 'part_copy_bytes': 8,
                                          **_data_plan(participants, root, all_vertices, n_images)},
                          n_targets=partial(_n_targets, participants, root, all_vertices),
                          fit=_fit, value=_signed_r_squared_over_ceiling,
                          stated=partial(_stated, n_images=n_images, all_vertices=all_vertices))


def Allen2022CortexOwnImages(participants=OWN_IMAGES_PARTICIPANTS, *, identifier: str, root=None, images_root=None,
                             all_vertices: bool = False, layers_per_pass='memory') -> VoxelBenchmark:
    """The full form (``Allen2022-fMRI-nsd-cortex-full``): fit on the about 9,000 images that only that
    participant saw, score on the 1,000 shared images (module docstring, "The full form"). Reserved by the owner
    for gated scoring; the code has no mark for it yet.

    Args:
        participants: participants 1, 2, 5 and 7, who saw each of their 10,000 images three times.
        identifier: the registry key.
        root: the packaged responses (``package_data('allen2022-nsd')``).
        images_root: the packaged images (``package_data('allen2022-nsd-images')``).
        all_vertices: as ``Allen2022Cortex``.
        layers_per_pass: ``'memory'`` (the default): as many layers per pass as the host memory holds, from a
            probe of the widest layer on one image; or a number; or None (the whole response).
    """
    return VoxelBenchmark(identifier, region='cortex', participants=participants, bibtex=BIBTEX,
                          participant_stimuli=partial(load_stimulus_set, f'{DATA}-images', root=images_root),
                          data=partial(_data, root=root, all_vertices=all_vertices, own=True),
                          consume=_one_band_in_blocks, layers_per_pass=layers_per_pass,
                          # The fit sees at most one column per image; the run holds one part in float32 (the
                          # float64 copy is one block of COLUMN_BLOCK units).
                          execution_plan={'metric_feature_width': OWN_IMAGES,
                                          **_data_plan(participants, root, all_vertices, OWN_IMAGES, own=True)},
                          n_targets=partial(_n_targets, participants, root, all_vertices),
                          fit=_fit, value=_value_with_vertices,
                          stated=partial(_stated_own_images, all_vertices=all_vertices))


def _with_own_images(shared, participant, stimuli, test, root, all_vertices: bool) -> np.ndarray:
    """The target before its z-score, in stimulus-set order: the shared (test) images from their repetitions
    (``shared``), each own image its mean over its repetitions."""
    own = np.asarray(stimuli['stimulus_id'][~test]).astype(str)
    if set(own) & set(np.asarray(stimuli['stimulus_id'][test]).astype(str)):
        raise ValueError(f'{participant}: an image is both an own (fit) and a shared (score) image.')
    means = load_dataset(f'{DATA}-means', participant, -1.0 if all_vertices else NC_THRESHOLD, root=root)
    rows = _rows(means['stimulus_id'].values.astype(str), own, participant)
    # As every shared image (each of its repetitions has data): each own image seen three times and with a response.
    lacking = (means['n_repetitions'].values[rows] < REPETITIONS) | np.isnan(means.values[rows]).all(axis=1)
    if lacking.any():
        raise ValueError(f'{participant} did not see {int(lacking.sum())} of its {len(own)} own images three times '
                         f'with a response (for example {own[np.flatnonzero(lacking)[0]]}): the own images are for '
                         'participants 1, 2, 5 and 7, or the packaged files are not those of the NSD experiment.')
    target = np.empty((len(stimuli), shared.shape[1]), dtype=shared.dtype)
    target[test] = shared
    target[~test] = means.values[rows]
    return target


def _value_with_vertices(benchmark, r, part) -> tuple:
    """``_signed_r_squared_over_ceiling``, and the per-vertex values among the facts of the participant: with
    each participant's own images the part is freed after its value, so ``stated`` does not see it."""
    value, median_r, ceiling, facts = _signed_r_squared_over_ceiling(benchmark, r, part)
    return value, median_r, ceiling, {**facts, 'per_vertex': _per_vertex(part, r)}


def _stated_own_images(layers, fitted, *, all_vertices: bool = False) -> dict:
    stated = _stated(layers, {}, all_vertices=all_vertices)
    del stated['per_vertex']                      # per participant: per_participant[<participant>]['per_vertex']
    if 'surface_map' in stated:
        stated['surface_map'] = stated['surface_map'].replace(
            'per_vertex holds', "per_participant[<participant>]['per_vertex'] holds")
    stated.update(
        split='each participant\'s own images (about 9,000, seen by that participant only) for the fit, the 1,000 '
              'shared images for the score; penalties on one held-out fold of training images',
        subset=f'{len(fitted)} of the 8 participants (those who saw each of their 10,000 images three times); every '
               'image of each',
        target=STATED['target'] + '; the mean and standard deviation are over the participant\'s own images',
        differs_from_the_shared_forms='the images of the fit are those of one participant, not shared images; the '
                                      'fit images and the score images differ in kind (own and shared); each layer '
                                      'is centred and multiplied in blocks of units, so the sums of the band run in '
                                      'another order (values agree to rounding); the per-vertex values are in '
                                      'per_participant')
    return stated


def _data_plan(participants, root, all_vertices: bool, n_images: int, own: bool = False) -> dict:
    """The benchmark's own arrays for the memory check (``ExecutionPlan`` ``data_bytes`` and ``data_peak_bytes``),
    as functions read with the plan; ``T`` is the most vertices of one participant (``_n_targets``), 4 bytes each.

    Shared images: the target of every participant is kept (P x images x T); the reading of the last one adds
    the repetitions of the 1,000 shared images (3,000 x T) and its cube (images x 3 x T). Own images: one
    participant at a time: its target (images x T) and the float64 block of the band (images x COLUMN_BLOCK);
    the reading adds the means of all its images, the repetitions and the cube of the shared images.
    The float64 copy of one layer in the band of the shared forms is ``part_copy_bytes`` (8)."""
    vertices = functools.lru_cache(maxsize=1)(partial(_n_targets, participants, root, all_vertices))   # ncsnr read once
    shared_reads = lambda: (3 * SHARED_IMAGES + 3 * SHARED_IMAGES) * vertices() * 4
    if own:
        return {'data_bytes': lambda: n_images * (vertices() * 4 + COLUMN_BLOCK * 8),
                'data_peak_bytes': lambda: 2 * n_images * vertices() * 4 + shared_reads()}
    kept = lambda: len(participants) * n_images * vertices() * 4
    return {'data_bytes': kept,
            'data_peak_bytes': lambda: kept() + 3 * SHARED_IMAGES * vertices() * 4 + 3 * n_images * vertices() * 4}


def _n_targets(participants, root, all_vertices: bool) -> int:
    """The most vertices one participant has in the fit, from the noise ceiling files alone (the memory check)."""
    return max(int(ceiling.size if all_vertices else (ceiling > NC_THRESHOLD).sum())
               for ceiling in (load_dataset(f'{DATA}-noise-ceiling', participant, root=root)
                               for participant in participants))


def _data(participant: str, stimuli, *, root, all_vertices: bool = False, own: bool = False) -> dict:
    """The target, the test rows and the ceilings of one participant (steps 1-3); rows in stimulus-set order.
    ``own``: the stimuli are the participant's own images (``train``) and the shared ones (``test``); the
    repetitions are those of the shared images, and the target of an own image is its mean over its repetitions
    (``allen2022-nsd-means``), as the target of a shared image is."""
    trials = load_dataset(DATA, participant, -1.0 if all_vertices else NC_THRESHOLD, root=root)
    test = stimuli['split'].values == 'test'
    shown = stimuli[test] if own else stimuli           # the images whose repetitions are read
    selected = trials['noise_ceiling'].values > NC_THRESHOLD        # the vertices of the fit's penalty and the score
    if not selected.any():
        raise ValueError(f'{participant} has no vertex with a noise ceiling above {NC_THRESHOLD:g} percent: '
                         'nothing to score.')
    image = trials['stimulus_id'].values.astype(str)
    cube = np.stack([trials.values[trials['repetition'].values == repetition][
        _rows(image[trials['repetition'].values == repetition], shown['stimulus_id'], participant)]
        for repetition in range(1, REPETITIONS + 1)], axis=1)                # images x repetitions x vertices
    place = {key: trials[key].values for key in ('hemisphere', 'vertex_index', 'vertex')}
    del trials                                                  # every shared image by repetition: not needed again
    of_selected = cube if selected.all() else cube[:, :, selected]
    if np.isnan(of_selected).all(axis=2).any():
        reason = ('the participant did not see each of them three times (the 1,000 images are for participants 1, 2, '
                  '5 and 7), or ' if len(shown) == 1000 and not own else '')
        raise ValueError(f'{participant} lacks a repetition of one of the {len(shown)} images: {reason}the packaged '
                         'files are not those of the NSD experiment.')
    with np.errstate(invalid='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)     # a vertex without data: its mean is NaN
        target = np.nanmean(cube, axis=1)
        if own:
            target = _with_own_images(target, participant, stimuli, test, root, all_vertices)
        spread = np.nanstd(target[~test], axis=0)
        target = (target - np.nanmean(target[~test], axis=0)) / np.where(spread > 0, spread, 1)
    with_data = np.isfinite(target[~test]).any(axis=0)      # false: a vertex with no response (the medial wall)
    # A training image without data counts as the mean response (0) in the fit. A test image without data
    # stays missing: it is left out of the r of that vertex, so no made-up value is scored.
    target[~test] = np.nan_to_num(target[~test])
    return {'stimulus_id': stimuli['stimulus_id'], 'target': target, 'test': test,
            'ceiling': _internal_consistency(cube if own else cube[test]),          # per vertex
            **place, 'selected': selected, 'with_data': with_data,
            'facts': {'n_vertices_selected': int(selected.sum()), 'n_images_fitted': int((~test).sum()),
                      'n_images_scored': int(test.sum()),
                      'n_vertices_without_data_in_a_repetition': int(np.isnan(of_selected).any(axis=(0, 1)).sum())}}


def _fit(response, layers, part) -> tuple:
    """Held-out r per vertex: one fit on the training images (step 4). The predictions of the test images
    are kept on ``part`` for ``per_vertex``."""
    train, test = ~part['test'], part['test']
    fit = ridge(grid_search([(alpha,) for alpha in ALPHA_GRID], partial(group_kfold, n_splits=5, n_used=1)),
                NormalEquations())
    selected, groups = part['selected'], np.arange(len(train))[train]      # each image is its own group
    held = np.full((int(test.sum()), part['target'].shape[1]), np.nan, dtype=part['target'].dtype)
    fitted = selected
    if selected.all():
        held[:], _ = fit([response[train]], part['target'][train], [response[test]], groups)
    else:       # a map of the whole surface: the other vertices take the penalty chosen on the selected ones
        target = part['target'][train]          # a selection of columns is copied in row order, as the fit above reads it
        held[:, selected], chosen = fit(
            [response[train]], np.ascontiguousarray(target[:, selected]), [response[test]], groups)
        # A vertex with no response is not fitted: its prediction stays missing. In blocks, to bound the memory.
        other = np.flatnonzero(~selected & part['with_data'])
        with_chosen = ridge(float(chosen.shared[0]), NormalEquations())
        for first in range(0, len(other), MAP_BLOCK):
            block = other[first:first + MAP_BLOCK]
            held[:, block], _ = with_chosen(
                [response[train]], np.ascontiguousarray(target[:, block]), [response[test]], groups)
        fitted = selected | part['with_data']
    if not np.isfinite(held[:, fitted]).all():      # a prediction without a value is a fault of the run, not data
        raise ValueError('the fit gave a prediction that is not a number: the response of the subject or the fit '
                         'is not usable.')
    part['prediction'] = held.astype(np.float32)
    r = _pearson_over_rows_with_data(part['target'][test], held)
    part['target'] = part['target'][test].astype(np.float32)        # the training rows are not needed again
    return r, {}


def _signed_r_squared_over_ceiling(benchmark, r, part) -> tuple:
    """(median over the vertices of r) squared, with its sign, over the ceiling (steps 5 and 6). The two
    medians are over the same vertices: those with an r and an internal consistency."""
    kept = np.isfinite(r) & np.isfinite(part['ceiling']) & part['selected']
    if not kept.any():
        raise ValueError('no vertex has both an r and an internal consistency: nothing to score.')
    score = voxel_score(benchmark, np.where(kept, r, np.nan))           # the median r and the counts
    median_r, ceiling = float(score.attrs['raw']), float(np.median(part['ceiling'][kept]))
    if not ceiling > 0:
        raise ValueError(f'the internal consistency of the test repetitions is {ceiling}: no ceiling to divide by.')
    # The other order, stated beside the value: each vertex normalized by its own internal consistency, then
    # the median. The ceiling of one vertex comes from the test images only and has more noise than the median
    # ceiling; a vertex with an internal consistency of 0 has no such value, which takes the least reliable
    # vertices out of the median; and a median of ratios is not the ratio of the medians, with or without noise.
    own = kept & (part['ceiling'] > 0)
    with np.errstate(invalid='ignore', divide='ignore'):
        of_vertex = np.sign(r[own]) * r[own] ** 2 / part['ceiling'][own]
    return float(np.sign(median_r)) * median_r ** 2 / ceiling, median_r, ceiling, {
        'ceiling': ceiling, 'n_vertices_scored': score.attrs['n_voxels_scored'],
        'median_of_vertex_values': float(np.median(of_vertex)) if own.any() else float('nan'),
        'n_vertices_with_own_ceiling': int(own.sum())}


def _per_vertex(part, r) -> dict:
    return {'vertex': part['vertex'], 'hemisphere': part['hemisphere'],
            'vertex_index': part['vertex_index'],      # the vertex of its fsaverage hemisphere
            'r': r, 'ceiling': part['ceiling'], 'selected': part['selected'],
            'stimulus_id': np.asarray(part['stimulus_id']).astype(str)[part['test']],   # rows of the next two
            'prediction': part['prediction'],                  # test images x vertices
            'target': part['target']}


def _stated(layers, fitted, *, n_images: int = 515, all_vertices: bool = False) -> dict:
    per_vertex = {participant: _per_vertex(part, r) for participant, (part, r) in fitted.items()}
    stated = dict(STATED)
    if n_images == 1000:
        stated.update(
            split='the 1,000 shared images, for the participants who saw each of them three times: 800 for the fit, '
                  '200 for the score (the split of the brainscore_vision Allen2022 benchmarks on these images); '
                  'penalties on '
                  'one held-out fold of training images',
            subset='a part of the data set: the 1,000 shared images, none of the images of one participant only; '
                   f'{len(fitted)} of the 8 participants')
    if all_vertices:
        stated['surface_map'] = (
            'per_vertex holds every surface vertex; `selected` marks the vertices of the score (voxel_selection). A '
            'vertex that is not selected was fitted with the penalty chosen on the selected ones, which is too '
            'small for a vertex with little signal and can lower its r, by an amount that differs between models; '
            'read its r, not r squared over its ceiling; a vertex with no response (the medial wall) has no '
            'prediction, r or ceiling. The value, raw and ceiling are of the selected vertices only.')
    return dict(ceiling_aggregation='median_over_vertices', per_vertex=per_vertex, layers=layers, **stated)


def _one_band(stimuli) -> tuple:
    """``(add, finish)`` (the benchmark's ``consume``): the response as one band of at most as many columns as
    images, equal for a ridge to the layers side by side, each centred and scaled to unit mean variance on the
    training rows.

    A ridge reads its features only through the products of rows. ``add`` takes the response of every image,
    one or more layers at a time, and adds the products of each layer; the layer is then dropped. ``finish``
    returns columns that have the summed products, and the layer names. So no layer is cut, and neither the
    fit nor the memory grows with the count of layers.
    """
    return _band(stimuli['split'].values != 'test')


def _one_band_in_blocks(part) -> tuple:
    """``_one_band`` for each participant's own images (``consume(part)``), with each layer centred and multiplied
    in blocks of ``COLUMN_BLOCK`` units: the run holds one layer in float32 and one block in float64, not the layer
    in float64. The sums of a product run in another order than in ``_one_band``: the values agree to rounding."""
    return _band(~part['test'], COLUMN_BLOCK)


def _band(train, block=None) -> tuple:
    """``(add, finish)`` of ``_one_band`` for the training rows ``train``; ``block``: the units of one product."""
    rows = len(train)
    products = np.zeros((rows, rows))
    names = []

    def add(features, layers, positions):
        if len(positions) != rows:
            raise ValueError(f'the products of rows need the response of all {rows} images at once; '
                             f'got {len(positions)}.')
        for name in dict.fromkeys(layers):
            if name in names:
                raise ValueError(f'the response gave layer {name!r} twice.')
            names.append(name)
            if block is None:
                layer = np.asarray(features[:, layers == name], dtype=np.float64)
                layer -= layer[train].mean(axis=0)
                of_layer = layer @ layer.T
            else:
                columns, of_layer = np.flatnonzero(layers == name), np.zeros((rows, rows))
                for first in range(0, len(columns), block):
                    layer = np.asarray(features[:, columns[first:first + block]], dtype=np.float64)
                    layer -= layer[train].mean(axis=0)
                    of_layer += layer @ layer.T
            spread = of_layer.diagonal()[train].sum() / train.sum()    # the trace of the training block, no copy
            if spread > 0:                                  # a layer that is constant over the images adds nothing
                products[...] += of_layer / spread
            del layer, of_layer

    def finish():
        values, vectors = np.linalg.eigh(products / len(names))
        if not values.max() > 0:
            raise ValueError('every layer of the response is constant over the images: nothing to fit.')
        # The columns keep each direction above a rounding cut. The cut reads all rows; it only drops directions
        # that are zero to 12 digits, so it gives the fit no information about the test images.
        keep = values > values.max() * 1e-12
        return vectors[:, keep] * np.sqrt(values[keep]), np.array(names)
    return add, finish


def _internal_consistency(by_repetition: np.ndarray) -> np.ndarray:
    """Per vertex, the reliability of the mean of the repetitions over the images (images x repetitions x
    vertices): the mean of the Pearson r between each pair of single repetitions, then the Spearman-Brown
    step ``n r / (1 + (n - 1) r)``. ``n`` is the count of repetitions that the mean of a vertex has (its mean
    over the images: 3, or less for a vertex without data in some repetitions). A mean r at or below zero is
    a reliability of 0: the repetitions agree on nothing. A vertex without data in a repetition of some
    images uses its other images for that pair; NaN for a vertex with no pair."""
    count = by_repetition.shape[1]
    pairs = [_pearson_over_rows_with_data(by_repetition[:, first], by_repetition[:, second])
             for first in range(count) for second in range(first + 1, count)]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)             # a vertex with no pair
        r = np.nanmean(pairs, axis=0)
    present = np.isfinite(by_repetition).sum(axis=1).astype(float)      # images x vertices
    present[present == 0] = np.nan                                      # an image with no data is not in the mean
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        n = np.nanmean(present, axis=0)
    with np.errstate(invalid='ignore'):
        return np.where(np.isnan(r), np.nan, np.where(r > 0, n * r / (1 + (n - 1) * r), 0.0))


def _pearson_over_rows_with_data(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pearson r of each column over the rows where both have a value (NaN with fewer than three such rows)."""
    r = per_unit_pearson(a, b)
    incomplete = np.isnan(a).any(axis=0) | np.isnan(b).any(axis=0)
    count = (np.isfinite(a) & np.isfinite(b)).sum(axis=0)
    r[incomplete & (count <= 2)] = np.nan               # for example a vertex with no response at all
    for column in np.flatnonzero(incomplete & (count > 2)):
        rows = np.isfinite(a[:, column]) & np.isfinite(b[:, column])
        r[column] = per_unit_pearson(a[rows, column:column + 1], b[rows, column:column + 1])[0]
    return r

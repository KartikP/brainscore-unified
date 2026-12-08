"""Natural Scenes Dataset fMRI benchmark on the whole cortex (Allen et al. 2022, Nature Neuroscience 25:116-126).

Eight participants saw natural scene images (COCO), each image up to three times, in 30 to 40 sessions of
7T fMRI; the images spanned 8.4 degrees of visual angle. The data are the single-trial responses on the
fsaverage surface (version 3, betas_fithrf_GLMdenoise_RR), packaged locally with
``package_data('allen2022-nsd')``.

``Allen2022-fMRI-nsd-cortex-shared515`` asks ``neural:cortex`` on ``vision:image``. The target is every cortex vertex
of a participant with a reliable response, inside and outside the four regions of the brainscore_vision
Allen2022 benchmarks. The model's ``cortex`` selector names its layers, as many as it wants. Each layer is one
band (Contract Rule 5.1a): a banded ridge (the himalaya package, ``brainscore.metrics.encoding.banded_ridge``) maps
the layers to the vertices, each layer centred and scaled to the same total variance on the training images, with
the band weights and the penalty chosen per vertex on 5 inner folds of the training images (100 draws of band
weights, the first one equal weights; seed 0). No layer is reduced: each band is the image-by-image product of its
layer (its kernel), which holds the same information for a ridge.

The benchmark uses a part of the data set: 515 of the 1,000 shared images, and none of the about 9,000 images
that only one participant saw.

The images, the split, the vertex rule and the steps of the target are those of the brainscore_vision
Allen2022 surface benchmarks. For each participant:

1. Images: the 515 shared images that all 8 participants saw three times, in 5 folds of 103 (``fold`` of the
   stimulus set). Fold 1 is the score images of the split of the hosted stimulus sets (the brainscore_vision
   cut, 412 for the fit and 103 for the score); folds 2 to 5 are a fixed cut of its fit images (``folds.csv`` of
   the data plugin). Each fold is scored by a fit on the other four, with steps 2 to 6.
2. Target: per image and vertex, the mean of the repetitions that have data; each repetition z-scored per
   vertex within its session; then z-scored per vertex with the mean and standard deviation over the training
   images of the fit. A training image without data counts as 0, the mean; a test image without data is left
   out of the r of that vertex.
3. Vertices: those whose released NSD noise ceiling, for the mean of 3 repetitions, is above 30 percent.
4. Fit: the model's features for ``cortex`` (one ``participate`` session over the 515 images), one banded ridge on
   the training images of each fold; Pearson r per vertex on its test images. The model runs once: each layer
   is reduced to its image-by-image products, the band of that layer in every fit, and then dropped. ``Allen2022Cortex(..., layers_per_pass=1)`` asks the response one layer at a
   time, so the run holds one layer, not the whole response, with the same values (a subject that answers
   in one event, as a legacy model, gives the same values too). The registered benchmarks ask the whole
   response (the default, ``None``) until the parts are proven on real models.
5. Ceiling: the internal consistency of the responses to the test images of the fit, the idea of the ceiling
   of the brainscore_vision Allen2022 benchmarks, computed for the mean of three repetitions: per vertex, the
   mean of the Pearson r between each pair of repetitions over the 103 test images, then the Spearman-Brown step
   for three repetitions; then the median over the vertices. So the ceiling comes from the same images, the
   same vertices, the same correlation and the same median as the model's r.
6. Score: (median over the vertices of r) squared, with the sign of the median, divided by the ceiling. The
   internal consistency is a reliability, a share of variance, so the squared r is divided by it: the form
   of brainscore_vision (``explained_variance``, brainscore_vision pull request 2169).
   A vertex whose internal consistency is 0 (a mean pair r at or below zero) stays in both medians. This
   is not the rule of ``voxel_score``, the other voxel benchmarks' function, which leaves a voxel with a
   reliability at or below 0 out of both; the unit is the same.
   The value of a participant is the mean of the values of its 5 folds (the median r and the ceiling it
   states, the means of theirs).

The score states the value of each fold (``fold_values``, means over the participants) and, under its own name,
the value of fold 1 alone, which is comparable with brainscore_vision (``value_on_the_brainscore_vision_split``).
``error`` has two parts, both stated: the standard error over the participants (``error_participants``) and the
noise of the image sample (``error_images``), the SD over 100 fixed bootstrap draws of the images (seeds 5000 to
5099, the method of the check of 2026-12-04): in each draw the images are drawn with replacement, and the median r
and the ceiling of each fold are computed again from the drawn test images, with each fit as it is; the value of a
draw is the mean over the folds and the participants. ``error`` is the square root of the sum of the squares.
Limit: the image part keeps each fit as it is, so it leaves out the noise of the fit images, and it uses only the
vertices with every repetition of the test images of the fold. Limit: the value is limited by the count of fit images
(412 or 800 per fold), by a different amount for each model (measured on 2026-12-03).

Beside the score, ``value_with_scene_groups_held_out`` is the mean of 5 fits of the same steps, each scored on the
images of one scene group and fitted on the other four (``scene_group`` of the stimulus set: groups of the shared
images by the COCO supercategories of their annotations, made by k-means; see ``folds.csv``). It is not the score.
Limit: read no difference between models from it; it states how much of a value needs score images like the fit
images. The check of 2026-12-04 found that a cut of this kind changed no order of 6 models, and that the 515 images
carry its difference between models only weakly.

Three points differ from brainscore_vision on purpose (owner, 2026-12-03), because each is more exact:
brainscore_vision applies the Spearman-Brown step for two equal halves to one repetition against the mean of
two, which gives a ceiling 2 to 5 percent below the reliability of the mean of three; it squares a negative
median r into a positive score; and it scores a missing response as the value 0.

The benchmark value is the mean over the participants; each participant's value, raw median r, ceiling and
counts are on the score. ``per_vertex`` holds, for each participant, the r and the internal consistency of each
selected vertex for each fit (rows named by ``cut``: the 5 folds, then the 5 scene groups) with its hemisphere
and its vertex number on the fsaverage surface (for a brain map), and for every image the model's prediction in
the fold where it is a test image, the measured response and its ``fold`` (images x vertices), so that a score of
any set of vertices can be computed later with no model run.

``Allen2022-fMRI-nsd-cortex-shared1000`` (``n_images=1000``) has the same steps on more images and fewer
participants: the 1,000 shared images in 5 folds of 200 (fold 1 the score images of the hosted sets of the
brainscore_vision benchmarks on these images, 800 for the fit and 200 for the score) of participants 1, 2, 5 and 7,
who saw each of them three times.

``Allen2022Cortex(..., all_vertices=True)`` is the same benchmark with a map of the cortex surface: the fit and the
score of the reliable vertices (step 3) are equal to the benchmark without the option; the other vertices are fitted
the same way, each with its own band weights and penalty, and ``per_vertex`` holds every vertex in a
cortex area (an HCP_MMP1 label above 0: the medial wall is left out) and every reliable vertex, with ``selected``
true for the reliable ones. A vertex below the limit has a ceiling near 0: read its r, not a
normalized value.

The standard form applies no scale to the units: the unit values are the model's own, and a model that wants a scale
applies it in its own extractor. The scaled forms of ``unit_scale`` (in ``Allen2022Cortex`` and
``Allen2022CortexOwnImages``) are for comparison only: ``unit_scale=True`` gives each unit mean 0 and standard deviation
1 on the training images of each fit and applies the same numbers to its test images (a unit constant there, a standard
deviation at most ``UNIT_FLOOR`` of its root mean square, is 0); ``unit_scale=f``, a number between 0 and 1, does the
same with a gain limit (the standard deviation of a unit is not taken below ``f`` times the median standard deviation of
the units of its layer that are not constant, on the training images of the fit); ``unit_scale='range'`` does the same
and limits each scaled value of a test image to the range of its unit on the training images of the fit. Each layer is
then scaled to the same total variance, as in the standard form. With ``unit_scale=True`` one fold of four models on
form 515 broke (measured on 2026-12-06, with the one-band fit of that day); the two limits removed those breaks. The
score states its form in ``fit`` and in the attribute ``unit_scale`` (False, True, ``f`` or ``'range'``). With a
scale, each fit needs its own products of each layer, so the band takes about as many times the products' time and
memory as there are fits.
Limit: the memory plan counts the kept products (images x images x 8 bytes per layer) for 40 layers; a model with
more layers holds more than the plan counts. Limit: the memory check judges host memory; the GPU memory of the fit
(the kernels in float32, with a CUDA device) is not checked. Limit: the random search tries 100 draws of band
weights; with many layers it can miss a better one.

The full form (``Allen2022CortexOwnImages``, ``Allen2022-fMRI-nsd-cortex-full``; reserved by the owner for gated
scoring, which the code does not mark yet: no gate is built): participants 1, 2, 5 and 7 saw each of their 10,000
images three times, the 1,000 shared and about 9,000 that no other participant saw. The fit is on a participant's
own images, the score on the 1,000 shared images; the target, the vertex rule, the ceiling (the internal
consistency of the shared images' repetitions) and the value are those of steps 2 to 6, with one fit (no folds).
The images come from the
NSD image file (``package_data('allen2022-nsd-images')``), the responses of the own images from
``allen2022-nsd-means``. With about 10,000 images, the response of the cortex selector of a large model does not
fit in memory, so this form asks it in parts (``layers_per_pass='memory'``: as many layers per pass as the host
memory holds) and multiplies each layer in blocks of ``COLUMN_BLOCK`` units; the sums of the band then run in
another order than in the other forms, which agree with it to rounding. The score states what differs
(``differs_from_the_shared_forms``) and holds the per-vertex values in ``per_participant``.
"""
import functools
import numbers
from pathlib import Path
import warnings
from typing import Optional
from functools import partial

import numpy as np

from brainscore_core.metrics import per_unit_pearson
from brainscore import load_dataset, load_stimulus_set
from brainscore.benchmarks import VoxelBenchmark, voxel_score
from brainscore.benchmarks._voxel_benchmark import _rows
from brainscore.metrics.encoding import HIMALAYA_SEARCH, banded_ridge, himalaya_backend, himalaya_version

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
N_FOLDS = 5                         # the folds of the shared forms, and as many scene groups (folds.csv)
DRAWS = 100                         # the image bootstrap draws of the error (seeds 5000 + draw)
CUTS = tuple(f'fold{k}' for k in range(1, N_FOLDS + 1)) + tuple(f'scene_group{k}' for k in range(1, N_FOLDS + 1))
STATED = {
    'responses': 'NSD single-trial responses on the fsaverage surface, version 3 (betas_fithrf_GLMdenoise_RR), '
                 'z-scored per vertex within each session',
    'target': 'mean of the repetitions of each image that have data, then z-scored per vertex with the mean and '
              'standard deviation over the training images; a training image without data is 0, a test image '
              'without data is left out of the r of that vertex',
    'voxel_selection': f'released NSD noise ceiling for the mean of {REPETITIONS} repetitions above '
                       f'{NC_THRESHOLD:g} percent, in the whole cortex',
    'split': 'the 515 shared images that all 8 participants saw three times, in 5 folds of 103; each fold scored by '
             'a fit on the other four (412 images); fold 1 is the score images of the brainscore_vision Allen2022 '
             'benchmarks, folds 2 to 5 a fixed cut of their fit images (folds.csv of the data plugin); band weights '
             'and penalties on 5 inner folds of training images',
    'ceiling_method': 'internal consistency of the test repetitions for the mean of three: per vertex, the mean '
                      'of the Pearson r between each pair of repetitions over the test images, Spearman-Brown for '
                      'three repetitions; the median over the vertices; a vertex with a consistency of 0 (a mean '
                      'pair r at or below zero) stays in the median r and in this median',
    'normalization': 'per participant sign(m) * m ** 2 / ceiling, m the median over vertices of r: the ceiling is '
                     'a reliability, a share of variance (explained_variance of brainscore_vision, with the sign kept)',
    'median_of_vertex_values': 'per participant, beside the value: the median over the selected vertices of sign(r) * r ** 2 / '
                               'the internal consistency of that vertex (vertices with one above 0)',
    'differs_from_brainscore_vision': 'the Spearman-Brown step is for three repetitions (there: for two halves, on '
                                      'one repetition against two); the sign of a negative median r is kept; a '
                                      'test image without data is left out, not scored as 0',
    'fit': 'a banded ridge (himalaya MultipleKernelRidgeCV, random search): one band per layer, each layer centred '
           'and scaled to the same total variance on the training images, no reduction (the kernel of each layer); '
           'the band weights and the penalty chosen per vertex on 5 inner folds of the training images',
    'subset': 'a part of the data set: 515 of the 1,000 shared images, none of the images of one participant only',
    'visual_degrees': 8.4,
    'space': 'fsaverage surface, 163,842 vertices per hemisphere; `vertex` counts the left hemisphere, then the '
             'right; the atlas labels of each vertex are in `vertices.npz` of the packaged data',
}
STATED_OF_THE_FOLDS = {             # the shared forms
    'value_method': 'per participant the mean of the values of its 5 folds; the median r and the ceiling it states '
                    'are the means of theirs; fold_values: the value of each fold, the mean over the participants; the '
                    'counts of a participant are per fold, its median_of_vertex_values the mean over its folds; '
                    'value_on_the_brainscore_vision_split: the value of fold 1 alone, the split of the '
                    'brainscore_vision Allen2022 benchmarks, comparable with them',
    'error_method': 'square root of the sum of the squares of error_participants (SD of the values of the participants '
                    '/ square root of their count) and error_images (SD over 100 fixed bootstrap draws of the images, '
                    'seeds 5000 to 5099: the images drawn with replacement, the median r and the ceiling of each fold '
                    'computed again from its drawn test images with the fit as it is, then the mean over the folds and '
                    'the participants). Limit: the image part keeps each fit as it is (it leaves out the noise of the '
                    'fit images) and uses only the vertices with every repetition of the test images of the fold',
    'fit_images': 'Limit: the value is limited by the count of fit images (412 or 800 per fold), by a different '
                  'amount for each model',
    'scene_groups': 'value_with_scene_groups_held_out: the mean of 5 fits, each scored on the images of one scene '
                    'group and fitted on the other four groups, with the same steps; scene_group_values: the value of '
                    'each, the mean over the participants. The groups: k-means with 5 centres on the COCO '
                    'supercategories that the annotations of each image name (folds.csv of the data plugin); they '
                    'differ in size. Not the score. Limit: read no difference between models from it; it states how '
                    'much of a value needs score images like the fit images. On the 515 images the difference '
                    'between models is carried only weakly (check of 2026-12-04)',
}
UNIT_FLOOR = 1e-6                   # unit_scale: a unit whose SD is at most this share of its RMS is constant (0)
UNIT_SCALE_FIT = ('a banded ridge (himalaya MultipleKernelRidgeCV, random search): one band per layer, each unit of '
                  'each layer scaled to mean 0 and standard deviation 1 on the training images of each fit (a unit '
                  'constant there, SD at most 1e-6 of its root mean square, is 0), then each layer scaled to the same '
                  'total variance on the training images, no reduction; the band weights and the penalty chosen per '
                  'vertex on 5 inner folds of the training images')
UNIT_SCALE_LIMITS = {
    'gain': ('; the SD of a unit is not taken below {f:g} times the median SD of the units of its layer that are not '
             'constant, on the training images of the fit'),
    'range': '; each scaled value of a test image is limited to the range of its unit on the training images of the fit'}
SURFACE_MAP = ('per_vertex holds every surface vertex in a cortex area (an HCP_MMP1 label above 0 in `vertices.npz`: '
               'the medial wall is left out) and every selected vertex; per participant, n_vertices_in_map counts them '
               'and n_vertices_selected_outside_cortex counts the selected vertices with the label 0, which stay in '
               'the score. `selected` marks the vertices of the score (voxel_selection). A '
               'vertex that is not selected is fitted as a selected one, with its own band weights and penalty; its '
               'ceiling is near 0, so read its r, not r squared over its ceiling; a vertex with no response has no '
               'prediction, r or ceiling. The value, raw and ceiling are of the selected vertices only. Limit: the cortex of the map '
               'is the HCP_MMP1 atlas of fsaverage (a label above 0); the FreeSurfer cortex label differs from it on '
               '7,371 of 327,684 vertices, and a vertex outside the atlas has no map value unless it is selected.')


def Allen2022Cortex(participants=None, *, identifier: str, root=None,
                    all_vertices: bool = False, n_images: int = 515,
                    layers_per_pass: Optional[int] = None, unit_scale=False) -> VoxelBenchmark:
    """Predict the responses of the reliable cortex vertices to natural scenes (module docstring).

    Args:
        participants: the participants scored (default: all 8 for 515 images, the 4 with every shared image
            for 1000).
        identifier: the registry key.
        root: the packaged folder (default: the place ``package_data`` writes).
        all_vertices: also predict the vertices below the noise ceiling limit, for a map of the cortex surface
            (the medial wall left out). The score does not change (module docstring).
        layers_per_pass: ask the response in parts of this many layers (step 4); None: the whole response.
        n_images: 515 (the shared images that all 8 participants saw three times) or 1000 (every shared image;
            for participants 1, 2, 5 and 7).
        unit_scale: False (the default): no scale, the unit values of the model. For comparison only: True (each
            unit scaled on the training images of each fit), a gain limit ``f`` (a number between 0 and 1) or
            ``'range'`` (each scaled test value limited to the range of its unit there). Module docstring.
    """
    _unit_scale_rule(unit_scale)
    himalaya_version()              # the fit needs himalaya: refused before any model pass
    if n_images not in WITH_EVERY_IMAGE:
        raise ValueError(f'n_images is {n_images!r}; the forms are {sorted(WITH_EVERY_IMAGE)}.')
    participants = WITH_EVERY_IMAGE[n_images] if participants is None else participants
    return VoxelBenchmark(identifier, region='cortex', participants=participants, bibtex=BIBTEX,
                          stimuli=partial(load_stimulus_set, DATA, n_images),
                          data=partial(_data, root=root, all_vertices=all_vertices),
                          consume=lambda stimuli, parts: _one_band(stimuli, unit_scale), layers_per_pass=layers_per_pass,
                          # The fit sees at most one column per image per band; the band holds at most two float64
                          # copies of one layer at a time (part_copy_bytes 16: the layer and its centred copy); the plan
                          # states the participants' data and the kept products.
                          execution_plan={'metric_feature_width': n_images, 'part_copy_bytes': 16,
                                          **_data_plan(participants, root, all_vertices, n_images,
                                                       cuts=len(CUTS) if unit_scale is not False else 1)},
                          n_targets=partial(_n_targets, participants, root, all_vertices),
                          fit=_fit, value=_signed_r_squared_over_ceiling,
                          stated=partial(_stated, n_images=n_images, all_vertices=all_vertices,
                                         unit_scale=unit_scale))


def Allen2022CortexOwnImages(participants=OWN_IMAGES_PARTICIPANTS, *, identifier: str, root=None, images_root=None,
                             all_vertices: bool = False, layers_per_pass='memory',
                             unit_scale=False) -> VoxelBenchmark:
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
        unit_scale: as ``Allen2022Cortex``.
    """
    _unit_scale_rule(unit_scale)
    himalaya_version()              # the fit needs himalaya: refused before any model pass
    return VoxelBenchmark(identifier, region='cortex', participants=participants, bibtex=BIBTEX,
                          participant_stimuli=partial(load_stimulus_set, f'{DATA}-images', root=images_root),
                          data=partial(_data, root=root, all_vertices=all_vertices, own=True),
                          consume=partial(_one_band_in_blocks, unit_scale=unit_scale), layers_per_pass=layers_per_pass,
                          # The fit sees at most one column per image; the run holds one part in float32 (the
                          # float64 copies are of one block of COLUMN_BLOCK units: at most two, as in the shared forms).
                          execution_plan={'metric_feature_width': OWN_IMAGES,
                                          **_data_plan(participants, root, all_vertices, OWN_IMAGES, own=True)},
                          n_targets=partial(_n_targets, participants, root, all_vertices),
                          fit=_fit, value=_value_with_vertices,
                          stated=partial(_stated_own_images, all_vertices=all_vertices, unit_scale=unit_scale))


def _with_own_images(shared, participant, stimuli, test, root, all_vertices: bool, columns) -> np.ndarray:
    """The target before its z-score, in stimulus-set order: the shared (test) images from their repetitions
    (``shared``), each own image its mean over its repetitions; the vertices ``columns`` of those read (``_data``)."""
    own = np.asarray(stimuli['stimulus_id'][~test]).astype(str)
    if set(own) & set(np.asarray(stimuli['stimulus_id'][test]).astype(str)):
        raise ValueError(f'{participant}: an image is both an own (fit) and a shared (score) image.')
    means = load_dataset(f'{DATA}-means', participant, -1.0 if all_vertices else NC_THRESHOLD, root=root)
    rows = _rows(means['stimulus_id'].values.astype(str), own, participant)
    values = means.values[np.ix_(rows, columns)]
    # As every shared image (each of its repetitions has data): each own image seen three times and with a response.
    lacking = (means['n_repetitions'].values[rows] < REPETITIONS) | np.isnan(values).all(axis=1)
    if lacking.any():
        raise ValueError(f'{participant} did not see {int(lacking.sum())} of its {len(own)} own images three times '
                         f'with a response (for example {own[np.flatnonzero(lacking)[0]]}): the own images are for '
                         'participants 1, 2, 5 and 7, or the packaged files are not those of the NSD experiment.')
    target = np.empty((len(stimuli), shared.shape[1]), dtype=shared.dtype)
    target[test] = shared
    target[~test] = values
    return target


def _value_with_vertices(benchmark, r, part) -> tuple:
    """The value of the one fit (``_value_of_one_fit``), and the per-vertex values among the facts of the
    participant: with each participant's own images the part is freed after its value, so ``stated`` does not see
    it."""
    value, median_r, ceiling, facts = _value_of_one_fit(benchmark, r[0], part['ceiling'][0], part['selected'])
    return value, median_r, ceiling, {**facts, 'per_vertex': _per_vertex(part, r)}


def _stated_own_images(layers, fitted, *, all_vertices: bool = False, unit_scale=False) -> dict:
    # One fit, no folds; the per-vertex values are per participant: per_participant[<participant>]['per_vertex'].
    stated = dict(ceiling_aggregation='median_over_vertices', layers=layers, **STATED)
    stated['unit_scale'] = _unit_scale_value(unit_scale)       # the form of the scale, as given: no text to read
    if unit_scale is not False:
        stated['fit'] = _unit_scale_fit(unit_scale)
    stated.update(_fit_versions())
    if all_vertices:
        stated['surface_map'] = SURFACE_MAP.replace('per_vertex holds',
                                                    "per_participant[<participant>]['per_vertex'] holds")
    stated.update(
        split='each participant\'s own images (about 9,000, seen by that participant only) for the fit, the 1,000 '
              'shared images for the score; band weights and penalties on 5 inner folds of training images',
        subset=f'{len(fitted)} of the 8 participants (those who saw each of their 10,000 images three times); every '
               'image of each',
        target=STATED['target'] + '; the mean and standard deviation are over the participant\'s own images',
        differs_from_the_shared_forms='the images of the fit are those of one participant, not shared images; the '
                                      'fit images and the score images differ in kind (own and shared); each layer '
                                      'is centred and multiplied in blocks of units, so the sums of the band run in '
                                      'another order (values agree to rounding); the per-vertex values are in '
                                      'per_participant')
    return stated


def _data_plan(participants, root, all_vertices: bool, n_images: int, own: bool = False, cuts: int = 1) -> dict:
    """The benchmark's own arrays for the memory check (``ExecutionPlan`` ``data_bytes`` and ``data_peak_bytes``),
    as functions read with the plan; ``T`` is the most vertices of one participant (``_n_targets``), 4 bytes each,
    and ``R`` those the loaders read (T; with the map every surface vertex, the map leaving some out after the reading).

    Shared images: the mean response of every participant is kept (P x images x T), and a run keeps the prediction
    and the target of every image of every participant (2 x P x images x T); the reading of the last participant
    adds the repetitions of the 1,000 shared images (3,000 x R) and its cube (images x 3 x T), and then, with the
    repetitions freed, the cube, the mean (images x T) and the image bootstrap of the error (``_draw_bytes``).
    Own images: one participant at a time: its target (images x T) and two float64 copies of a block of the band
    (images x COLUMN_BLOCK x 16 bytes); the reading holds at its peak the means of all its images (images x R), the
    target, a copy of the own images, the cube of the shared images, its copy of the selected vertices and their
    mean (at most (2 x images + 6 x 1,000) x T); the repetitions (3,000 x R) are freed before. The float64 copies of
    one layer in the band of the shared forms are ``part_copy_bytes`` (16). Both forms add the kept products of the
    layers (``_kept_products``)."""
    vertices = functools.lru_cache(maxsize=1)(partial(_n_targets, participants, root, all_vertices))   # ncsnr read once
    read = functools.lru_cache(maxsize=1)(lambda: _cortex_areas(root).size if all_vertices else vertices())
    products = _kept_products(n_images, cuts)
    if own:
        return {'data_bytes': lambda: n_images * (vertices() * 4 + COLUMN_BLOCK * 16) + products,
                'data_peak_bytes': lambda: ((2 * n_images + 6 * SHARED_IMAGES) * vertices() + n_images * read()) * 4}
    kept = lambda: 3 * len(participants) * n_images * vertices() * 4 + products
    return {'data_bytes': kept,
            'data_peak_bytes': lambda: kept() + max(3 * SHARED_IMAGES * 4 * read() + 3 * n_images * 4 * vertices(),
                                                    vertices() * (4 * n_images * 4 + _draw_bytes(n_images)))}


def _kept_products(n_images: int, cuts: int = 1) -> int:
    """Bytes of the products of the layers kept for the fit: images x images in float64 per layer and per fit that
    needs its own (``cuts``: 1 without a unit scale), counted for 40 layers (a ``Limit:`` of the module docstring)."""
    return 40 * cuts * n_images ** 2 * 8


def _draw_bytes(n_images: int) -> int:
    """Bytes per vertex of the image bootstrap of one fold at its peak (n the images of one fold), an upper bound of
    both of its steps: the ceilings of the reading hold the fold's repetitions in float64, the centred pair and a
    product (48 n) and the draws x vertices arrays (64 per draw); 16 n more is the margin for the copies of the
    fold's rows. The r of the scoring holds less."""
    return 64 * (n_images // N_FOLDS) + 64 * DRAWS


def _n_targets(participants, root, all_vertices: bool) -> int:
    """The most vertices one participant has in the fit, from the noise ceiling files alone (the memory check); with
    the map, those in a cortex area or selected (the HCP_MMP1 label of ``vertices.npz`` too)."""
    ceilings = [load_dataset(f'{DATA}-noise-ceiling', participant, root=root) for participant in participants]
    in_area = _cortex_areas(root) > 0 if all_vertices else False
    return max(int((in_area | (ceiling > NC_THRESHOLD)).sum()) for ceiling in ceilings)


def _cortex_areas(root) -> np.ndarray:
    """The HCP_MMP1 label of each surface vertex in the order of the packaged files (0: in no cortex area), from
    ``vertices.npz``; read for the map only."""
    from brainscore.data.local import data_home
    path = (Path(root) if root is not None else data_home() / 'packaged' / DATA) / 'vertices.npz'
    with np.load(path) as vertices:
        if 'HCP_MMP1' not in vertices.files:
            raise ValueError(f"{path} has no HCP_MMP1 label: the map (all_vertices=True) "
                             'needs it to leave out the vertices in no cortex area. These files were packaged before '
                             'the packaging wrote the label. Package the data again into a new folder, one call per '
                             "participant: `brainscore.data.package_data('allen2022-nsd', output=<new folder>, "
                             "part='subj01')`, and give that folder as root; or score without all_vertices.")
        return vertices['HCP_MMP1']


def _data(participant: str, stimuli, *, root, all_vertices: bool = False, own: bool = False) -> dict:
    """The mean response, the test rows of each fit (``cuts``) and the ceiling of each fit (cuts x vertices) of one
    participant (steps 1-3); rows in stimulus-set order. The target of a fit is made from the mean by ``_z_scored``.
    ``own``: the stimuli are the participant's own images (``train``) and the shared ones (``test``), one fit; the
    repetitions are those of the shared images, and the mean of an own image is its mean over its repetitions
    (``allen2022-nsd-means``), as the mean of a shared image is."""
    trials = load_dataset(DATA, participant, -1.0 if all_vertices else NC_THRESHOLD, root=root)
    test = stimuli['split'].values == 'test'
    cuts = [test] if own else _cuts(stimuli)
    shown = stimuli[test] if own else stimuli           # the images whose repetitions are read
    selected = trials['noise_ceiling'].values > NC_THRESHOLD        # the vertices of the fit's penalty and the score
    if not selected.any():
        raise ValueError(f'{participant} has no vertex with a noise ceiling above {NC_THRESHOLD:g} percent: '
                         'nothing to score.')
    # The vertices kept: each in a cortex area (an HCP_MMP1 label above 0; the map leaves out the medial wall) and
    # each selected one, which stays in the score where it is. Without the map every vertex read is selected.
    in_area = _cortex_areas(root)[trials['vertex'].values] > 0 if all_vertices else selected
    columns = np.flatnonzero(in_area | selected)
    outside = int((selected & ~in_area).sum())
    image, repetition = trials['stimulus_id'].values.astype(str), trials['repetition'].values
    cube = np.stack([trials.values[np.ix_(np.flatnonzero(repetition == number)[
        _rows(image[repetition == number], shown['stimulus_id'], participant)], columns)]
        for number in range(1, REPETITIONS + 1)], axis=1)                # images x repetitions x vertices
    place = {key: trials[key].values[columns] for key in ('hemisphere', 'vertex_index', 'vertex')}
    selected = selected[columns]
    del trials                                                  # every shared image by repetition: not needed again
    of_selected = cube if selected.all() else cube[:, :, selected]
    if np.isnan(of_selected).all(axis=2).any():
        reason = ('the participant did not see each of them three times (the 1,000 images are for participants 1, 2, '
                  '5 and 7), or ' if len(shown) == 1000 and not own else '')
        raise ValueError(f'{participant} lacks a repetition of one of the {len(shown)} images: {reason}the packaged '
                         'files are not those of the NSD experiment.')
    with np.errstate(invalid='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)     # a vertex without data: its mean is NaN
        mean = np.nanmean(cube, axis=1)
    if own:
        mean = _with_own_images(mean, participant, stimuli, test, root, all_vertices, columns)
        drawn = {}
    else:       # the image part of the error: the ceiling of each fold in each draw, on its complete vertices
        counts = _draw_counts(len(stimuli))
        complete = np.stack([selected & np.isfinite(cube[cut]).all(axis=(0, 1)) for cut in cuts[:N_FOLDS]])
        drawn = {'complete': complete, 'drawn_ceilings': np.stack([np.nanmedian(_weighted_consistency(
            counts[:, cut], cube[cut][:, :, full].astype(np.float64)), axis=1) for cut, full in zip(cuts, complete)])}
    return {'stimulus_id': stimuli['stimulus_id'], 'mean': mean, 'test': test, 'cuts': cuts, **drawn,
            'ceiling': np.stack([_internal_consistency(cube if own else cube[cut]) for cut in cuts]),
            **place, 'selected': selected,
            'facts': {'n_vertices_selected': int(selected.sum()), 'n_images_fitted': int((~test).sum()),
                      'n_images_scored': int(test.sum()),
                      'n_vertices_without_data_in_a_repetition': int(np.isnan(of_selected).any(axis=(0, 1)).sum()),
                      **({'n_vertices_in_map': len(columns), 'n_vertices_selected_outside_cortex': outside}
                         if all_vertices else {})}}


def _cuts(stimuli) -> list:
    """The test images of each fit of the shared forms (``CUTS``): the 5 folds of the score, then the 5 scene groups."""
    return [stimuli[column].values == number for column in ('fold', 'scene_group') for number in range(1, N_FOLDS + 1)]


def _z_scored(mean, test) -> tuple:
    """The target of one fit (step 2) and the vertices with a value on a training image (false: a vertex with no
    response)."""
    with np.errstate(invalid='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)     # a vertex without data: its mean is NaN
        spread = np.nanstd(mean[~test], axis=0)
        target = (mean - np.nanmean(mean[~test], axis=0)) / np.where(spread > 0, spread, 1)
    with_data = np.isfinite(target[~test]).any(axis=0)
    # A training image without data counts as the mean response (0) in the fit. A test image without data
    # stays missing: it is left out of the r of that vertex, so no made-up value is scored.
    target[~test] = np.nan_to_num(target[~test])
    return target, with_data


def _fit(response, layers, part) -> tuple:
    """Held-out r per vertex of each fit (cuts x vertices, step 4), each on the products of the layers (``_band``).
    The predictions and the targets of the test images of the folds of the score (each image once; with own images
    the one fit) are kept on ``part`` for ``per_vertex``, with the ``fold`` of each image (0: not scored)."""
    mean, cuts = part.pop('mean'), part['cuts']
    scored = np.logical_or.reduce(cuts[:N_FOLDS])
    shape = (int(scored.sum()), mean.shape[1])
    prediction, kept, fold, r = np.full(shape, np.nan, np.float32), np.full(shape, np.nan, np.float32), np.zeros(
        len(scored), dtype=int), []
    for index, test in enumerate(cuts):
        target, with_data = _z_scored(mean, test)
        if index == len(cuts) - 1:
            del mean                        # with own images the part is not kept: the means are freed before the fit
        kernels = response[:, min(index, response.shape[1] - 1)]   # one product per layer, or one per fit and layer
        held = _one_fit(kernels, target, test, part['selected'], with_data)
        r.append(_pearson_over_rows_with_data(target[test], held))
        if index < N_FOLDS:
            prediction[test[scored]], kept[test[scored]], fold[test] = held, target[test], index + 1
    part.update(prediction=prediction, target=kept, fold=fold)
    return np.stack(r), {}


def _one_fit(products, target, test, selected, with_data) -> np.ndarray:
    """The predictions of the test images by one banded ridge on the training images (``banded_ridge``): one band per
    layer (``products``: images x layers x images), each scaled to the same total variance on the training images;
    the band weights and the penalty chosen per vertex on inner folds of training images."""
    train = ~test
    kernels = _scaled_kernels(products, train)
    held = np.full((int(test.sum()), target.shape[1]), np.nan, dtype=target.dtype)
    fitted = selected
    if selected.all():
        held[:] = banded_ridge(kernels, target[train], train, test, alphas=ALPHA_GRID)
    else:       # a map of the cortex surface: the other vertices are fitted the same way, after the selected ones
        target = target[train]          # a selection of columns is copied in row order, as the fit above reads it
        held[:, selected] = banded_ridge(kernels, np.ascontiguousarray(target[:, selected]), train, test,
                                         alphas=ALPHA_GRID)
        # A vertex with no response is not fitted: its prediction stays missing. In blocks, to bound the memory.
        other = np.flatnonzero(~selected & with_data)
        for first in range(0, len(other), MAP_BLOCK):
            block = other[first:first + MAP_BLOCK]
            held[:, block] = banded_ridge(kernels, np.ascontiguousarray(target[:, block]), train, test,
                                          alphas=ALPHA_GRID)
        fitted = selected | with_data
    if not np.isfinite(held[:, fitted]).all():      # a prediction without a value is a fault of the run, not data
        raise ValueError('the fit gave a prediction that is not a number: the response of the subject or the fit '
                         'is not usable.')
    return held


def _scaled_kernels(products, train) -> np.ndarray:
    """Layers x images x images: the product of each layer divided by its total variance on the training rows (the
    trace of its training block centred there, over the training rows); a layer constant there adds nothing and is
    left out. The centring itself is the fit's (an intercept), so the product may carry any mean."""
    kernels = []
    for layer in range(products.shape[1]):
        block = products[:, layer][np.ix_(train, train)]
        spread = (np.trace(block) - block.sum() / len(block)) / len(block)
        if spread > 0:
            kernels.append(products[:, layer] / spread)
    if not kernels:
        raise ValueError('every layer of the response is constant over the images: nothing to fit.')
    return np.stack(kernels)


def _signed_r_squared_over_ceiling(benchmark, r, part) -> tuple:
    """The value of each fit (``_value_of_one_fit``); the participant's value, median r and ceiling are the means over
    the folds of the score (steps 5 and 6). The value of each fit is kept on ``part`` for ``stated``."""
    of_cuts = [_value_of_one_fit(benchmark, r_of_cut, ceiling, part['selected'])
               for r_of_cut, ceiling in zip(r, part['ceiling'])]
    part['values'] = [value for value, *_ in of_cuts]
    scored = part['fold'] > 0                           # the rows of prediction and target
    counts, fold = _draw_counts(len(scored))[:, scored], part['fold'][scored]
    drawn = []
    for index, (full, ceilings) in enumerate(zip(part['complete'], part['drawn_ceilings'])):
        rows = fold == index + 1
        median_r = np.nanmedian(_weighted_r(counts[:, rows], part['prediction'][rows][:, full],
                                            part['target'][rows][:, full]), axis=1)
        drawn.append(np.sign(median_r) * median_r ** 2 / ceilings)
    part['image_draws'] = np.mean(drawn, axis=0)        # the participant's value in each draw
    folds = of_cuts[:N_FOLDS]
    value, median_r, ceiling = (float(np.mean([fold[index] for fold in folds])) for index in range(3))
    return value, median_r, ceiling, {
        'ceiling': ceiling, 'fold_values': part['values'][:N_FOLDS], 'fold_median_r': [fold[1] for fold in folds],
        'fold_ceilings': [fold[2] for fold in folds],
        'median_of_vertex_values': float(np.mean([fold[3]['median_of_vertex_values'] for fold in folds])),
        **{key: [fold[3][key] for fold in folds] for key in ('n_vertices_scored', 'n_vertices_with_own_ceiling')},
        'scene_group_values': part['values'][N_FOLDS:]}


def _value_of_one_fit(benchmark, r, ceilings, selected) -> tuple:
    """(median over the vertices of r) squared, with its sign, over the ceiling (steps 5 and 6). The two
    medians are over the same vertices: those with an r and an internal consistency."""
    kept = np.isfinite(r) & np.isfinite(ceilings) & selected
    if not kept.any():
        raise ValueError('no vertex has both an r and an internal consistency: nothing to score.')
    score = voxel_score(benchmark, np.where(kept, r, np.nan))           # the median r and the counts
    median_r, ceiling = float(score.attrs['raw']), float(np.median(ceilings[kept]))
    if not ceiling > 0:
        raise ValueError(f'the internal consistency of the test repetitions is {ceiling}: no ceiling to divide by.')
    # The other order, stated beside the value: each vertex normalized by its own internal consistency, then
    # the median. The ceiling of one vertex comes from the test images only and has more noise than the median
    # ceiling; a vertex with an internal consistency of 0 has no such value, which takes the least reliable
    # vertices out of the median; and a median of ratios is not the ratio of the medians, with or without noise.
    own = kept & (ceilings > 0)
    with np.errstate(invalid='ignore', divide='ignore'):
        of_vertex = np.sign(r[own]) * r[own] ** 2 / ceilings[own]
    return float(np.sign(median_r)) * median_r ** 2 / ceiling, median_r, ceiling, {
        'ceiling': ceiling, 'n_vertices_scored': score.attrs['n_voxels_scored'],
        'median_of_vertex_values': float(np.median(of_vertex)) if own.any() else float('nan'),
        'n_vertices_with_own_ceiling': int(own.sum())}


def _per_vertex(part, r) -> dict:
    """The values of each vertex. With more than one fit (the shared forms) ``r`` and ``ceiling`` have one row per
    fit, named by ``cut``, and the images are every image, each with its ``fold``; with one fit (own images) they
    are the arrays of that fit and its test images."""
    several, scored = len(r) > 1, part['fold'] > 0
    return {'vertex': part['vertex'], 'hemisphere': part['hemisphere'],
            'vertex_index': part['vertex_index'],      # the vertex of its fsaverage hemisphere
            'r': r if several else r[0], 'ceiling': part['ceiling'] if several else part['ceiling'][0],
            'selected': part['selected'],
            'stimulus_id': np.asarray(part['stimulus_id']).astype(str)[scored],   # rows of the next two
            'prediction': part['prediction'],                  # images x vertices
            'target': part['target'],
            **({'cut': np.array(CUTS), 'fold': part['fold'][scored]} if several else {})}


def _stated(layers, fitted, *, n_images: int = 515, all_vertices: bool = False, unit_scale=False) -> dict:
    per_vertex = {participant: _per_vertex(part, r) for participant, (part, r) in fitted.items()}
    values = np.array([part['values'] for part, _ in fitted.values()])        # participants x fits (CUTS)
    of_participant = values[:, :N_FOLDS].mean(axis=1)
    participants = float(np.std(of_participant, ddof=1) / np.sqrt(len(of_participant))) if len(of_participant) > 1 \
        else float('nan')
    images = float(np.std(np.mean([part['image_draws'] for part, _ in fitted.values()], axis=0), ddof=1))
    stated = dict(STATED, **STATED_OF_THE_FOLDS, fold_values=values[:, :N_FOLDS].mean(axis=0).tolist(),
                  value_on_the_brainscore_vision_split=float(values[:, 0].mean()),
                  error=float(np.hypot(participants, images)), error_participants=participants, error_images=images,
                  value_with_scene_groups_held_out=float(values[:, N_FOLDS:].mean()),
                  scene_group_values=values[:, N_FOLDS:].mean(axis=0).tolist())
    if n_images == 1000:
        stated.update(
            split='the 1,000 shared images, for the participants who saw each of them three times, in 5 folds of 200; '
                  'each fold scored by a fit on the other four (800 images); fold 1 is the score images of the '
                  'brainscore_vision Allen2022 benchmarks on these images, folds 2 to 5 a fixed cut of their fit '
                  'images (folds.csv of the data plugin); penalties on one held-out fold of training images',
            subset='a part of the data set: the 1,000 shared images, none of the images of one participant only; '
                   f'{len(fitted)} of the 8 participants')
    if all_vertices:
        stated['surface_map'] = SURFACE_MAP
    stated['unit_scale'] = _unit_scale_value(unit_scale)       # the form of the scale, as given: no text to read
    if unit_scale is not False:
        stated['fit'] = _unit_scale_fit(unit_scale)
    stated.update(_fit_versions())
    return dict(ceiling_aggregation='median_over_vertices', per_vertex=per_vertex, layers=layers, **stated)


def _fit_versions() -> dict:
    """The himalaya version, the backend and the search of the fit, stated on the score; read when the score is made, so
    the search stated is the one that ran."""
    return {'himalaya_version': himalaya_version(), 'fit_backend': himalaya_backend(),
            'fit_search': {**HIMALAYA_SEARCH, 'alphas': list(ALPHA_GRID)}}


def _one_band(stimuli, unit_scale=False) -> tuple:
    """``(add, finish)`` (the benchmark's ``consume``): the image-by-image products of each layer, the band of that
    layer in every fit (``_cuts``).

    A ridge reads its features only through the products of rows. ``add`` takes the response of every image,
    one or more layers at a time, and keeps the products of each layer; the layer is then dropped. So no layer is
    cut, the fit does not grow with the width of a layer, and the model runs once for every fit. ``unit_scale``: each
    unit scaled on the training rows of each fit first (``_band``).
    """
    return _band(_cuts(stimuli), unit_scale=unit_scale)


def _one_band_in_blocks(part, unit_scale=False) -> tuple:
    """``_one_band`` for each participant's own images (``consume(part)``), with each layer centred and multiplied
    in blocks of ``COLUMN_BLOCK`` units: the run holds one layer in float32 and one block in float64, not the layer
    in float64. The sums of a product run in another order than in ``_one_band``: the values agree to rounding."""
    return _band(part['cuts'], COLUMN_BLOCK, unit_scale)


def _band(cuts, block=None, unit_scale=False) -> tuple:
    """``(add, finish)`` of ``_one_band`` for the fits whose test rows are ``cuts``; ``block``: the units of one
    product. Each layer is centred on the training rows of the first fit and multiplied once: the fit centres each
    product on its own training rows (an intercept), so one product serves every fit. ``finish`` returns images x 1 x
    layers x images and the layer names. ``unit_scale``: for each fit, each unit of the layer is scaled on the
    training rows of that fit (``_unit_scaled``) and the layer multiplied again, since a scale per unit is not a step on
    the products; ``finish`` then returns images x fits x layers x images. A layer comes whole in one ``add``, so the
    scale is the same for one part and for many. A gain limit (``_unit_scale_rule``) reads the units of the whole
    layer first (``_layer_sd``: their median SD), then scales them."""
    fraction, clip = _unit_scale_rule(unit_scale)
    rows, train = len(cuts[0]), ~cuts[0]
    products, names = [], []            # per layer: fits x images x images (one fit without a unit scale)

    def add(features, layers, positions):
        if len(positions) != rows:
            raise ValueError(f'the products of rows need the response of all {rows} images at once; '
                             f'got {len(positions)}.')
        for name in dict.fromkeys(layers):
            if name in names:
                raise ValueError(f'the response gave layer {name!r} twice.')
            names.append(name)
            columns = np.flatnonzero(layers == name)
            if unit_scale is not False:
                step = block or len(columns)
                of_cuts = np.zeros((len(cuts), rows, rows))
                for index, cut in enumerate(cuts):
                    floor = fraction * _layer_sd(features, columns, step, ~cut) if fraction else 0.0
                    for first in range(0, len(columns), step):
                        layer = _unit_scaled(np.asarray(features[:, columns[first:first + step]], dtype=np.float64),
                                             ~cut, floor, clip)
                        of_cuts[index] += layer @ layer.T
                        del layer                   # one float64 copy of the layer at a time
                products.append(of_cuts)
                continue
            of_layer, step = np.zeros((1, rows, rows)), block or len(columns)
            for first in range(0, len(columns), step):
                layer = np.asarray(features[:, columns[first:first + step]], dtype=np.float64)
                layer -= layer[train].mean(axis=0)
                of_layer[0] += layer @ layer.T
            products.append(of_layer)
            del layer

    def finish():
        if not names:
            raise ValueError('the response gave no layer: nothing to fit.')
        kept = np.empty((rows, products[0].shape[0], len(products), rows))
        for index in range(len(products)):          # each product freed as it is copied: one copy at a time
            kept[:, :, index] = products[index].transpose(1, 0, 2)
            products[index] = None
        return kept, np.array(names)
    return add, finish


def _unit_scale_rule(unit_scale) -> tuple:
    """``(f, clip)`` of a ``unit_scale`` value: True (the scale), a number ``f`` between 0 and 1 (the gain limit) or
    ``'range'`` (the range limit); False (no scale) gives ``(0.0, False)`` too. Any other value is refused."""
    if unit_scale is False or unit_scale is True:
        return 0.0, False
    if unit_scale == 'range':
        return 0.0, True
    if isinstance(unit_scale, numbers.Real) and not isinstance(unit_scale, (bool, np.bool_)) and 0 < unit_scale < 1:
        return float(unit_scale), False
    raise ValueError(f"unit_scale is {unit_scale!r}; give False, True, a gain limit between 0 and 1, or 'range'.")


def _unit_scale_value(unit_scale):
    """The ``unit_scale`` attribute of a score: False, True, the gain limit as a float, or ``'range'``; one value per
    form, so that a value of one form is not taken for a value of another."""
    fraction, clip = _unit_scale_rule(unit_scale)
    return fraction if fraction else 'range' if clip else bool(unit_scale)


def _unit_scale_fit(unit_scale) -> str:
    """The ``fit`` text of a score with the scale on."""
    fraction, clip = _unit_scale_rule(unit_scale)
    limit = UNIT_SCALE_LIMITS['gain'].format(f=fraction) if fraction else UNIT_SCALE_LIMITS['range'] if clip else ''
    return UNIT_SCALE_FIT.replace(' is 0), then', f' is 0{limit}), then')


def _centred(layer: np.ndarray, weights: np.ndarray) -> tuple:
    """Each unit of ``layer`` centred in place on the rows with a weight; ``(variance, constant)`` of each unit there,
    constant: a standard deviation at most ``UNIT_FLOOR`` of its root mean square (constant to the rounding of float32).
    The sums over the rows are weighted sums, so no copy of the rows is made. A value that is not finite is refused:
    a weight of 0 does not keep it out of a sum (0 x NaN is NaN), so a test row would enter the training sums."""
    square = np.einsum('i,ij,ij->j', weights, layer, layer)
    if not np.isfinite(square).all():
        raise ValueError(f'the response has a value that is not finite (NaN or Inf) in '
                         f'{int((~np.isfinite(square)).sum())} units; the unit scale needs finite values.')
    layer -= weights @ layer
    variance = np.einsum('i,ij,ij->j', weights, layer, layer)
    return variance, variance <= UNIT_FLOOR ** 2 * square


def _layer_sd(features, columns, step: int, train: np.ndarray) -> float:
    """The median standard deviation, on the rows ``train``, of the units ``columns`` of ``features`` that are not
    constant there (0 when every unit is constant); read ``step`` units at a time."""
    weights, varying = train / train.sum(), []
    for first in range(0, len(columns), step):
        variance, constant = _centred(np.asarray(features[:, columns[first:first + step]], dtype=np.float64), weights)
        varying.append(variance[~constant])
    varying = np.concatenate(varying)
    return float(np.median(np.sqrt(varying))) if len(varying) else 0.0


def _unit_scaled(layer: np.ndarray, train: np.ndarray, floor: float = 0.0, clip: bool = False) -> np.ndarray:
    """``layer`` (rows x units, float64) changed in place: each unit at mean 0 and standard deviation 1 on the rows
    ``train``, the same numbers applied to the other rows; a unit constant on ``train`` (``_centred``) is 0. ``floor``:
    a standard deviation below it is taken as ``floor`` (the gain limit). ``clip``: each value limited to the range of
    its unit on ``train`` (the range limit; the minimum and maximum read only the rows ``train``, with no copy of
    them)."""
    variance, constant = _centred(layer, train / train.sum())
    if floor:
        variance = np.maximum(variance, floor ** 2)
    layer *= np.where(constant, 0.0, 1 / np.sqrt(np.where(constant, 1.0, variance)))
    if clip:
        rows = train[:, None]
        np.clip(layer, np.min(layer, axis=0, where=rows, initial=np.inf),
                np.max(layer, axis=0, where=rows, initial=-np.inf), out=layer)
    return layer


def _draw_counts(n_images: int) -> np.ndarray:
    """Draws x images: how often each image is in each image bootstrap draw (drawn with replacement; seeds 5000 +
    draw, so every run draws the same images)."""
    return np.stack([np.bincount(np.random.default_rng(5000 + draw).integers(0, n_images, n_images),
                                 minlength=n_images) for draw in range(DRAWS)]).astype(np.float64)


def _weighted_r(weights: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pearson r of each column of ``a`` and ``b`` (rows x columns) with each row counted ``weights`` times
    (draws x rows): draws x columns."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    a, b = a - a.mean(axis=0), b - b.mean(axis=0)               # for the rounding only
    total = weights.sum(axis=1, keepdims=True)
    mean_a, mean_b = weights @ a / total, weights @ b / total
    covariance = weights @ (a * b) / total - mean_a * mean_b
    variance_a = weights @ (a * a) / total - mean_a ** 2
    variance_b = weights @ (b * b) / total - mean_b ** 2
    with np.errstate(invalid='ignore', divide='ignore'):
        return covariance / np.sqrt(variance_a * variance_b)


def _weighted_consistency(weights: np.ndarray, by_repetition: np.ndarray) -> np.ndarray:
    """``_internal_consistency`` of complete vertices (images x repetitions x vertices) with each image counted
    ``weights`` times (draws x images): draws x vertices."""
    count = by_repetition.shape[1]
    r = np.mean([_weighted_r(weights, by_repetition[:, first], by_repetition[:, second])
                 for first in range(count) for second in range(first + 1, count)], axis=0)
    with np.errstate(invalid='ignore'):
        return np.where(np.isnan(r), np.nan, np.where(r > 0, count * r / (1 + (count - 1) * r), 0.0))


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

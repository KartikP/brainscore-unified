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
   images of the fit. A training image without data counts as 0, the mean; a test image without data in one of its
   repetitions is left out of that vertex: of the r, its count, the stored target and the ceiling.
3. Vertices: those whose released NSD noise ceiling, for the mean of 3 repetitions, is above 30 percent.
   Limit: the release computes that ceiling from every image of the participant, so the scored images (5 to 10
   percent of them) are in the number that selects the vertices; the packaged data hold only the means of the
   other images, so it cannot be computed without them.
4. Fit: the model's features for ``cortex`` (one ``participate`` session over the 515 images), one banded ridge on
   the training images of each fold; Pearson r per vertex on its test images. The model runs once: each layer
   is reduced to its image-by-image products, the band of that layer in every fit, and then dropped. ``Allen2022Cortex(..., layers_per_pass=1)`` asks the response one layer at a
   time, so the run holds one layer, not the whole response, with the same values (a subject that answers
   in one event, as a legacy model, gives the same values too). The registered benchmarks ask the whole
   response (the default, ``None``) until the parts are proven on real models.
5. Ceiling: the reliability of the mean of the three repetitions of the test images of the fit, per vertex, from the
   variance across the repetitions (``across_trial_variance``); then the median over the vertices. So the ceiling
   comes from the same images, the same vertices and the same median as the model's r. A vertex without data in a
   repetition of some test images takes, for the r and for the ceiling, the images on which it has every repetition.
6. Score: (median over the vertices of r) squared, with the sign of the median, divided by the ceiling. The
   ceiling is a reliability, a share of variance, so the squared r is divided by it: the form
   of brainscore_vision (``explained_variance``, brainscore_vision pull request 2169).
   A vertex whose reliability is 0 stays in both medians, as in ``voxel_score``.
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
brainscore_vision takes its ceiling from one repetition against the mean of two, with the Spearman-Brown step for
two equal halves, which gives a ceiling 2 to 5 percent below the reliability of the mean of three; it squares a negative
median r into a positive score; and it scores a missing response as the value 0.

The benchmark value is the mean over the participants; each participant's value, raw median r, ceiling and
counts are on the score. ``per_vertex`` holds, for each participant, the r and the reliability of each
selected vertex for each fit (rows named by ``cut``: the 5 folds, then the 5 scene groups) with its hemisphere
and its vertex number on the fsaverage surface (for a brain map), and for every image the model's prediction in
the fold where it is a test image, the measured response and its ``fold`` (images x vertices), so that a score of
any set of vertices can be computed later with no model run. The table of the units (``unit_scores``, with
``unit_rule``) holds, for each participant, the r and the reliability of each vertex in each of the 5 folds
of the score (the one fit of the form with own images) and whether the vertex counts there; ``region_score(score)``
gives the value from it, and ``region_score(score, {'region': 'V1'})`` the value of the vertices of one region.

Beside the value, the score states the value of each region of the selected vertices (``region_values``, per
participant and the mean over the participants, with ``n_vertices_by_region``): V1, V2, V3, V4, IT, dorsal and lateral
visual (``dorsal_lateral``) and ``other``, as ``regions.csv`` of the data plugin defines them from the atlas labels of
``vertices.npz`` (V1, V2, V4 and IT as the brainscore_vision Allen2022 surface benchmarks; ``STATED_REGIONS``). Each is
the function of the value (``_value_of_one_fit``) on the vertices of the region, with the fit of the score; the value,
the fit and the selected vertices do not read the regions. The regions cost one read of two atlas arrays of
``vertices.npz`` per participant, in every form. ``per_vertex`` also holds, for each selected vertex, the weight the
search chose for each layer (``band_weights``, the mean over the folds of the score, float32, rows named by
``band_layer`` in the order of the model's layers, the order of the response), and the score states the plain mean of
each layer's weight over the vertices of each region (``region_band_weights``, a depth profile in the order of the
model's layers).

The score also states how many selected vertices have a held-out r above 0 (``n_vertices_significant``,
``share_significant``; per region ``region_share_significant``), a fact that selects no vertex for the value. Per
vertex and fold of the score, z = atanh(r) sqrt(n - 3) (Fisher; n the test images with every repetition of that vertex,
``n_images_with_data`` of ``per_vertex``); the folds combine by Stouffer, sum z / sqrt(5), one-sided; then
Benjamini-Hochberg at a false discovery rate of 0.05 over the selected vertices of each participant. Stouffer over the
folds tests the r of the score itself, and the folds have disjoint test images, so their tests are independent given
the fits; one r over the predictions of all folds would mix five fits (each with its own intercept and scale).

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

The benchmark applies no scale to the units (owner, 2026-12-08): the unit values are the model's own, and a model that
wants a scale applies it in its own extractor. Each layer as a whole is scaled to the same total variance on the
training images of each fit (``banded_ridge``).
Limit: the memory plan counts the kept products (images x images per layer) for 40 layers; a model with more layers
holds more than the plan counts. Limit: the memory check judges host memory; the GPU memory of the fit (the kernels in
float32, with a CUDA device) is not checked. The limits of the search itself (100 draws: a per-vertex map is not
stable) are those of ``banded_ridge``, stated on the score (``fit_limits``).

The full form (``Allen2022CortexOwnImages``, ``Allen2022-fMRI-nsd-cortex-full``; reserved by the owner for gated
scoring, which the code does not mark yet: no gate is built): participants 1, 2, 5 and 7 saw each of their 10,000
images three times, the 1,000 shared and about 9,000 that no other participant saw. The fit is on a participant's
own images, the score on the 1,000 shared images; the target, the vertex rule, the ceiling (the
reliability of the shared images' repetitions) and the value are those of steps 2 to 6, with one fit (no folds).
The images come from the
NSD image file (``package_data('allen2022-nsd-images')``), the responses of the own images from
``allen2022-nsd-means``. With about 10,000 images, the response of the cortex selector of a large model does not
fit in memory, so this form asks it in parts (``layers_per_pass='memory'``: as many layers per pass as the host
memory holds) and multiplies each layer in blocks of ``COLUMN_BLOCK`` units; the sums of the band then run in
another order than in the other forms, which agree with it to rounding. The score states what differs
(``differs_from_the_shared_forms``) and holds the per-vertex values in ``per_participant``.

The fsaverage5 variant (``Allen2022CortexFsaverage5``, ``Allen2022-fMRI-nsd-cortex-shared515-fsaverage5``) is
``Allen2022-fMRI-nsd-cortex-shared515`` on the 20,484 vertices of fsaverage5 only: fsaverage5 vertex i of a hemisphere
is fsaverage vertex i, so these are the first 10,242 vertices of each fsaverage hemisphere. The images, the folds, the
target, the vertex rule (on these vertices), the fit, the ceiling and the value are those of the parent; for the same
fit a vertex has the same r in both. A subject that predicts the vertices of fsaverage5 or fsaverage itself
(``units:fsaverage5``, ``units:fsaverage``) is scored with no fit (``_direct``): its prediction of the test images of
each fold, against the target of that fold. A subject that takes clips only (``vision:video``) sees each image as a
still clip of 3 s, the time NSD showed each image (3 s on, 1 s off; Allen et al. 2022), stated as ``input_adaptation``
(``CLIP``); a subject that takes images sees the image. The parent benchmarks show images only.
"""
import atexit
import csv
import functools
import hashlib
import os
from pathlib import Path
import shutil
import tempfile
import warnings
from typing import Optional
from functools import partial

import numpy as np
import pandas as pd
import xarray as xr

from brainscore_core.metrics import per_unit_pearson
from brainscore import load_dataset, load_stimulus_set
from brainscore.benchmarks import VoxelBenchmark, across_trial_variance, restated, voxel_score
from brainscore.data import allen2022 as nsd_data_plugin
from brainscore.metrics.encoding import (
    banded_ridge, banded_ridge_bytes, banded_ridge_stated, layer_products)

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
# The list stops at 1e-4: a lower penalty is below the precision of the float32 products of the fit (a list to 1e-10
# lowered the held-out value in float32 and not in float64).
ALPHA_GRID = tuple(float(10.0 ** (e / 2)) for e in range(-8, 9))    # the response has unit mean variance
N_FOLDS = 5                         # the folds of the shared forms, and as many scene groups (folds.csv)
DRAWS = 100                         # the image bootstrap draws of the error (seeds 5000 + draw)
# The regions of the region values (``regions.csv`` of the data plugin; module docstring); other: every other vertex.
REGIONS = ('V1', 'V2', 'V3', 'V4', 'IT', 'dorsal_lateral', 'other')
REGIONS_TABLE = Path(nsd_data_plugin.__file__).with_name('regions.csv')
# A region with fewer selected vertices for a participant states its value with a note (proposed 2026-12-09; the
# number is the owner's decision).
FEW_REGION_VERTICES = 100
FALSE_DISCOVERY_RATE = 0.05         # Benjamini-Hochberg over the selected vertices of one participant (significance)
CUTS = tuple(f'fold{k}' for k in range(1, N_FOLDS + 1)) + tuple(f'scene_group{k}' for k in range(1, N_FOLDS + 1))
FSAVERAGE5_VERTICES = 10242         # per hemisphere: the first vertices of each fsaverage hemisphere (the variant)
# The still clip of an image for a subject that takes clips only (the variant). A still clip has no motion: the frame
# rate only sets the count of equal frames. Lossless (FFV1), so every frame is the image.
CLIP = {'kind': 'clip_from_image', 'duration_s': 3.0, 'fps': 30, 'frames': 90, 'codec': 'FFV1 (lossless), mkv',
        'note': 'every frame is the image, 3 s as NSD showed it (Allen et al. 2022); a still clip has no motion, so '
                'the frame rate only sets the count of equal frames; an odd side of the image gets its last row or '
                'column once more, since the writer keeps even sizes only'}
STATED_FSAVERAGE5 = {
    'subset': 'a part of the data set: 515 of the 1,000 shared images, none of the images of one participant only; '
              'the 20,484 vertices of fsaverage5 (the first 10,242 of each fsaverage hemisphere), of which those '
              'of voxel_selection count',
    'space': 'the vertices of fsaverage5 on the fsaverage surface: fsaverage5 vertex i of a hemisphere is fsaverage '
             'vertex i; `vertex` and the index of unit_scores are the fsaverage numbers (left hemisphere, then right, '
             '163,842 each)'}
DIRECT_FIT = ('none: the subject predicts the vertices itself (neural_response); the r of each vertex is that of its '
              'prediction on the test images of each fold, against the target of that fold; no image is fitted')
# What a direct score states in place of the parent's sentences that describe a fit (``_stated_fsaverage5``).
STATED_DIRECT = {
    'split': 'the 515 shared images that all 8 participants saw three times, in 5 folds of 103; fold 1 is the score '
             'images of the brainscore_vision Allen2022 benchmarks, folds 2 to 5 a fixed cut of the other images '
             '(folds.csv of the data plugin); each fold is scored on its own images (the held-out rows), with no fit',
    'target': 'per image and vertex, the mean of the repetitions that have data; then, in each fold, standardized per '
              'vertex with the mean and the standard deviation (ddof 0) over the images outside that fold, the other '
              'four folds (a standard deviation of 0 divides by 1); per_vertex target holds these values, each image '
              'with the standardization of its own fold (each scene group is standardized the same way with the '
              'images outside that group). An image without data in one of its repetitions is missing there and is '
              'left out of the r and the ceiling of that vertex. The r does not depend on the standardization: a scale '
              'or shift per vertex does not change it',
    'error_method': 'square root of the sum of the squares of error_participants (SD of the values of the participants '
                    '/ square root of their count) and error_images (SD over 100 fixed bootstrap draws of the images, '
                    'seeds 5000 to 5099: the images drawn with replacement, the median r and the ceiling of each fold '
                    'computed again from its drawn images with the same prediction, then the mean over the folds and '
                    'the participants). Limit: the image part uses only the vertices with every repetition of the '
                    'images of the fold',
    'scene_groups': 'value_with_scene_groups_held_out: the mean of the values of the 5 scene groups, each scored on '
                    'the images of its group with the same prediction; scene_group_values: the value of each, the mean '
                    'over the participants. The groups: k-means with 5 centres on the COCO supercategories that the '
                    'annotations of each image name (folds.csv of the data plugin); they differ in size. Not the '
                    'score. Limit: read no difference between models from it',
    'regions': 'region_values: the value of the selected vertices in each region, per participant (per_participant) and '
               'the mean over the participants, by the function of the value (_value_of_one_fit) on the r of the '
               'prediction in each fold of the score; region_median_r, n_vertices_by_region, '
               'n_vertices_significant_by_region and region_share_significant as for the value, and region_notes for a '
               f'region with fewer than {FEW_REGION_VERTICES} selected vertices or no value; the regions are those of '
               'regions.csv of the data plugin, by the atlas labels of vertices.npz; no layer profile (the subject gives '
               'one prediction). Limit: no error is stated for a region value',
    'fit': DIRECT_FIT}
# The parent's statements of a fit that a direct score leaves out (with those of banded_ridge_stated).
NOT_STATED_DIRECT = ('fit_images',)
_CLIP_FOLDER = []                   # the temporary folder of the clips of this process (``_clip_folder``)
STATED = {
    'responses': 'NSD single-trial responses on the fsaverage surface, version 3 (betas_fithrf_GLMdenoise_RR), '
                 'z-scored per vertex within each session',
    'target': 'mean of the repetitions of each image that have data, then z-scored per vertex with the mean and '
              'standard deviation over the training images; a training image without data is 0, a test image '
              'without data in one of its repetitions is left out of the r and the ceiling of that vertex',
    'voxel_selection': f'released NSD noise ceiling for the mean of {REPETITIONS} repetitions above '
                       f'{NC_THRESHOLD:g} percent, in the whole cortex. Limit: the release computes it from every image '
                       'of the participant, the scored images (5 to 10 percent of them) too',
    'split': 'the 515 shared images that all 8 participants saw three times, in 5 folds of 103; each fold scored by '
             'a fit on the other four (412 images); fold 1 is the score images of the brainscore_vision Allen2022 '
             'benchmarks, folds 2 to 5 a fixed cut of their fit images (folds.csv of the data plugin); band weights '
             'and penalties on 5 inner folds of training images',
    'ceiling_method': 'per vertex the reliability of the mean of the three repetitions of the test images, from the '
                      'variance across the repetitions (across_trial_variance; a vertex without data in some '
                      'repetitions: on the images on which it has all three, as its r); the median over the vertices; '
                      'a vertex with a reliability of 0 stays in the median r and in this median',
    'normalization': 'per participant sign(m) * m ** 2 / ceiling, m the median over vertices of r: the ceiling is '
                     'a reliability, a share of variance (explained_variance of brainscore_vision, with the sign kept)',
    'median_of_vertex_values': 'per participant, beside the value: the median over the selected vertices of sign(r) * r ** 2 / '
                               'the reliability of that vertex (vertices with one above 0)',
    'differs_from_brainscore_vision': 'the ceiling is the reliability of the mean of three repetitions, from the '
                                      'variance across them (there: one repetition against two, with the '
                                      'Spearman-Brown step for two halves); the sign of a negative median r is kept; a '
                                      'test image without data in one of its repetitions is left out, not scored as 0',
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
OWN_IMAGES_KERNELS = ('; the products of the about 10,000 images of a participant kept in float32 (the GPU fit computes '
                      'in float32 too)')
SURFACE_MAP = ('per_vertex holds every surface vertex in a cortex area (an HCP_MMP1 label above 0 in `vertices.npz`: '
               'the medial wall is left out) and every selected vertex; per participant, n_vertices_in_map counts them '
               'and n_vertices_selected_outside_cortex counts the selected vertices with the label 0, which stay in '
               'the score. `selected` marks the vertices of the score (voxel_selection). A '
               'vertex that is not selected is fitted as a selected one, with its own band weights and penalty; its '
               'ceiling is near 0, so read its r, not r squared over its ceiling; a vertex with no response has no '
               'prediction, r or ceiling. The value, raw and ceiling are of the selected vertices only. Limit: the cortex of the map '
               'is the HCP_MMP1 atlas of fsaverage (a label above 0); the FreeSurfer cortex label differs from it on '
               '7,371 of 327,684 vertices, and a vertex outside the atlas has no map value unless it is selected.')
STATED_SIGNIFICANCE = (
    'n_vertices_significant and share_significant: per participant, the selected vertices whose held-out r is above 0 '
    'and their share; share_significant on the score: the mean over the participants; per region '
    'n_vertices_significant_by_region and region_share_significant. Per vertex and fold of the score z = atanh(r) '
    'sqrt(n - 3), n its test images with every repetition (per_vertex n_images_with_data); Stouffer over the folds, '
    'sum z / sqrt(folds), one-sided; Benjamini-Hochberg at a false discovery rate of 0.05 over the selected vertices of the '
    'participant (one family per participant; the regions count from it). A vertex without an r or with 3 test images '
    'or fewer in a fold has p = 1. A fact only: it selects no vertex for the value.')
# The same for a direct score without region values (vertices.npz without the atlas labels): no sentence of regions.
STATED_SIGNIFICANCE_WITHOUT_REGIONS = STATED_SIGNIFICANCE.replace(
    '; per region n_vertices_significant_by_region and region_share_significant', '').replace(
    '; the regions count from it', '')
STATED_REGIONS = (
    'region_values: the value of the selected vertices in each region, per participant (per_participant) and the mean '
    'over the participants, by the function of the value (_value_of_one_fit: per fit, (median r) squared with its '
    'sign over the median reliability of those vertices; the mean over the folds of the score) and the fit '
    'of the score; region_median_r: the raw value of each region, the median r of its vertices (the mean over the '
    'folds, then over the participants), as raw and median_r are of the whole set; n_vertices_by_region: the '
    'selected vertices in each region (on the score, the sum over the participants); region_band_weights: per region '
    'and layer (in the order of the model\'s layers), the plain mean over the selected vertices of the region of the weight of '
    'that layer (the band weight the search chose per vertex, the mean over the folds of the score; per_vertex '
    'band_weights and band_layer hold them, for the selected vertices). The regions are those of '
    'regions.csv of the data plugin, by the atlas labels of vertices.npz: V1, '
    'V2 and V4 the Kastner2015 areas and IT the ventral label of the NSD streams atlas, as the brainscore_vision '
    'Allen2022 surface benchmarks; V3 the Kastner2015 V3v and V3d; dorsal_lateral the midlateral, midparietal, '
    'lateral and parietal streams labels and the Kastner2015 areas TO1 to SPL1; other every other selected vertex. '
    'A vertex is in the region of the first row of the table that one of its labels matches, so the regions are '
    'disjoint and hold every selected vertex. The value of the score is not a weighted sum of the region values. A '
    'region with no vertex that has an r and a reliability, or with a median reliability not '
    'above 0, has no value (NaN, the reason in region_notes), and then its mean is NaN. A region with fewer than '
    f'{FEW_REGION_VERTICES} '
    'selected vertices for a participant states its value with a note in region_notes (the number is proposed and '
    'is the owner\'s decision).'
    ' Limit: no error is stated for a region value. Limit: where atlases overlap the first row wins, so the '
    'selected hV4 and V1 to V3 vertices in the streams ventral label (29 to 46 per participant) count in V1 to '
    'V4, and IT holds the legacy IT less those vertices. Limit: other holds the selected vertices of the streams early '
    'and midventral labels outside the Kastner2015 areas (430 to 1,470 per participant) besides the cortex '
    'outside the visual atlases.')


def Allen2022Cortex(participants=None, *, identifier: str, root=None,
                    all_vertices: bool = False, n_images: int = 515,
                    layers_per_pass: Optional[int] = None) -> VoxelBenchmark:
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
    """
    banded_ridge_stated(ALPHA_GRID)  # the fit needs himalaya: refused before any model pass
    if n_images not in WITH_EVERY_IMAGE:
        raise ValueError(f'n_images is {n_images!r}; the forms are {sorted(WITH_EVERY_IMAGE)}.')
    participants = WITH_EVERY_IMAGE[n_images] if participants is None else participants
    return VoxelBenchmark(identifier, region='cortex', participants=participants, bibtex=BIBTEX,
                          stimuli=partial(load_stimulus_set, DATA, n_images),
                          data=partial(_data, root=root, all_vertices=all_vertices),
                          consume=_products, layers_per_pass=layers_per_pass,
                          # The fit sees at most one column per image per band; the products hold at most two float64
                          # copies of one layer at a time (part_copy_bytes 16: the layer and the training rows of its
                          # centring); the plan states the participants' data and the kept products.
                          execution_plan={'metric_feature_width': n_images, 'part_copy_bytes': 16,
                                          **_data_plan(participants, root, all_vertices, n_images)},
                          fit=_fit, value=_signed_r_squared_over_ceiling,
                          stated=partial(_stated, n_images=n_images, all_vertices=all_vertices),
                          units=partial(_units, folds=CUTS[:N_FOLDS]), unit_rule=UNIT_RULE)


def Allen2022CortexFsaverage5(participants=PARTICIPANTS, *, identifier: str, root=None,
                              hemisphere_vertices: int = FSAVERAGE5_VERTICES) -> VoxelBenchmark:
    """``Allen2022-fMRI-nsd-cortex-shared515`` on the vertices of fsaverage5, for fitted and direct subjects (module
    docstring, "The fsaverage5 variant").

    Args:
        participants: the participants scored (default: all 8).
        identifier: the registry key.
        root: the packaged folder (default: the place ``package_data`` writes).
        hemisphere_vertices: the first vertices of each hemisphere that the variant keeps (10,242: fsaverage5).
    """
    banded_ridge_stated(ALPHA_GRID)  # the fit needs himalaya: refused before any model pass
    # The plan counts the vertices of the parent (``_data_plan``): an upper bound of the variant's.
    return VoxelBenchmark(identifier, region='cortex', participants=participants, bibtex=BIBTEX,
                          stimuli=partial(load_stimulus_set, DATA, 515), inputs=('vision:image', 'vision:video'),
                          form=_shown, data=partial(_data, root=root, hemisphere_vertices=hemisphere_vertices),
                          consume=_products,
                          execution_plan={'metric_feature_width': 515, 'part_copy_bytes': 16,
                                          **_data_plan(participants, root, False, 515)},
                          fit=_fit, value=_signed_r_squared_over_ceiling, stated=_stated_fsaverage5,
                          units=partial(_units, folds=CUTS[:N_FOLDS]), unit_rule=UNIT_RULE,
                          direct=_direct, space='fsaverage')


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
    banded_ridge_stated(ALPHA_GRID)  # the fit needs himalaya: refused before any model pass
    return VoxelBenchmark(identifier, region='cortex', participants=participants, bibtex=BIBTEX,
                          participant_stimuli=partial(load_stimulus_set, f'{DATA}-images', root=images_root),
                          data=partial(_data, root=root, all_vertices=all_vertices, own=True),
                          consume=_products_in_blocks, layers_per_pass=layers_per_pass,
                          # The fit sees at most one column per image; the run holds one part in float32 (the
                          # float64 copies are of one block of COLUMN_BLOCK units: at most two, as in the shared forms).
                          execution_plan={'metric_feature_width': OWN_IMAGES,
                                          **_data_plan(participants, root, all_vertices, OWN_IMAGES, own=True)},
                          fit=_fit, value=_value_with_vertices,
                          stated=partial(_stated_own_images, all_vertices=all_vertices),
                          units=partial(_units, folds=('all',)), unit_rule=UNIT_RULE)


def _with_own_images(shared, participant, stimuli, test, root, all_vertices: bool, columns) -> np.ndarray:
    """The target before its z-score, in stimulus-set order: the shared (test) images from their repetitions
    (``shared``), each own image its mean over its repetitions; the vertices ``columns`` of those read (``_data``)."""
    own = np.asarray(stimuli['stimulus_id'][~test]).astype(str)
    if set(own) & set(np.asarray(stimuli['stimulus_id'][test]).astype(str)):
        raise ValueError(f'{participant}: an image is both an own (fit) and a shared (score) image.')
    means = load_dataset(f'{DATA}-means', participant, -1.0 if all_vertices else NC_THRESHOLD, root=root)
    rows = _rows_of(means['stimulus_id'].values.astype(str), own, participant)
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
    part['significant'] = _significant(r[:1], part['n_images_with_data'], part['selected'])
    return value, median_r, ceiling, {**facts, **_region_values(benchmark, r[:1], part['ceiling'][:1], part),
                                      **_significance(part),
                                      'per_vertex': _per_vertex(part, r)}


def _stated_own_images(layers, fitted, *, all_vertices: bool = False) -> dict:
    # One fit, no folds; the per-vertex values are per participant: per_participant[<participant>]['per_vertex'].
    stated = dict(ceiling_aggregation='median_over_vertices', layers=layers, **STATED)
    stated['fit'] += OWN_IMAGES_KERNELS
    stated.update(banded_ridge_stated(ALPHA_GRID))
    if all_vertices:
        stated['surface_map'] = SURFACE_MAP.replace('per_vertex holds',
                                                    "per_participant[<participant>]['per_vertex'] holds")
    stated['significance'] = STATED_SIGNIFICANCE + ' In this form, per participant only, on its one fit.'
    # The part of each participant is freed after its value, so the region values are per participant only.
    stated['regions'] = STATED_REGIONS + (' In this form the region values and counts are per participant only (no '
                                          'mean over the participants on the score), when the packaged '
                                          'vertices.npz has the atlases of the table.')
    stated.update(
        split='each participant\'s own images (about 9,000, seen by that participant only) for the fit, the 1,000 '
              'shared images for the score; band weights and penalties on 5 inner folds of training images',
        subset=f'{len(fitted)} of the 8 participants (those who saw each of their 10,000 images three times); every '
               'image of each',
        target=STATED['target'] + '; the mean and standard deviation are over the participant\'s own images',
        differs_from_the_shared_forms='the images of the fit are those of one participant, not shared images; the '
                                      'fit images and the score images differ in kind (own and shared); each layer '
                                      'is centred and multiplied in blocks of units, so the sums of the products run '
                                      'in another order (values agree to rounding), and the products are kept in '
                                      'float32; the per-vertex values are in per_participant')
    return stated


def _data_plan(participants, root, all_vertices: bool, n_images: int, own: bool = False) -> dict:
    """The benchmark's own arrays and its targets for the memory check (``ExecutionPlan`` ``data_bytes``,
    ``data_peak_bytes`` and ``n_targets``), as functions read with the plan; ``T`` is the most vertices of one participant (``_n_targets``), 4 bytes each,
    and ``R`` those the loaders read (T; with the map every surface vertex, the map leaving some out after the reading).

    Shared images: the mean response of every participant is kept (P x images x T), with the mark of the images with
    every repetition (1 byte each), and a run keeps the prediction
    and the target of every image of every participant (2 x P x images x T); the reading of the last participant
    adds the repetitions of the 1,000 shared images (3,000 x R) and its cube (images x 3 x T), and then, with the
    repetitions freed, the cube, the mean (images x T) and the image bootstrap of the error (``_draw_bytes``).
    Own images: one participant at a time: its target (images x T) and two float64 copies of a block of the band
    (images x COLUMN_BLOCK x 16 bytes); the reading holds at its peak the means of all its images (images x R), the
    target, a copy of the own images, the cube of the shared images, its copy of the selected vertices and their
    mean (at most (2 x images + 6 x 1,000) x T); the repetitions (3,000 x R) are freed before. The float64 copies of
    one layer in the products of the shared forms are ``part_copy_bytes`` (16). Both forms add the kept products of the
    layers (``_kept_products``) and the arrays himalaya allocates itself on the host in the fit (``banded_ridge_bytes``,
    40 layers)."""
    vertices = functools.lru_cache(maxsize=1)(partial(_n_targets, participants, root, all_vertices))   # ncsnr read once
    read = functools.lru_cache(maxsize=1)(lambda: _cortex_areas(root).size if all_vertices else vertices())
    if own:
        products = _kept_products(n_images, own)
        return {'n_targets': vertices,
                'data_bytes': lambda: n_images * (vertices() * 4 + COLUMN_BLOCK * 16) + products
                + len(participants) * vertices() * _vertex_facts_bytes(1) + banded_ridge_bytes(
                    n_images - SHARED_IMAGES, SHARED_IMAGES, 40, len(ALPHA_GRID), vertices(), itemsize=4),
                'data_peak_bytes': lambda: ((2 * n_images + 6 * SHARED_IMAGES) * vertices() + n_images * read()) * 4}
    # the products of the images of the stimulus set (its rows, as the products have)
    images = functools.lru_cache(maxsize=1)(lambda: len(load_stimulus_set(DATA, n_images)))
    per_vertex = n_images * (3 * 4 + 1) + _vertex_facts_bytes(N_FOLDS)
    kept = lambda: per_vertex * len(participants) * vertices() + _kept_products(
        images()) + banded_ridge_bytes(
        images() - images() // N_FOLDS, images() // N_FOLDS, 40, len(ALPHA_GRID), vertices())
    return {'n_targets': vertices, 'data_bytes': kept,
            'data_peak_bytes': lambda: kept() + max(3 * SHARED_IMAGES * 4 * read() + 3 * n_images * 4 * vertices(),
                                                    vertices() * (4 * n_images * 4 + _draw_bytes(n_images)))}


def _vertex_facts_bytes(fits: int) -> int:
    """Bytes per vertex of the per-vertex facts every participant keeps until the score: the band weights of 40 layers
    (float32) and the count of test images with every repetition in each fit of the score (int16)."""
    return 40 * 4 + fits * 2


def _kept_products(n_images: int, own: bool = False) -> int:
    """Bytes of the products of the layers, counted for 40 layers (a ``Limit:`` of the module docstring): images x
    images per layer, and the copies of them at most as large, which the fit makes: the scaled kernels of one fit
    (``banded_ridge``) and, with shared images, each participant's rows. Shared forms: three copies in float64; own
    images: two in float32 (``OWN_IMAGES_KERNELS``)."""
    return 40 * n_images ** 2 * (2 * 4 if own else 3 * 8)


def _rows_of(have, wanted, participant: str) -> np.ndarray:
    """The row of each wanted stimulus identifier in ``have`` (its identifiers are unique: an image's mean, or one
    repetition of each image)."""
    rows = pd.Index(have).get_indexer(wanted)
    if (rows < 0).any():
        raise ValueError(f'{participant} has no row for {int((rows < 0).sum())} stimuli '
                         f'(for example {np.asarray(wanted)[rows < 0][0]}).')
    return rows


def _draw_bytes(n_images: int) -> int:
    """Bytes per vertex of the image bootstrap of one fold at its peak (n the images of one fold), an upper bound of
    both of its steps: the r of the scoring holds the centred pair and a product in float64, with the copies of the
    fold's rows (at most 64 n), and the draws x vertices arrays (64 per draw). The ceilings of the reading hold less:
    the fold's repetitions and one drawn copy of them in float32, and a block of the estimator."""
    return 64 * (n_images // N_FOLDS) + 64 * DRAWS


def _n_targets(participants, root, all_vertices: bool) -> int:
    """The most vertices one participant has in the fit, from the noise ceiling files alone (the memory check); with
    the map, those in a cortex area or selected (the HCP_MMP1 label of ``vertices.npz`` too)."""
    ceilings = [load_dataset(f'{DATA}-noise-ceiling', participant, root=root) for participant in participants]
    in_area = _cortex_areas(root) > 0 if all_vertices else False
    return max(int((in_area | (ceiling > NC_THRESHOLD)).sum()) for ceiling in ceilings)


def _vertices_file(root) -> Path:
    from brainscore.data.local import data_home
    return (Path(root) if root is not None else data_home() / 'packaged' / DATA) / 'vertices.npz'


def _cortex_areas(root) -> np.ndarray:
    """The HCP_MMP1 label of each surface vertex in the order of the packaged files (0: in no cortex area), from
    ``vertices.npz``; read for the map only."""
    path = _vertices_file(root)
    with np.load(path) as vertices:
        if 'HCP_MMP1' not in vertices.files:
            raise ValueError(f"{path} has no HCP_MMP1 label: the map (all_vertices=True) "
                             'needs it to leave out the vertices in no cortex area. These files were packaged before '
                             'the packaging wrote the label. Package the data again into a new folder, one call per '
                             "participant: `brainscore.data.package_data('allen2022-nsd', output=<new folder>, "
                             "part='subj01')`, and give that folder as root; or score without all_vertices.")
        return vertices['HCP_MMP1']


def _regions(root, vertex: np.ndarray) -> Optional[np.ndarray]:
    """The region (``REGIONS``) of each surface vertex ``vertex``: the region of the first row of ``regions.csv``
    whose atlas label the vertex has in ``vertices.npz``, else ``other``. None when the packaged file lacks an atlas
    of the table (packaged before the atlas labels): no region values, and no value changes. An atlas without the
    names of its labels, or with another name at a label of the table, is an error."""
    with REGIONS_TABLE.open() as handle:
        table = list(csv.DictReader(handle))
    region = np.full(len(vertex), 'other', dtype=object)
    with np.load(_vertices_file(root)) as vertices:
        if not {row['atlas'] for row in table} <= set(vertices.files):
            return None
        labels = {atlas: vertices[atlas][vertex].astype(int) for atlas in {row['atlas'] for row in table}}
        unnamed = sorted(atlas for atlas in labels if f'{atlas}_names' not in vertices.files)
        if unnamed:     # the packaging writes the labels and their names together
            raise ValueError(f"vertices.npz has the labels of {', '.join(unnamed)} without their names "
                             f"(<atlas>_names): the labels of {REGIONS_TABLE.name} cannot be checked. Package the "
                             "data again.")
        names = {atlas: vertices[f'{atlas}_names'] for atlas in labels}
    for row in reversed(table):         # the first row a vertex matches is written last
        atlas, label = row['atlas'], int(row['label'])
        if str(names[atlas][label]) != row['area']:
            raise ValueError(f"{REGIONS_TABLE.name}: label {label} of {atlas} is {str(names[atlas][label])!r} in "
                             f"vertices.npz, not {row['area']!r}: the packaged atlas is not the one of the table.")
        region[labels[atlas] == label] = row['region']
    return region


def _data(participant: str, stimuli, *, root, all_vertices: bool = False, own: bool = False,
          hemisphere_vertices: Optional[int] = None) -> dict:
    """The mean response, the test rows of each fit (``cuts``) and the ceiling of each fit (cuts x vertices) of one
    participant (steps 1-3); rows in stimulus-set order. The target of a fit is made from the mean by ``_z_scored``.
    ``own``: the stimuli are the participant's own images (``train``) and the shared ones (``test``), one fit; the
    repetitions are those of the shared images, and the mean of an own image is its mean over its repetitions
    (``allen2022-nsd-means``), as the mean of a shared image is. ``hemisphere_vertices``: only the vertices of each
    hemisphere below that number (the fsaverage5 variant)."""
    trials = load_dataset(DATA, participant, -1.0 if all_vertices else NC_THRESHOLD, root=root)
    test = stimuli['split'].values == 'test'
    cuts = [test] if own else _cuts(stimuli)
    shown = stimuli[test] if own else stimuli           # the images whose repetitions are read
    selected = trials['noise_ceiling'].values > NC_THRESHOLD        # the vertices of the fit's penalty and the score
    if hemisphere_vertices is not None:
        selected &= trials['vertex_index'].values < hemisphere_vertices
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
        _rows_of(image[repetition == number], shown['stimulus_id'], participant)], columns)]
        for number in range(1, REPETITIONS + 1)], axis=1)                # images x repetitions x vertices
    place = {key: trials[key].values[columns] for key in ('hemisphere', 'vertex_index', 'vertex')}
    region = _regions(root, place['vertex'])               # the region values, beside the value (no value reads it)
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
    whole = np.isfinite(cube).all(axis=1)                   # images x vertices: every repetition has data
    if own:         # the shared images are only test images
        mean[~whole] = np.nan
        mean = _with_own_images(mean, participant, stimuli, test, root, all_vertices, columns)
        drawn = {}
    else:       # the image part of the error: the ceiling of each fold in each draw, on its complete vertices
        counts = _draw_counts(len(stimuli))
        complete = np.stack([selected & whole[cut].all(axis=0) for cut in cuts[:N_FOLDS]])
        drawn = {'whole': whole, 'complete': complete, 'drawn_ceilings': np.stack([
            _drawn_ceilings(cube[cut][:, :, full], counts[:, cut]) for cut, full in zip(cuts, complete)])}
    return {'stimulus_id': stimuli['stimulus_id'], 'mean': mean, 'test': test, 'cuts': cuts, **drawn,
            'ceiling': xr.concat([_ceilings(cube if own else cube[cut]) for cut in cuts], dim='cut',
                                 coords='different', compat='equals', join='outer'),
            **place, 'index': place['vertex'], 'selected': selected, 'region': region,     # index: the direct path
            'facts': {'n_vertices_selected': int(selected.sum()), 'n_images_fitted': int((~test).sum()),
                      'n_images_scored': int(test.sum()),
                      'n_vertices_without_data_in_a_repetition': int(np.isnan(of_selected).any(axis=(0, 1)).sum()),
                      **({'n_vertices_in_map': len(columns), 'n_vertices_selected_outside_cortex': outside}
                         if all_vertices else {})}}


def _cuts(stimuli) -> list:
    """The test images of each fit of the shared forms (``CUTS``): the 5 folds of the score, then the 5 scene groups."""
    return [stimuli[column].values == number for column in ('fold', 'scene_group') for number in range(1, N_FOLDS + 1)]


def _z_scored(mean, test, whole=None) -> tuple:
    """The target of one fit (step 2) and the vertices with a value on a training image (false: a vertex with no
    response). ``whole`` (images x vertices): where every repetition has data; None: ``mean`` has a test image
    without one of them missing already (own images)."""
    with np.errstate(invalid='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)     # a vertex without data: its mean is NaN
        spread = np.nanstd(mean[~test], axis=0)
        target = (mean - np.nanmean(mean[~test], axis=0)) / np.where(spread > 0, spread, 1)
    with_data = np.isfinite(target[~test]).any(axis=0)
    # A training image without data counts as the mean response (0) in the fit. A test image without one of its
    # repetitions is missing: the r, its count and the ceiling (``_ceilings``) of a vertex read the same images.
    target[~test] = np.nan_to_num(target[~test])
    if whole is not None:
        target[test] = np.where(whole[test], target[test], np.nan)
    return target, with_data


def _fit(response, layers, part) -> tuple:
    """Held-out r per vertex of each fit (cuts x vertices, step 4), each on the products of the layers (``_products``).
    The predictions and the targets of the test images of the folds of the score (each image once; with own images
    the one fit) are kept on ``part`` for ``per_vertex``, with the ``fold`` of each image (0: not scored). The facts
    state what the search chose for the selected vertices (``banded_ridge``), the mean over the folds of the score."""
    mean, cuts = part.pop('mean'), part['cuts']
    scored = np.logical_or.reduce(cuts[:N_FOLDS])
    shape = (int(scored.sum()), mean.shape[1])
    prediction, kept, fold, r = np.full(shape, np.nan, np.float32), np.full(shape, np.nan, np.float32), np.zeros(
        len(scored), dtype=int), []
    chosen, counted, weights = [], [], 0.0
    for index, test in enumerate(cuts):
        target, with_data = _z_scored(mean, test, part.get('whole'))
        if index == len(cuts) - 1:
            del mean                        # with own images the part is not kept: the means are freed before the fit
        held, of_fit = _one_fit(response, target, test, part['selected'], with_data)
        r.append(_pearson_over_rows_with_data(target[test], held))
        if index < N_FOLDS:
            prediction[test[scored]], kept[test[scored]], fold[test] = held, target[test], index + 1
            weights = weights + of_fit.pop('target_band_weights').astype(np.float64)
            counted.append((np.isfinite(target[test]) & np.isfinite(held)).sum(axis=0))     # the rows of the r
            chosen.append(of_fit)
    # Per selected vertex, the weight of each layer (the mean over the folds of the score), in the order of the model's
    # layers (the fit has them in the order of their names); and per fit of the score and vertex, the test images with
    # every repetition, the count of its r (the significance).
    names = np.asarray(layers).astype(str).tolist()
    place = [names.index(layer) for layer in part['response_layers']]
    band_weights = np.mean([of_fit['band_weights'] for of_fit in chosen], axis=0)
    part.update(prediction=prediction, target=kept, fold=fold,
                band_weights=(weights / len(chosen)).astype(np.float32)[place],
                band_layer=np.asarray(part['response_layers']).astype(str),
                n_images_with_data=np.array(counted, dtype=np.int16))
    return np.stack(r), {
        **{end: float(np.mean([of_fit[end] for of_fit in chosen])) for end in ('penalty_at_lowest', 'penalty_at_highest')},
        'band_weights': {names[index]: float(band_weights[index]) for index in place}}


def _one_fit(products, target, test, selected, with_data) -> tuple:
    """``(predictions, chosen)``: the predictions of the test images by one banded ridge on the training images
    (``banded_ridge``): one band per layer (``products``: images x layers x images), each scaled to the same total
    variance on the training images; the band weights and the penalty chosen per vertex on inner folds of training
    images. ``chosen``: what the search chose for the selected vertices."""
    train = ~test
    held = np.full((int(test.sum()), target.shape[1]), np.nan, dtype=target.dtype)
    fitted = selected
    if selected.all():
        held[:], chosen = banded_ridge(products, target[train], train, test, alphas=ALPHA_GRID, target_weights=True)
    else:       # a map of the cortex surface: the other vertices are fitted the same way, after the selected ones
        target = target[train]          # a selection of columns is copied in row order, as the fit above reads it
        held[:, selected], chosen = banded_ridge(products, np.ascontiguousarray(target[:, selected]), train, test,
                                                 alphas=ALPHA_GRID, target_weights=True)
        # A vertex with no response is not fitted: its prediction stays missing. In blocks, to bound the memory.
        other = np.flatnonzero(~selected & with_data)
        for first in range(0, len(other), MAP_BLOCK):
            block = other[first:first + MAP_BLOCK]
            held[:, block] = banded_ridge(products, np.ascontiguousarray(target[:, block]), train, test,
                                          alphas=ALPHA_GRID)[0]
        fitted = selected | with_data
    if not np.isfinite(held[:, fitted]).all():      # a prediction without a value is a fault of the run, not data
        raise ValueError('the fit gave a prediction that is not a number: the response of the subject or the fit '
                         'is not usable.')
    return held, chosen


def _direct(prediction, part) -> tuple:
    """The r of each vertex in each fit (cuts x vertices) of a direct prediction (images x vertices, no fit): on the
    test images of each cut, against the target of ``_fit`` (``_z_scored``). It keeps on ``part`` what ``_fit`` keeps,
    without band weights, and the facts lose ``n_images_fitted`` (a part of this run, not the kept one). ``test`` is
    removed, so the null of the class permutes every image: each one is a test image of a fold, and nothing is
    fitted."""
    prediction = np.asarray(prediction)
    if prediction.dtype.kind != 'f' or not np.isfinite(prediction).all():
        raise ValueError('the direct prediction holds a value that is not a number: the response of the subject is '
                         'not usable.')
    mean, cuts = part['mean'], part['cuts']     # the mean is kept: the null runs the step again on a copy
    scored = np.logical_or.reduce(cuts[:N_FOLDS])
    shape = (int(scored.sum()), mean.shape[1])
    kept, target_kept, fold, r, counted = np.full(shape, np.nan, np.float32), np.full(shape, np.nan, np.float32), \
        np.zeros(len(scored), dtype=int), [], []
    for index, test in enumerate(cuts):
        target = _z_scored(mean, test, part['whole'])[0][test]
        r.append(_pearson_over_rows_with_data(target, prediction[test]))
        if index < N_FOLDS:
            kept[test[scored]], target_kept[test[scored]], fold[test] = prediction[test], target, index + 1
            counted.append(np.isfinite(target).sum(axis=0))         # the rows of the r
    part.pop('test', None)
    part.update(prediction=kept, target=target_kept, fold=fold, n_images_with_data=np.array(counted, dtype=np.int16),
                direct=True, facts={key: value for key, value in part['facts'].items() if key != 'n_images_fitted'})
    return np.stack(r), {}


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
    value, median_r, ceiling = (float(np.mean([float(fold[index]) for fold in folds])) for index in range(3))
    part['significant'] = _significant(r[:N_FOLDS], part['n_images_with_data'], part['selected'])
    part['regions'] = _region_values(benchmark, r[:N_FOLDS], part['ceiling'][:N_FOLDS], part)
    return value, median_r, restated(part['ceiling'][0, 0], ceiling), {**part['regions'], **_significance(part),
        'ceiling': ceiling, 'fold_values': part['values'][:N_FOLDS], 'fold_median_r': [fold[1] for fold in folds],
        'fold_ceilings': [float(fold[2]) for fold in folds],
        'median_of_vertex_values': float(np.mean([fold[3]['median_of_vertex_values'] for fold in folds])),
        **{key: [fold[3][key] for fold in folds] for key in ('n_vertices_scored', 'n_vertices_with_own_ceiling')},
        'scene_group_values': part['values'][N_FOLDS:]}


def _region_values(benchmark, r, ceilings, part) -> dict:
    """The value of the selected vertices of each region (``REGIONS``): the mean over the fits ``r`` of
    ``_value_of_one_fit``, the function of the value; the mean of its median r (the raw value, before the square and
    the ceiling); their count; and the reason of a region with no value. Empty when the packaged file has no region
    (``_regions``)."""
    if part['region'] is None:
        return {}
    values, median_r, counts, notes = {}, {}, {}, {}
    for name in REGIONS:
        inside = part['selected'] & (part['region'] == name)
        counts[name] = int(inside.sum())
        try:
            of_fits = [_value_of_one_fit(benchmark, r_of_fit, ceiling, inside)
                       for r_of_fit, ceiling in zip(r, ceilings)]
            values[name], median_r[name] = (float(np.mean([fit[index] for fit in of_fits])) for index in (0, 1))
        except ValueError as refused:       # no vertex, or no ceiling above 0, in this region
            values[name], median_r[name], notes[name] = float('nan'), float('nan'), f'no value: {refused}'
            continue
        if counts[name] < FEW_REGION_VERTICES:
            notes[name] = (f'{counts[name]} selected vertices, fewer than {FEW_REGION_VERTICES}: the value is stated; '
                           'its median is of few vertices')
    stated = {'region_values': values, 'region_median_r': median_r, 'n_vertices_by_region': counts}
    if 'significant' in part:
        found = {name: int((part['significant'] & (part['region'] == name)).sum()) for name in REGIONS}
        stated.update(n_vertices_significant_by_region=found, region_share_significant={
            name: found[name] / counts[name] if counts[name] else float('nan') for name in REGIONS})
    if 'band_weights' in part:      # a fitted part only: a direct part has none, nor a stored record of an earlier run
        of_selected = part['region'][part['selected']]
        stated['region_band_weights'] = {name: dict(zip(part['band_layer'].tolist(), (
            part['band_weights'][:, of_selected == name].mean(axis=1, dtype=np.float64).tolist()
            if counts[name] else [float('nan')] * len(part['band_layer'])))) for name in REGIONS}
    return {**stated, **({'region_notes': notes} if notes else {})}


def _over_participants(regions: list) -> dict:
    """The region values of the score from those of the participants (``_region_values``): the mean of the values, of
    the median r and of the band weights of each layer (NaN when a participant has none) and the sum of the counts."""
    mean = lambda values: float(np.mean(values))
    profile = {'region_band_weights': {name: {layer: mean([of['region_band_weights'][name][layer] for of in regions])
                                              for layer in regions[0]['region_band_weights'][name]}
                                       for name in REGIONS}} if 'region_band_weights' in regions[0] else {}
    return {**{key: {name: mean([of[key][name] for of in regions]) for name in REGIONS}
               for key in ('region_values', 'region_median_r', 'region_share_significant') if key in regions[0]},
            **profile,
            **{key: {name: sum(of[key][name] for of in regions) for name in REGIONS}
               for key in ('n_vertices_by_region', 'n_vertices_significant_by_region') if key in regions[0]}}


def _significance(part) -> dict:
    """The count and the share of the selected vertices whose held-out r is significant (``_significant``)."""
    found = int(part['significant'].sum())
    return {'n_vertices_significant': found, 'share_significant': found / int(part['selected'].sum())}


def _significant(r, n_images, selected) -> np.ndarray:
    """Per vertex: whether its held-out r is above 0 (module docstring), from the r (fits x vertices) and the test
    images with every repetition of each fit; a selected vertex without an r, or with 3 test images or fewer, in a fit
    has p = 1; Benjamini-Hochberg over the selected vertices (false for the others)."""
    from scipy.stats import norm
    with np.errstate(invalid='ignore', divide='ignore'):
        z = np.arctanh(np.asarray(r, dtype=np.float64)) * np.sqrt(np.where(n_images > 3, n_images - 3, np.nan))
        p = norm.sf(z.sum(axis=0) / np.sqrt(len(z)))
    p = np.where(np.isfinite(p), p, 1.0)[selected]
    ordered = np.sort(p)
    below = np.flatnonzero(ordered <= FALSE_DISCOVERY_RATE * np.arange(1, len(p) + 1) / len(p))
    significant = np.zeros(len(selected), dtype=bool)
    significant[np.flatnonzero(selected)] = p <= ordered[below[-1]] if len(below) else False
    return significant


def _value_of_one_fit(benchmark, r, ceilings, selected) -> tuple:
    """(median over the vertices of r) squared, with its sign, over the ceiling (steps 5 and 6). The two
    medians are over the same vertices: those with an r and a reliability."""
    statement, ceilings = ceilings[0], np.asarray(ceilings)
    kept = np.isfinite(r) & np.isfinite(ceilings) & selected
    if not kept.any():
        raise ValueError('no vertex has both an r and a reliability: nothing to score.')
    score = voxel_score(benchmark, np.where(kept, r, np.nan))           # the median r and the counts
    median_r, ceiling = float(score.attrs['raw']), float(np.median(ceilings[kept]))
    if not ceiling > 0:
        raise ValueError(f'the median reliability of the test repetitions is {ceiling}: no ceiling to divide by.')
    # The other order, stated beside the value: each vertex normalized by its own reliability, then
    # the median. The ceiling of one vertex comes from the test images only and has more noise than the median
    # ceiling; a vertex with a reliability of 0 has no such value, which takes the least reliable
    # vertices out of the median; and a median of ratios is not the ratio of the medians, with or without noise.
    own = kept & (ceilings > 0)
    with np.errstate(invalid='ignore', divide='ignore'):
        of_vertex = np.sign(r[own]) * r[own] ** 2 / ceilings[own]
    return float(np.sign(median_r)) * median_r ** 2 / ceiling, median_r, restated(statement, ceiling), {
        'ceiling': ceiling, 'n_vertices_scored': score.attrs['n_voxels_scored'],
        'median_of_vertex_values': float(np.median(of_vertex)) if own.any() else float('nan'),
        'n_vertices_with_own_ceiling': int(own.sum())}


# The rule of the value (steps 5 and 6) on unit_scores: in each fold of the score, the median r and the median
# reliability over the vertices that count, sign(m) m^2 / C in Python floats; the mean over the folds; the
# mean over the participants.
UNIT_RULE = {'unit_value': 'median', 'ceiling': 'median of the counted units',
             'normalization': 'sign(m) * pow(m, 2) / C'}


def _units(r, part, *, folds: tuple) -> dict:
    """The rows of a participant in ``unit_scores``: the r and the reliability of each vertex in each fold of
    the score (the 5 folds of the shared forms, not the scene groups; the one fit of the form with own images), and
    the vertices that count in it (``_value_of_one_fit``: an r, a reliability and selected)."""
    folds = folds[:len(r)]                              # a form with fewer fits (a test of one cut) has fewer folds
    r, ceiling = r[:len(folds)], np.asarray(part['ceiling'][:len(folds)])
    return dict(r=r, ceiling=ceiling, counted=np.isfinite(r) & np.isfinite(ceiling) & part['selected'], fold=folds,
                space='fsaverage', index=part['vertex'], hemisphere=part['hemisphere'],
                **({} if part['region'] is None else {'region': part['region']}))


def _per_vertex(part, r) -> dict:
    """The values of each vertex. With more than one fit (the shared forms) ``r`` and ``ceiling`` have one row per
    fit, named by ``cut``, and the images are every image, each with its ``fold``; with one fit (own images) they
    are the arrays of that fit and its test images."""
    several, scored = len(r) > 1, part['fold'] > 0
    return {'vertex': part['vertex'], 'hemisphere': part['hemisphere'],
            'vertex_index': part['vertex_index'],      # the vertex of its fsaverage hemisphere
            'r': r if several else r[0], 'ceiling': np.asarray(part['ceiling'] if several else part['ceiling'][0]),
            'selected': part['selected'],
            'n_images_with_data': part['n_images_with_data'] if several else part['n_images_with_data'][0],
            # layers x selected vertices (the vertices of `selected`), and the layer of each row; none for a direct score
            **({'band_weights': part['band_weights'], 'band_layer': part['band_layer']} if 'band_weights' in part
               else {}),
            'stimulus_id': np.asarray(part['stimulus_id']).astype(str)[scored],   # rows of the next two
            'prediction': part['prediction'],                  # images x vertices
            'target': part['target'],
            **({'cut': np.array(CUTS), 'fold': part['fold'][scored]} if several else {})}


def _stated(layers, fitted, *, n_images: int = 515, all_vertices: bool = False) -> dict:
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
                  'images (folds.csv of the data plugin); band weights and penalties on 5 inner folds of training '
                  'images',
            subset='a part of the data set: the 1,000 shared images, none of the images of one participant only; '
                   f'{len(fitted)} of the 8 participants')
    if all_vertices:
        stated['surface_map'] = SURFACE_MAP
    stated.update(significance=STATED_SIGNIFICANCE, share_significant=float(np.mean(
        [_significance(part)['share_significant'] for part, _ in fitted.values()])))
    regions = [part['regions'] for part, _ in fitted.values()]
    if all(regions):
        stated.update(regions=STATED_REGIONS, **_over_participants(regions))
    else:
        stated['regions'] = ('no region values: the packaged vertices.npz lacks an atlas of regions.csv (packaged '
                             'before the atlas labels); package the data again for them')
    stated.update(banded_ridge_stated(ALPHA_GRID))
    return dict(ceiling_aggregation='median_over_vertices', per_vertex=per_vertex, layers=layers, **stated)


def _stated_fsaverage5(layers, fitted) -> dict:
    """``_stated`` of the parent with the vertices of the variant. A direct score states no fit: its split, target,
    error, scene groups and regions are those of a prediction scored on held-out rows (``STATED_DIRECT``), and the
    statements of a fit or a penalty choice are left out."""
    stated = dict(_stated(layers, fitted), **STATED_FSAVERAGE5)
    if any(part.get('direct') for part, _ in fitted.values()):
        for key in (*banded_ridge_stated(ALPHA_GRID), *NOT_STATED_DIRECT):
            del stated[key]
        # Without the atlas labels there are no region values: the absent-atlas sentence of _stated stays, and the
        # significance names no region count.
        with_regions = 'region_values' in stated
        stated.update({key: sentence for key, sentence in STATED_DIRECT.items() if key != 'regions' or with_regions})
        if not with_regions:
            stated['significance'] = STATED_SIGNIFICANCE_WITHOUT_REGIONS
    return stated


def _shown(subject) -> tuple:
    """The form of the images for ``subject`` (``VoxelBenchmark`` ``form``, Contract Rule 5.9): the image itself for a
    subject that takes images; for one that takes clips only, a still clip of each image (``_clips``)."""
    from brainscore.presentation import takes_images
    if takes_images(subject):
        return (lambda stimuli: stimuli), ['vision:image'], None
    return _clips, ['vision:video'], dict(CLIP)


def _clips(stimuli):
    """The stimulus set with a still clip of each image (``video_path``) in place of the image; the identifier names
    the clips. The clips are written once per process into a temporary folder (``_clip_folder``)."""
    from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet
    folder = _clip_folder()
    paths = [str(_still_clip(Path(image), folder)) for image in stimuli['image_path']]
    shown = StimulusSet(pd.DataFrame(stimuli).drop(columns='image_path').assign(video_path=paths))
    shown.identifier = f"{stimuli.identifier}-still-clips-{CLIP['duration_s']:g}s"
    shown.stimulus_paths = dict(zip(shown['stimulus_id'], paths))
    return shown


def _clip_folder() -> Path:
    """The temporary folder of the clips, made at first use and removed when the process ends: never a data folder."""
    if not _CLIP_FOLDER:
        folder = Path(tempfile.mkdtemp(prefix='allen2022-still-clips-'))
        atexit.register(shutil.rmtree, folder, ignore_errors=True)
        _CLIP_FOLDER.append(folder)
    return _CLIP_FOLDER[0]


def _still_clip(image: Path, folder: Path) -> Path:
    """The still clip of ``image`` in ``folder`` (``CLIP``): written once, named by the image's path."""
    import cv2
    clip = folder / f'{hashlib.sha1(str(image.resolve()).encode()).hexdigest()[:20]}.mkv'
    if clip.exists():
        return clip
    picture = cv2.imread(str(image), cv2.IMREAD_COLOR)
    if picture is None:
        raise ValueError(f'the image {image} cannot be read: no clip can be made of it')
    height, width = picture.shape[:2]
    picture = cv2.copyMakeBorder(picture, 0, height % 2, 0, width % 2, cv2.BORDER_REPLICATE)     # even sizes only
    written = clip.with_suffix('.part.mkv')
    writer = cv2.VideoWriter(str(written), cv2.VideoWriter_fourcc(*'FFV1'), CLIP['fps'],
                             (picture.shape[1], picture.shape[0]))
    if not writer.isOpened():
        raise RuntimeError('OpenCV cannot write an FFV1 clip here: install an opencv-python build with FFmpeg')
    for _ in range(CLIP['frames']):
        writer.write(picture)
    writer.release()
    os.replace(written, clip)
    return clip


def _products(stimuli, parts) -> tuple:
    """The shared forms' ``consume``: the products of the rows of each layer (``layer_products``), each layer centred
    on the training images of the first fit; one product serves every fit, since the fit centres each product on its
    own training rows."""
    return layer_products(len(stimuli), centre=~_cuts(stimuli)[0])


def _products_in_blocks(part) -> tuple:
    """``_products`` for each participant's own images (``consume(part)``), each layer multiplied in blocks of
    ``COLUMN_BLOCK`` units (the run holds one layer in float32 and one block in float64, not the layer in float64)
    and the products kept in float32 (``OWN_IMAGES_KERNELS``). The sums run in another order than in ``_products``:
    the values agree to rounding."""
    return layer_products(len(part['cuts'][0]), centre=~part['cuts'][0], block=COLUMN_BLOCK, dtype=np.float32)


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


def _drawn_ceilings(by_repetition: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """The median reliability of complete vertices (images x repetitions x vertices) in each bootstrap draw: the
    rows of the draw are the images, each as often as ``counts`` (draws x images) says."""
    images = np.arange(len(by_repetition))
    return np.array([np.median(across_trial_variance(by_repetition[np.repeat(images, count.astype(int))],
                                                     trials_are='repetition')) for count in counts])


def _ceilings(by_repetition: np.ndarray):
    """Per vertex, the reliability of the mean of the repetitions over the images (images x repetitions x
    vertices): ``across_trial_variance``. A vertex without data in a repetition of some images takes the images on
    which it has every repetition; NaN for a vertex with fewer than three of them."""
    whole = np.isfinite(by_repetition).all(axis=1)                      # images x vertices
    if whole.all():
        return across_trial_variance(by_repetition, trials_are='repetition')
    ceilings = across_trial_variance(np.nan_to_num(by_repetition), trials_are='repetition')
    lacking = np.flatnonzero(~whole.all(axis=0))
    patterns, of_vertex = np.unique(np.packbits(whole[:, lacking], axis=0), axis=1, return_inverse=True)
    for index in range(patterns.shape[1]):                              # the vertices that lack the same images
        vertices = lacking[of_vertex.ravel() == index]
        images = whole[:, vertices[0]]
        ceilings[vertices] = across_trial_variance(
            by_repetition[images][:, :, vertices], trials_are='repetition').values if images.sum() > 2 else np.nan
    return ceilings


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

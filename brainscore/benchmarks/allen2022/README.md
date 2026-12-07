# Natural Scenes Dataset fMRI benchmark on the whole cortex (Allen et al. 2022)

Registered identifiers, version 1: `Allen2022-fMRI-nsd-cortex-shared515` (8 participants, the 515 shared
images), `Allen2022-fMRI-nsd-cortex-shared1000` (participants 1, 2, 5 and 7, the 1,000 shared images) and
`Allen2022-fMRI-nsd-cortex-full` (participants 1, 2, 5 and 7, the fit on each one's own images). The name says
what the model is fitted on.

Eight participants saw natural scene images while they were scanned with 7T fMRI (Allen et al. 2022,
Nature Neuroscience 25:116-126). The benchmark compares the model's response with the responses of
every cortex vertex that has a reliable response, inside and outside the regions V1, V2, V4 and IT.

## What it asks

- Input: each image on `vision:image` (8.4 degrees of visual angle in the scanner).
- Output: `neural:cortex`. A model takes part when its `region_layer_map` names its layers for
  `cortex` (as many as it wants); without them, the pair is not applicable and nothing runs.
- Trial memory: `none`.

## Data

- The responses: `package_data('allen2022-nsd', part='subj01')` (to `subj08`), see
  `brainscore/data/allen2022/README.md`. Brain-Score hosts no response file.
- The images: the hosted stimulus sets of the brainscore_vision Allen2022 benchmarks.

## The score

The images, the split, the vertex rule and the steps of the target are those of the brainscore_vision
Allen2022 surface benchmarks. Per participant: the 515 shared images that all 8 participants saw three
times, in 5 folds of 103 images. Fold 1 is the split of brainscore_vision (412 for the fit, 103 for the
score); folds 2 to 5 are a fixed cut of its fit images (`folds.csv` of the data plugin). Each fold is
scored by a fit on the other four. The target is the mean of the repetitions; the vertices with a
released NSD noise ceiling above 30 percent; one ridge on the model's whole response for `cortex`, each
layer scaled to the same total variance on the training images, no layer reduced, one penalty for all
vertices; Pearson r per vertex on the test images of the fold. The model runs once for all folds. The
value of a fold is the squared median r over the vertices, with the sign of the median, divided by the
ceiling; the value of a participant is the mean of its 5 fold values. The ceiling is the internal consistency of the same test images for the mean of
three repetitions: per vertex, the mean of the Pearson r between each pair of repetitions, then the
Spearman-Brown step for the count of repetitions; then the median over the vertices. It is a reliability
(a share of variance), so the squared r is divided by it, as in brainscore_vision. A vertex whose internal
consistency is 0 stays in both medians; the other unified voxel benchmarks (`voxel_score`) leave a voxel with a
reliability at or below 0 out of both. A test image without
data is left out of the r of that vertex. The benchmark value is the mean over the participants.

The score states each participant's value, raw median r, ceiling and counts, the value of each fold
(`fold_values`), the value of fold 1 alone under its own name (`value_on_the_brainscore_vision_split`,
comparable with brainscore_vision), and `error`, the square root of the sum of the squares of two parts:
`error_participants`, the standard error over the participants, and `error_images`, the standard deviation
of the value over 100 fixed bootstrap draws of the test images (each fit kept as it is). `per_vertex` holds
the r and c of each scored vertex for each fit, with its place on the surface, and the out-of-fold prediction
of every image.

Beside the score, `value_with_scene_groups_held_out` is the mean of 5 fits, each scored on one group of
similar scenes and fitted on the other four groups (`scene_group`: k-means on the COCO supercategories of
each image). It is not the score: read no difference between models from it. It states how much of a
value needs score images like the fit images. On the 515 images it carries the difference between
models only weakly.

## Not the same as the region benchmarks

The brainscore_vision benchmarks `Allen2022_fmri_surface.<region>-ridge` fit one layer to one region
with one penalty. This benchmark fits the model's layers for `cortex` to all reliable vertices of the
cortex. Three points differ on purpose, because each is more exact: brainscore_vision applies the
Spearman-Brown step for two equal halves to one repetition against the mean of two (a ceiling 2 to 5
percent too low), squares a negative median r into a positive score, and scores a missing response as 0.

The benchmark uses a part of the data set: 515 of the 1,000 shared images, and none of the images that
only one participant saw.

## The form with the 1,000 shared images

`Allen2022-fMRI-nsd-cortex-shared1000` has the same steps on the 1,000 shared images (5 folds of 200, each
fitted on 800) of participants 1, 2, 5 and 7, who saw each of them three times. The images and fold 1 are
those of the brainscore_vision `Allen2022_fmri_surface_4subj` benchmarks.

## The full form: each participant's own images

`Allen2022-fMRI-nsd-cortex-full` is reserved by the owner for gated scoring; the code has no mark for that yet
(no gate is built), so it is registered as the other forms are. It fits on the about 9,000 images
that only one participant saw and scores on the 1,000 shared images, for participants 1, 2, 5 and 7, with the
same target, vertex rule, ceiling and value, and one fit (no folds). The images come from the NSD image file
(`package_data('allen2022-nsd-images', part='subj01')`). The response of about 10,000 images is asked in parts
of as many layers as the host memory holds, and each layer is multiplied in blocks: the values agree with a
whole response to rounding. Each participant's per-vertex values are in `per_participant`.

## A map of the cortex surface

`Allen2022Cortex(..., all_vertices=True)` keeps a prediction, an r and a ceiling in `per_vertex` for every surface
vertex in a cortex area (an HCP_MMP1 label above 0 in `vertices.npz` of the packaged data; the medial wall is left
out) and for every vertex of the score, with `selected` true for the vertices of the score. A selected vertex with
the label 0 stays in the score; each participant states `n_vertices_in_map` and
`n_vertices_selected_outside_cortex`. The value does not change. A vertex that is
not selected is fitted with the penalty chosen on the selected ones, which can lower its r; read its r, not a
normalized value. A vertex with no response has no prediction.

## Scaled forms, for comparison

The standard form applies no scale to the units: the unit values are the model's own, and a model that wants a scale
applies it in its own extractor. The scaled forms are for comparison only: `unit_scale=True` (each unit at mean 0 and
standard deviation 1 on the training images of each fit, the same numbers applied to the test images; a unit constant on
the training images is 0), `unit_scale=f` with `f` between 0 and 1 (the same, and no unit gets more than `1/f` times the
gain of the median unit of its layer: the median of the units that are not constant, on the training images of the fit)
and `unit_scale='range'` (the same, and each scaled value of a test image is limited to the range of its unit on the
training images of the fit). Each layer is then scaled to the same total variance, as in the standard form. With
`unit_scale=True`, one fold of four models on the 515 images broke (measured on 2026-12-06); the two limits removed
those breaks. Each score states its form in `fit` and in the attribute `unit_scale` (False, True, `f` or `'range'`). A
scale takes one product of each layer per fit, so the band takes longer.

Beside the value, each participant states `median_of_vertex_values`: each selected vertex normalized by its
own internal consistency, then the median. It has more noise than the value.

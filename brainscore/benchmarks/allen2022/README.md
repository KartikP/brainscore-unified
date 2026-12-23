# Natural Scenes Dataset fMRI benchmark on the whole cortex (Allen et al. 2022)

Registered identifiers, version 1: `Allen2022-fMRI-nsd-cortex-shared515` (8 participants, the 515 shared
images), `Allen2022-fMRI-nsd-cortex-shared1000` (participants 1, 2, 5 and 7, the 1,000 shared images) and
`Allen2022-fMRI-nsd-cortex-full` (participants 1, 2, 5 and 7, the fit on each one's own images). The name says
what the model is fitted on. `Allen2022-fMRI-nsd-cortex-shared515-fsaverage5` is `-shared515` on the vertices of
fsaverage5, also for a model that predicts the vertices itself (see "The fsaverage5 variant").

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
released NSD noise ceiling above 30 percent; a banded ridge (the himalaya package, random search) on the
model's layers for `cortex`, one band per layer, each layer scaled to the same total variance on the training
images, no layer reduced (each band is the image-by-image product of its layer), the band weights and the penalty
chosen per vertex on 5 inner folds of the training images (100 draws of band weights, seed 0); Pearson r per
vertex on the test images of the fold. The model runs once for all folds. The
value of a fold is the squared median r over the vertices, with the sign of the median, divided by the
ceiling; the value of a participant is the mean of its 5 fold values. The ceiling is the reliability of the
mean of the three repetitions of the same test images, per vertex, from the variance across the repetitions
(`across_trial_variance`); then the median over the vertices. It is a reliability
(a share of variance), so the squared r is divided by it, as in brainscore_vision. A vertex whose reliability
is 0 stays in both medians. Limit: the released NSD noise ceiling that selects the vertices comes from every image of
the participant, so the scored images (5 to 10 percent of them) are in it. A test image without
data in one of its repetitions is left out of the r and the ceiling of that vertex. The benchmark value is the mean over the participants.

The score states each participant's value, raw median r, ceiling and counts, the value of each fold
(`fold_values`), the value of fold 1 alone under its own name (`value_on_the_brainscore_vision_split`,
comparable with brainscore_vision), and `error`, the square root of the sum of the squares of two parts:
`error_participants`, the standard error over the participants, and `error_images`, the standard deviation
of the value over 100 fixed bootstrap draws of the test images (each fit kept as it is). `per_vertex` holds
the r and c of each scored vertex for each fit, with its place on the surface, and the out-of-fold prediction
of every image. `unit_scores` holds the r, the ceiling and whether it counts of each vertex in each of the 5
folds of the score, with the rule in `unit_rule`: `region_score(score)` gives the value, and
`region_score(score, {'region': 'V1'})` the value of the vertices of one region. The score also states the himalaya version, the backend (`numpy` in float64, or `torch_cuda` in
float32 with a GPU: their values differ by rounding), the search and its limits (`fit_limits`): the band weights and
the penalty of one vertex are not stable at 100 draws, so read a per-vertex map as the result of one search. Each
participant states what the search chose (`fit_choice`): the share of vertices whose penalty is the lowest or the
highest of the list (`penalty_at_lowest`, `penalty_at_highest`) and the mean weight of each layer (`band_weights`).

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

`Allen2022-fMRI-nsd-cortex-full` is registered as the other forms are. It fits on the about 9,000 images
that only one participant saw and scores on the 1,000 shared images, for participants 1, 2, 5 and 7, with the
same target, vertex rule, ceiling and value, and one fit (no folds). The images come from the NSD image file
(`package_data('allen2022-nsd-images', part='subj01')`). The response of about 10,000 images is asked in parts
of as many layers as the host memory holds, and each layer is multiplied in blocks: the values agree with a
whole response to rounding. The products of the about 10,000 images are kept in float32. Each participant's per-vertex values are in `per_participant`.

## The fsaverage5 variant

`Allen2022-fMRI-nsd-cortex-shared515-fsaverage5` is `Allen2022-fMRI-nsd-cortex-shared515` on the 20,484 vertices of
fsaverage5. Vertex i of an fsaverage5 hemisphere is vertex i of the fsaverage hemisphere, so these are the first 10,242
vertices of each hemisphere. Of them, those with a noise ceiling above 30 percent count, as in the parent. The images,
the folds, the target, the fit, the ceiling and the value are those of the parent: a fitted model gives each of these
vertices the same r as on the parent. `unit_scores` keeps the fsaverage numbers of the vertices.

- A model that predicts the vertices of fsaverage5 (or fsaverage) itself, such as `tribe-v2`, is not fitted: the r of
  a vertex is that of its prediction on the test images of each fold. The score states `neural_response` and no fit.
  On the three other forms such a model is not applicable.
- A model that takes images sees the image. A model that takes clips only (`vision:video`) sees each image as a still
  clip of 3 s, the time that NSD showed each image (3 s on, 1 s off; Allen et al. 2022). A still clip has no motion,
  so the frame rate (30 frames per second, stated) only sets the count of equal frames. The clips are lossless, written
  once for each run into a temporary folder, never into a data folder. The score states the adaptation
  (`input_adaptation`). The three other forms show images only.

## A map of the cortex surface

`Allen2022Cortex(..., all_vertices=True)` keeps a prediction, an r and a ceiling in `per_vertex` for every surface
vertex in a cortex area (an HCP_MMP1 label above 0 in `vertices.npz` of the packaged data; the medial wall is left
out) and for every vertex of the score, with `selected` true for the vertices of the score. A selected vertex with
the label 0 stays in the score; each participant states `n_vertices_in_map` and
`n_vertices_selected_outside_cortex`. The value does not change. A vertex that is
not selected is fitted as a selected one, with its own band weights and penalty; its ceiling is near 0, so read its
r, not a normalized value. A vertex with no response has no prediction.

## No unit scale

The benchmark applies no scale to the units: the unit values are the model's own, and a model that
wants a scale applies it in its own extractor. Each layer as a whole is scaled to the same total variance on the
training images of each fit.

Beside the value, each participant states `median_of_vertex_values`: each selected vertex normalized by its
own reliability, then the median. It has more noise than the value.

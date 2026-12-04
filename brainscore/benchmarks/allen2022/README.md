# Natural Scenes Dataset fMRI benchmark on the whole cortex (Allen et al. 2022)

Registered identifier, version 1: `Allen2022-fMRI-nsd-cortex`.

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
times, 412 for the fit and 103 for the score; the target is the mean of the repetitions; the vertices
with a released NSD noise ceiling above 30 percent; one ridge on the model's whole response for
`cortex`, each layer scaled to the same total variance on the training images, no layer reduced, one
penalty for all vertices, one fit on the training images; Pearson r per vertex on the test images. The score of a participant is the squared median r over the vertices, with the sign of the median,
divided by the ceiling. The ceiling is the internal consistency of the same test images for the mean of
three repetitions: per vertex, the mean of the Pearson r between each pair of repetitions, then the
Spearman-Brown step for the count of repetitions; then the median over the vertices. It is a reliability
(a share of variance), so the squared r is divided by it, as in brainscore_vision. A vertex whose internal
consistency is 0 stays in both medians; the other unified voxel benchmarks (`voxel_score`) leave a voxel with a
reliability at or below 0 out of both. A test image without
data is left out of the r of that vertex. The benchmark value is the mean over the participants.

The score states each participant's value, raw median r, ceiling and counts, and `per_vertex` holds
the r and c of each scored vertex with its place on the surface.

## Not the same as the region benchmarks

The brainscore_vision benchmarks `Allen2022_fmri_surface.<region>-ridge` fit one layer to one region
with one penalty. This benchmark fits the model's layers for `cortex` to all reliable vertices of the
cortex. Three points differ on purpose, because each is more exact: brainscore_vision applies the
Spearman-Brown step for two equal halves to one repetition against the mean of two (a ceiling 2 to 5
percent too low), squares a negative median r into a positive score, and scores a missing response as 0.

The benchmark uses a part of the data set: 515 of the 1,000 shared images, and none of the images that
only one participant saw.

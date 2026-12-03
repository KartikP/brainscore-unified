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
penalty for all vertices, one fit on the training images; Pearson r per vertex on the test images. The score of a participant is the median over the vertices of r / c.
c is the square root of the internal consistency of the vertex over the same test images: each repetition
against the mean of the other two, Pearson r, Spearman-Brown corrected, the mean of the three splits (the
ceiling of the brainscore_vision Allen2022 benchmarks, per vertex). The benchmark value is the mean over the participants.

The score states each participant's value, raw median r, median c and counts, and `per_vertex` holds
the r and c of each scored vertex with its place on the surface.

## Not the same as the region benchmarks

The brainscore_vision benchmarks `Allen2022_fmri_surface.<region>-ridge` fit one layer to one region
with one penalty and divide the squared median r by one internal-consistency value for the region. This
benchmark fits the model's layers for `cortex` to all reliable vertices and divides the r of each vertex by
the square root of its own internal consistency.

The benchmark uses a part of the data set: 515 of the 1,000 shared images, and none of the images that
only one participant saw.

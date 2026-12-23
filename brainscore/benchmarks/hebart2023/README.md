# THINGS-fMRI whole-brain benchmark (Hebart et al. 2023)

Registered identifier, version 1: `Hebart2023-fMRI-things-cortex`.

Three participants saw 8,740 THINGS images of 720 concepts in 12 fMRI sessions (Hebart et al. 2023, eLife
12:e82580): 8,640 images once each and 100 test images once in each session. The benchmark predicts the response of
every voxel of each participant's brain mask from the model's layers.

## What it asks

- Input: each image on `vision:image` (10 degrees of visual angle in the scanner).
- Output: `neural:cortex`. A model takes part when its `region_layer_map` has a `cortex` line; each layer it names is
  one band of the fit. Without the line, the pair is not applicable and nothing runs.
- Trial memory: `none`.

## Data

- The responses: `package_data('hebart2023-things-fmri', part='sub-01')` (and `sub-02`, `sub-03`), from the public
  OpenNeuro release (CC0); see `brainscore/data/hebart2023/README.md`.
- The images: the THINGS images at the `things-images` place (`python -m brainscore.data package things-images
  --accept-licence`, academic terms). No image is in the package, the score or a document.

## The score

For each participant:

1. Rows: the 8,640 images shown once are the fit rows; the 100 test images are scored
   (12 trials each, one in each session). No test image is a fit row. The sessions are cut in two fixed halves, the odd
   and the even ones; the target of a half is the mean of its 6 trials of each test image.
2. Target: every brain-mask voxel (sub-01: 211,339; sub-02: 226,950; sub-03: 189,164), z-scored with the mean and
   standard deviation of its fit rows. A voxel with a value that is not a number, or constant over the fit rows, is
   not fitted (r NaN; `n_voxels_not_fitted`).
3. Fit: the banded ridge of the whole-brain benchmarks (himalaya, random search): one band for each layer, the band
   weights and the penalty chosen per voxel on 5 inner folds of the fit rows grouped by concept (100 draws, seed 0).
   The voxels are fitted in blocks of 131,072 in `voxel_id` order, one search for each block. The value is defined
   with this block size: in float32 another block size rounds differently, so the r of a voxel can differ in its last
   digits. On made-up data on a CPU (200 cases, blocks of 14 against one call) the chosen penalty and band weights
   were the same for every voxel; r differed by at most 7e-5 (median 6e-8), the largest at a small penalty (0.003);
   in float64 by 1e-15. The difference on a GPU at full size is not measured. One prediction of the 100 test
   images; Pearson r per voxel with the target of each half.
4. Ceiling: in each half, per voxel, the reliability of the mean of its 6 trials, from the variance across them
   (`across_trial_variance`).
5. Counted: a voxel counts in a half when its reliability in the other half is strictly above 10 percent and its r is
   finite. No trial both selects a voxel and scores it.
6. Value: in each half `sign(m) * m * m / C`, m the median r and C the median ceiling of that half over the counted
   voxels (`voxel_score`); the value of a participant is the mean of its two halves, from one fit.

The benchmark value is the mean over the participants. `per_participant` holds each participant's value, median r,
median ceiling, the value of each half (`fold_values`) and counts, and what the search chose.

## The table of the units

`score.attrs['unit_scores']` holds every brain-mask voxel of each participant, counted or not: `r`, `ceiling` and
`counted` in each half (`fold`: `odd sessions`, `even sessions`), `space` `native-T1w`, `index` = the authors' `voxel_id`, `region` (the first label of V1, V2, V3, hV4,
VO1, VO2, LO1 (prf), LO2 (prf), TO1, TO2, V3a, V3b, lFFA, rFFA, lOFA, rOFA, lSTS, rSTS, lEBA, rEBA, lPPA, rPPA, lRSC,
rRSC, lTOS, rTOS, lLOC, rLOC that the voxel is in, else `other`). `region_score(score) == float(score)`, to the bit.
A region is a mask of the same table, with no new run:

```python
from brainscore.benchmarks import region_score

region_score(score, {'region': ['lFFA', 'rFFA']})
```

A row that does not count keeps its r; a mask with no counted row in a half is an error ("none counts"). Do not make
a mask from `ceiling`: it reads the scored trials. For any other mask, `load_voxels(participant)` of the data plugin has every membership column (`IT`, the
`glasser-` areas).

The study of Gokce, Tang and Schrimpf (arXiv 2611.36740, its whole-brain rows) counts the voxels with a released
`nc_testset` above 10, which comes from all 12 trials of the scored images. This benchmark does not read
`nc_testset` (`load_voxels` gives it), so its values are not comparable with that study.

## Limits

- Limit: the test is on new images, not on new concepts: each test concept has 12 other images in the fit. A test on
  concepts absent from the fit would be another benchmark with its own identifier.
- The target of a half is the mean of 6 trials, not of the 12 of the data. The limit of 10 percent for the mean of 6
  trials is stricter than 10 percent for the mean of 12: it is about 18 percent for the mean of 12.
- The r of one voxel comes from 100 images: its standard error is about 0.1.
- The counts of the voxels and the median ceiling on the real data are not measured yet.
- The band weights and the penalty of one voxel are not stable at 100 draws (`fit_limits` on the score): read a map
  of the voxels as the result of one search.
- Memory and time (estimates, not measured): about 8 GB of target per participant, kept for the three; the products
  of each layer, 0.31 GB each in float32; the fit of a block of voxels about 19 GB of GPU memory at 12 layers (40
  layers need a 48 GB GPU). About 1 to 2 hours per participant on one GPU.

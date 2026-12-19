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

1. Rows: the 8,640 images shown once are the fit rows; the 100 test images are scored, each the mean of its 12
   trials. No test image is a fit row.
2. Target: every brain-mask voxel (sub-01: 211,339; sub-02: 226,950; sub-03: 189,164), z-scored with the mean and
   standard deviation of its fit rows. A voxel with a value that is not a number, or constant over the fit rows, is
   not fitted (r NaN; `n_voxels_not_fitted`).
3. Fit: the banded ridge of the whole-brain benchmarks (himalaya, random search): one band for each layer, the band
   weights and the penalty chosen per voxel on 5 inner folds of the fit rows grouped by concept (100 draws, seed 0).
   The voxels are fitted in blocks of 131,072 in `voxel_id` order, one search for each block. The value is defined
   with this block size: in float32 another block size rounds differently, so the r of a voxel can differ in its last
   digits. On made-up data on a CPU (200 cases, blocks of 14 against one call) the chosen penalty and band weights
   were the same for every voxel; r differed by at most 7e-5 (median 6e-8), the largest at a small penalty (0.003);
   in float64 by 1e-15. The difference on a GPU at full size is not measured. Pearson r per voxel on the 100 test
   images.
4. Counted: a voxel counts when its released `nc_testset` (noise ceiling of the test set, 12 repeats, in percent)
   is strictly above 10 and its r is finite. This is the limit and the comparison of the study of Gokce, Tang and
   Schrimpf (`nc_testset > 10`); sub-01, 02, 03: 57,085, 63,799 and 46,097 voxels. Its ceiling is `nc_testset / 100`.
5. Value: `sign(m) * m * m / C`, m the median r and C the median ceiling over the counted voxels (`voxel_score`).

The benchmark value is the mean over the participants. `per_participant` holds each participant's value, median r,
median ceiling and counts, and what the search chose.

## The table of the units

`score.attrs['unit_scores']` holds every brain-mask voxel of each participant, counted or not: `r`, `ceiling`,
`counted`, `space` `native-T1w`, `index` = the authors' `voxel_id`, `region` (the first label of V1, V2, V3, hV4,
VO1, VO2, LO1 (prf), LO2 (prf), TO1, TO2, V3a, V3b, lFFA, rFFA, lOFA, rOFA, lSTS, rSTS, lEBA, rEBA, lPPA, rPPA, lRSC,
rRSC, lTOS, rTOS, lLOC, rLOC that the voxel is in, else `other`). `region_score(score) == float(score)`, to the bit.
A region, or a stricter limit, is a mask of the same table, with no new run:

```python
from brainscore.benchmarks import region_score
from brainscore.benchmarks.hebart2023.benchmark import study_comparison

region_score(score, {'region': ['lFFA', 'rFFA']})
table = score.attrs['unit_scores']
region_score(score, table['ceiling'].values[0] >= 0.4)        # the voxels above 40 percent
study_comparison(score)                                        # the number of the study: a comparison, not the score
```

A row with a ceiling of 0 or none (NaN) keeps its r and does not count; a mask of only such rows is an error ("none
counts"). For any other mask, `load_voxels(participant)` of the data plugin has every membership column (`IT`, the
`glasser-` areas).

`study_comparison(score)` is the number of the study of Gokce, Tang and Schrimpf (arXiv 2611.36740, its whole-brain
rows): for each participant the mean over the counted voxels of r / sqrt(ceiling), then the mean over the
participants. It is a labelled comparison, not the score: the study fits one penalty per participant (leave-one-out)
on one layer, and adds 1e-6 to the ceiling.

## Limits

- The test is on new images, not on new concepts: each test concept has 12 other images in the fit. A test on
  concepts absent from the fit would be another benchmark with its own identifier.
- The limit of the counted voxels reads the test responses (the released noise ceiling), never a model.
- The r of one voxel comes from 100 images: its standard error is about 0.1.
- Many counted voxels have little signal. On the real data (check 1, 20 shuffles of the test labels within each
  session), the share of the voxels above 10 percent that pass by chance alone is 0.82, 0.80 and 0.91 (sub-01, 02,
  03); at 40 percent it is below 0.03. The median ceiling of the counted voxels is about 0.17. A stricter limit is a
  mask of the table (above).
- The ceiling is the released `nc_testset`. The same formula on the packaged test trials gives the same value for
  all but 92, 127 and 36 voxels (sub-01, 02, 03; a difference above 0.01 percentage points).
- The band weights and the penalty of one voxel are not stable at 100 draws (`fit_limits` on the score): read a map
  of the voxels as the result of one search.
- Memory and time (estimates, not measured): about 8 GB of target per participant, kept for the three; the products
  of each layer, 0.31 GB each in float32; the fit of a block of voxels about 19 GB of GPU memory at 12 layers (40
  layers need a 48 GB GPU). About 1 to 2 hours per participant on one GPU.

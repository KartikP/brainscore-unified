# CNeuroMod-THINGS fMRI benchmarks (St-Laurent et al. 2026)

Registered identifiers, version 1: `StLaurent2026-fMRI-things-<region>` for V1, V2, V3, V4, FFA,
OFA, pSTS, PPA, OPA, MPA and EBA, and `StLaurent2026-fMRI-things-cortex`.

Participants of the Courtois NeuroMod project saw 4320 THINGS images (720 categories, 6 exemplars
each), each image three times, while they were scanned with fMRI (St-Laurent et al. 2026,
Scientific Data 13:141). The benchmark compares the model's response for one region with the
trial responses of the participants' voxels in that region.

## What it asks

- Input: each image on `vision:image` (10 degrees of visual angle in the scanner).
- Output: `neural:<region>`. A model takes part when its `region_layer_map` names a layer for the
  region; without one, the pair is not applicable and nothing runs. `V4` is the human homolog hV4.
- Trial memory: `none`.

## Data

- The trial responses: `package_data('cneuromod-things', part='sub-01')` (and `sub-02`, `sub-03`),
  see `brainscore/data/cneuromod/README.md`. Brain-Score hosts no brain file.
- The images: `images_THINGS.zip` from https://osf.io/jum2f (academic terms), its `object_images`
  folder at `$BRAINSCORE_DATA_HOME/things-images`.

## The score

Per participant: the images with three answered trials; 576 categories for the fit and 144 for the
score (`test_categories.txt`, one fixed list); the target is the mean of the three viewings; the
voxels of the participant's own mask whose three viewings have a reliability of at least 10 percent on
the training images (at least 50, else the participant does not count, and the score says so); ridge with the
penalty chosen on held-out training categories; Pearson r per voxel on the test images. The value
is sign(m) m^2 / C: m the median r and C the median reliability (of the mean of the three viewings
of the test images, from the variance across them: `across_trial_variance`) over the same voxels, the unit of every normalized voxel score in unified (r squared over a
reliability, as brainscore_vision, with the sign of r kept). The benchmark value is the mean over the
participants; each participant's value, raw median r, median reliability, median of the per-voxel
values and counts are on the score (`per_participant`). The r, the reliability and whether it counts of
each selected voxel are in `unit_scores` (space `native-T1w`: `index` is the voxel's column of the
participant's own GLMsingle grid, so the voxels of two participants differ), with the rule in
`unit_rule`; `region_score(score)` gives the benchmark value from them.

## The cortex form

`StLaurent2026-fMRI-things-cortex` asks `neural:cortex`. The target is the cortical voxels of each
participant's fMRIPrep segmentation (`aparcaseg`, native space; sub-01: 70900 voxels), for sub-01,
02, 03 and 06. The model names its layers for `cortex` (for example a `CompositeSelector`); each
layer is one band. The fit is the banded ridge of the whole-brain benchmarks (the himalaya package, random
search; `brainscore.metrics.encoding.banded_ridge`): each layer scaled to the same total variance on the
training images, no layer reduced (each band is the image-by-image product of its layer), no scale applied to
the units, the band weights and the penalty chosen per voxel on 5 inner folds of the training categories (100
draws of band weights, seed 0). The response is asked in parts of layers and each layer is dropped once its
products are kept. Voxel selection, target, split, ceiling and score are those of the region form, so the
value is also ceiling-normalized. The score states the himalaya version, the backend, the search and its limits
(`fit_limits`: the band weights and the penalty of one voxel are not stable at 100 draws), and per participant what the
search chose (`penalty_at_lowest`, `penalty_at_highest`, `band_weights`; `fit_choice`).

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
voxels of the participant's own mask with a noise ceiling of at least 10 percent on the training
images (at least 50, else the participant does not count, and the score says so); ridge with the
penalty chosen on held-out training categories; Pearson r per voxel on the test images. The value
is sign(m) m^2 / C: m the median r and C the median reliability (noise ceiling / 100 on the test
images) over the same voxels, the unit of every normalized voxel score in unified (r squared over a
reliability, as brainscore_vision, with the sign of r kept). The benchmark value is the mean over the
participants; each participant's value, raw median r, median reliability, median of the per-voxel
values and counts are on the score (`per_participant`).

## The cortex form

`StLaurent2026-fMRI-things-cortex` asks `neural:cortex`. The target is the cortical voxels of each
participant's fMRIPrep segmentation (`aparcaseg`, native space; sub-01: 70900 voxels), for sub-01,
02, 03 and 06. The model names its layers for `cortex` (for example a `CompositeSelector`); each
layer is one band, reduced to at most 100 components on the training images, one band for every layer
the model names; the response is asked in parts of layers and each layer is dropped once it is reduced. A
banded ridge (our own solver, `brainscore.metrics.encoding`) gives each band its penalty, one
penalty tuple for all voxels, chosen on one held-out fold of training categories from 60 tuples of
the grid. Voxel selection, target, split, ceiling and score are those of the region form, so the
value is also ceiling-normalized.

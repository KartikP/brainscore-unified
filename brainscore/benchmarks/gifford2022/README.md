# THINGS EEG2 benchmark (Gifford et al. 2022)

Registered identifiers, version 1: `Gifford2022-EEG-things` and its small form `Gifford2022-EEG-things-3000`
(section "The small form").

Ten participants saw THINGS images in a rapid serial visual presentation while their EEG was recorded (Gifford et
al. 2022, NeuroImage 264:119754): 16,540 training images, 4 repetitions each, and 200 test images, 80 repetitions
each. The data are the 17 occipital and parietal channels of the authors' preprocessing, from -200 to 790 ms at
100 Hz. The benchmark predicts each sensor at each time point from 60 to 500 ms from the model's response to the
image.

## What it asks

- Input: each image on `vision:image` (7 degrees of visual angle).
- Output: `neural:cortex`. A scalp measurement names no brain region: the benchmark uses the
  layers the model names for `cortex`. Limit: scalp sensors sum the activity of more of the brain than those layers.
  A model without a `cortex` layer is not applicable, and nothing runs.
- Trial memory: `none`.

## Data

`load_dataset('things-eeg2', participant, split)` and `load_stimulus_set('things-eeg2')`
(`brainscore/data/things_eeg2`). The files are fetched from the Brain-Score storage for members of the
organization; without access, package them with `python -m brainscore.data package things-eeg2 --source <folder>`
and put the THINGS `object_images` folder at `$BRAINSCORE_DATA_HOME/things-images` (the images are licensed for
research use).

## The score

1. Target: one column per sensor and time point of the window (60 to 490 ms, 44 time points); per image the mean
   over its repetitions.
2. A sensor-time point counts when its reliability over the 4 training repetitions is above 0. Every point is
   fitted; only the points that count enter the value. The score states the counts.
3. Fit: the banded ridge of the whole-brain forms (himalaya, random search): one band per `cortex` layer of the
   model, no reduction of a layer, band weights and penalty chosen per point on 5 inner folds of the training
   images by concept. One fit for the points of all participants, each participant's points one batch of the search.
4. Per time point: sign(m) m^2 / C, m the median held-out r and C the median reliability (of the mean of
   the 80 test repetitions, from the variance across them: `across_trial_variance`) of the points that count. Per participant: the mean over the time points (a time
   point whose median reliability is 0 has no ceiling and is left out: `n_time_bins_scored`). The value:
   the mean over the participants.

The score states the time course (`time_course_ms`, `time_course_value`, `time_course_median_r`), the peak time,
the means of 60-150, 150-300 and 300-500 ms, the count of time points (`n_time_bins`) and of points.

## Reference

The ceiling of the 80 repeated test presentations (step 4). Floors, scored on this
benchmark on a GPU (himalaya `torch_cuda` backend). Limit: these values, and the mean reliability of 0.614 of that
run, are from the noise ceiling of z-scored repetitions; with the ceiling of step 4 they are not measured yet:

| Model | Value | Note |
|---|---|---|
| `pixels` | 0.0359 | measured with the kernels on the GPU; with the kernels on the host, as the code keeps them, alexnet moved by 2.2e-7 |
| `random-vit-b-32` | 0.0906 | |
| `alexnet` (for comparison) | 0.3510 | |

A model value at or below these floors is noise.

The `alexnet` value was made again from a local build of the public sources (no credentials), on one 46 GB GPU with
124 GB of host memory: 0.3510 (0.350966), with a peak of 68.2 GB of host memory and 19.6 GB of GPU memory, in 68.4
minutes. The files of that build have other bytes than the hosted files (only `stimuli.csv` is equal), and the
value is the stored value.

## The small form

`Gifford2022-EEG-things-3000` is the same benchmark with the fit on 3,000 training images: the first 300 training
concepts in the order of `stimuli.csv`, 10 images each
(`Gifford2022Things(identifier='Gifford2022-EEG-things-3000', training_concepts=300)`). The 200 test
images, the 10 participants, the window and steps 1 to 4 do not change; the reliability of step 2 is measured on
these 3,000 training images, so the points that count can differ. Its values are not comparable with the values of
the full form, and its floors are not the floors above. The data that it reads are those of the full form: it opens the
participant arrays and reads `stimuli.csv`, and it checks the SHA-256 of every image that `stimuli.csv` lists. It
does not read `files.csv` or `build.json`, and it does not hash a local participant array again.

Measured on a cloud machine with 16 CPUs, one 46 GB GPU and 124 GB of host memory, with no credentials, on data
built on that machine from the public sources (with a GPU: himalaya `torch_cuda` backend; without: `numpy`):

| Model | GPU | Value | Run time | Peak host memory | Peak GPU memory |
|---|---|---|---|---|---|
| `alexnet` | yes | 0.237663 | 2.8 min | 11.9 GB | 1.5 GB |
| `alexnet` | no | 0.237667 | 28.4 min | 11.8 GB | 0 |
| `pixels` | yes | 0.023506 | 2.5 min | 11.4 GB | 1.1 GB |
| `pixels` | no | 0.023506 | 24.3 min | 11.4 GB | 0 |
| `random-vit-b-32` | yes | 0.044640 | 10.5 min | 94.6 GB | 2.2 GB |
| `random-vit-b-32` | no | 0.044641 | 36.3 min | 94.8 GB | 0 |

The measured floors of the small form: `pixels` 0.023506 and `random-vit-b-32` 0.044640. With a GPU and without
one the values agree to 5 digits. A GPU shortens the fit but does not lower the host memory. The peak host memory
of `random-vit-b-32` is 94.6 GB with the activation store on (the legacy store keeps every layer in one file and
loads all stored layers for each new part). So the benchmark turns the store off when the response comes in parts
(more than one part of layers): each session records with the store off, the fit is outside. One part keeps the store
on only when 5 copies of the response fit in 70 percent of the available memory; else the class asks one layer less
per pass, so the run is in parts with the store off (with one layer, the store is off for the one part).
When the user turned every store off (`RESULTCACHING_DISABLE=1`) or set stored results only
(`RESULTCACHING_CACHEDONLY`: `1` or a list of name prefixes), the class changes nothing. The score states
`activation_store`, what the run did: `off: the response came in parts`, `off: the copies of the store do not fit`
or `not changed by this run`; the provenance of each session states the store state itself. A later run of the
same model and stimuli in parts computes the model passes again (about one hour for `random-vit-b-32` on 4 CPUs).

Measured on a cloud machine with 4 CPUs, 16 GB of memory and no GPU, with no environment variable set:

| Model | Activation store | Value | Parts | Run time | Peak host memory |
|---|---|---|---|---|---|
| `random-vit-b-32` | off: the response came in parts | 0.044640 | 12 | 127 min | 12.6 GB |
| `alexnet` | not changed by this run (on) | 0.237667 | 1 | 78 min | 13.1 GB |

## Limits

- The fit keeps the kernels of the bands on the host and one copy of each on the GPU: about 1 GiB of GPU memory and
  6.6 GB of host memory per `cortex` layer of the model (measured: 12 layers, 19.7 GiB on the GPU, 72.7 GB on the
  host). The benchmark refuses a fit the GPU or the host cannot hold before it starts, after the response.
- The host memory plan counts the products of 12 bands; a model with more layers holds more than the plan counts.
- One fit for the points of all participants rounds otherwise than a fit of one participant alone: measured on
  alexnet, 1.9e-8 in the participant value; the score states the tolerance 1e-6.

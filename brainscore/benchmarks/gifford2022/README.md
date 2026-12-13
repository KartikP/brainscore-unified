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
2. A sensor-time point counts when its noise ceiling on the 4 training repetitions is above 0. Every point is
   fitted; only the points that count enter the value. The score states the counts.
3. Fit: the banded ridge of the whole-brain forms (himalaya, random search): one band per `cortex` layer of the
   model, no reduction of a layer, band weights and penalty chosen per point on 5 inner folds of the training
   images by concept. One fit for the points of all participants, each participant's points one batch of the search.
4. Per time point: sign(m) m^2 / C, m the median held-out r and C the median reliability (the noise ceiling of the 80
   test repetitions / 100) of the points that count. Per participant: the mean over the time points. The value:
   the mean over the participants.

The score states the time course (`time_course_ms`, `time_course_value`, `time_course_median_r`), the peak time,
the means of 60-150, 150-300 and 300-500 ms, the count of time points (`n_time_bins`) and of points.

## Reference

The ceiling of the 80 repeated test presentations (step 4; the mean reliability 0.614). Floors, scored on this
benchmark on a cloud GPU (NVIDIA L40S, himalaya torch_cuda backend, 2026-12-10):

| Model | Value | Note |
|---|---|---|
| `pixels` | 0.0359 | run with the kernels on the GPU (commit 54fa6721); the change to host kernels moved alexnet by 2.2e-7 |
| `random-vit-b-32` | 0.0906 | |
| `alexnet` (for comparison) | 0.3510 | |

A model value at or below these floors is noise.

## The small form

`Gifford2022-EEG-things-3000` is the same benchmark with the fit on 3,000 training images: the first 300 training
concepts in the order of `stimuli.csv`, 10 images each (`Gifford2022Things(training_concepts=300)`). The 200 test
images, the 10 participants, the window and steps 1 to 4 do not change; the noise ceiling of step 2 is measured on
these 3,000 training images, so the points that count can differ. Its values are not comparable with the values of
the full form, and its floors are not the floors above: they are not measured yet. It is for a machine with less
memory: from the formula of the memory plan (not measured), about 11 GB of host memory at the fit without a GPU and
about 3 GB with one, against about 207 GB and 81 GB for the full form. The data that it reads are those of the full form: every packaged
file, and every image of `stimuli.csv` is checked.

## Limits

- The fit keeps the kernels of the bands on the host and one copy of each on the GPU: about 1 GiB of GPU memory and
  6.6 GB of host memory per `cortex` layer of the model (measured: 12 layers, 19.7 GiB on the GPU, 72.7 GB on the
  host). The benchmark refuses a fit the GPU or the host cannot hold before it starts, after the response.
- The host memory plan counts the products of 12 bands; a model with more layers holds more than the plan counts.
- One fit for the points of all participants rounds otherwise than a fit of one participant alone: measured on
  alexnet, 1.9e-8 in the participant value; the score states the tolerance 1e-6.

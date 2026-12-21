# TRIBE v2 (`tribe-v2`, `tribe-v2-fitted`)

TRIBE v2 (Meta, `facebook/tribev2`) predicts fMRI responses on the 20,484 vertices of fsaverage5, for an "average
subject" of its training participants.

- `tribe-v2`: the prediction itself, with no fit (trait `units:fsaverage5`). Scored by the two Lahner2024 clip forms
  (region `IT`) and by `Allen2022-fMRI-nsd-cortex-shared515-fsaverage5` (region `cortex`); N/A on every other benchmark.
- `tribe-v2-fitted`: the same prediction as the features of the benchmark's own fit.

Both answer `IT` and `cortex` with the same prediction of every vertex. On the Allen2022 variant each image is shown as a
still clip of 3 s (the benchmark's adaptation, stated on the score as `input_adaptation`).

**Licence.** The weights and the code are under CC BY-NC 4.0. Download them on the machine that scores, for scoring only. This folder holds no weight, no
code of TRIBE v2 and no token.

**Video only.** Each clip is shown alone, with no sound and no words; the text path of the model (a gated language
model) is never called.

**Time.** The model predicts each vertex for each second, and its fMRI target was shifted by 5 s in training. The
value of a clip is the mean of the predicted seconds that hold the clip.

**Training data.** BOLD Moments (the data of Lahner2024: its test-set videos are in the training runs of TRIBE v2),
CNeuroMod (Algonauts 2025), Lebel2023 and Wen2017. Limit: a Lahner2024 score of `tribe-v2` or `tribe-v2-fitted` is
not a score on unseen videos, because the Lahner2024 test-set videos are in the training runs of TRIBE v2. The Natural
Scenes Dataset (Allen2022) is not in this list.

**Checkpoint.** Limit: the checkpoint `facebook/tribev2` is loaded at the revision that the Hugging Face Hub serves at
the time of the run; no revision is pinned, and the score does not state it.

**How to run.** Install `model_environment.txt` into a new Python 3.11 environment, set `TRIBE_V2_PYTHON` to its
Python (`TRIBE_V2_CACHE`: the folder of the features), then `brainscore.score('tribe-v2', '<benchmark>')`. The score
states the versions of that environment in its provenance.

**Source read.** `github.com/facebookresearch/tribev2`, commit `af58661791a351a448a489042a28f6c37e1c14b7`.

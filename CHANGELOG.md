# Changes

This file lists each change of a public name, of behavior, of a score or of an installed version after the first
beta version. The pull request that makes the change adds its line here.

During the beta, the features under "Experimental" in
[Features](docs/reference/features.md#experimental-usable-but-interfaces-may-change) and the name "UMI" can still change.
Any other change of a public name, of behavior or of the score of an existing pair is a bug, unless it is listed here.

## Unreleased

## 0.3.0rc3 (2026-12-29)

- A ceiling comes from one estimator, `brainscore.benchmarks.across_trial_variance(trials, trials_are=...)`, which
  replaces `noise_ceiling`. It says what it is in its `attrs`: `status`, `estimator` and `trials`. A number that is no
  reliability is `reference_ceiling(value, reference)`. A score with a ceiling that is a lower bound states an `interval`.
  See [What a ceiling states](docs/reference/scores.md#what-a-ceiling-states).
- The values of the benchmarks below change with their ceilings. Do not compare a value of before with a new one. The
  raw correlations do not change, except where another set of voxels or images counts.
  - StLaurent2026 and Gifford2022: the ceiling is no longer made from z-scored repetitions. A target with a ceiling of 0
    counts; a time point of Gifford2022 whose median ceiling is 0 is left out.
  - Lahner2024 with `-visualROI` or a `reliability_threshold`: the ceiling and the voxels that count come from the
    variance across the 10 participants, not from one split of them. It is a lower bound.
  - Allen2022: the ceiling comes from the variance across the three repetitions, not from the mean of the pairs.
    A test image without data in one of its repetitions is left out of the r of that vertex too, not only of the ceiling.
  - For Lahner2024 with `-visualROI`, the table of the moved rows below gives 5 old and new values. No row of the score
    regression holds a value of StLaurent2026, Gifford2022, Allen2022 or `NodeKit.DriftingGabor`, so the size of their
    change is not stated. (The row `Allen2022_fmri_surface.IT-rdm` is a Brain-Score 2.0 benchmark with its own ceiling.)
- Hebart2023: no value changes. Only the statement of the ceiling is new: the released noise ceiling is a `reference`,
  because it selects the voxels too and reads the scored responses.
- The value of `NodeKit.DriftingGabor` is `sign(r) * r ** 2 / F`, with F from the variance across the participants, and
  the score states an interval. Before: r over the mean correlation of a participant with the others. Do not compare a
  value of the old formula with a new one.
- `brainscore.score` states what the ceiling of a Brain-Score 2.0 benchmark is in `score.attrs['ceiling'].attrs`, for the
  benchmarks whose estimator is known: `status`, `estimator` and `trials` for a reliability, `status` and `reference` for
  the RDM benchmarks (`Allen2022_fmri...-rdm`, `Li2026...-rdm`). No value changes.
- `benchmark_score` refuses a ceiling that does not say what it is: a number, `Score(0.8)`, or a ceiling that lost its
  attributes. Make it with `across_trial_variance`, `reference_ceiling` or `not_estimated`. The linter finds a typed
  ceiling in a benchmark or a harness (`5.13`).
- What a ceiling says holds for its own number: `benchmark_score` refuses a ceiling whose number changed afterwards,
  such as `ceiling * 0.5` on a later xarray, `ceiling.copy(data=value)` or `ceiling.median(keep_attrs=True)`. Give a
  number that you derive from a ceiling as `restated(ceiling, value)`, a new function of `brainscore.benchmarks`.
  `voxel_score` and `VoxelBenchmark` check the ceilings of the voxels and of the participants in the same way: a
  selection is `restated(F, F[mask])`. No score value changes, and a score does not show the mark that the check reads.
- The argument `measures_ceiling` of `VoxelBenchmark` is removed. The `value` part gives the ceiling, and the text of
  `benchmark.ceiling` follows the `ceiling` of the `unit_rule`.
- `voxel_score` with a `reliability_per_voxel` raises a `ValueError` when the median reliability of the voxels that count
  is not above 0. Before, a voxel with a reliability at or below 0 did not count; now it counts when it is finite.
- The fitted readouts (`ProbabilitiesClassifier`, and the choices and ratings that `BrainScoreModel` reads from
  `behavioral_readout_layer`) compute in float64. Before, float32 features gave a float32 fit, which differs between
  numpy 1 and 2. A probability of a model with float32 features can move by about 1e-4. A choice moves only at a near tie.
- `select_device` gives the CPU, with one warning, on an Apple GPU that loses the bias of a linear layer (seen with
  torch 2.8 and later on a virtual Mac). A device that you state stays as stated.
- The `leace` tool fits with numpy. It no longer needs the package `concept-erasure`, which does not import on
  torch 2.16, and the install extra `interpretability` is removed. In 9 reference cases, an erased value differs from
  that of the package by less than 1e-13. The record of a fit states `numpy_version`, and no longer
  `concept_erasure_version` and `torch_version`. The setting `constrain_cov_trace` is removed, because it changed no
  value: the fit never increases the trace. The settings of a saved map no longer hold it, so a map that 0.3.0rc2 saved
  does not load: fit it again. No benchmark score changes.
  The shrinkage factor is limited to the range 0 to 1. The package has no limit, so near an isotropic covariance it differs.
- The installed versions move: Python 3.14.11 (from 3.11.15), numpy 2.5.5 (1.26.4), pandas 3.1.2 (2.3.3), xarray
  2026.12.0 (2022.3.0), scipy 1.18.1 (1.17.1), torch 2.16.0 on CUDA 13.2 (2.6.0 on CUDA 12.4), torchvision 0.29.2
  (0.21.0), datasets 5.2.0 (2.21.0), netCDF4 1.7.6 (1.7.4), gymnasium 1.4.0 (1.3.0), minigrid 3.3.0 (3.1.0) and
  result_caching at a git commit (0.1.0). scikit-learn 1.7.2 and transformers 5.27.1 stay. The full lock is
  `install/lock-linux-py314-cu132.txt`. A score can move in its last digits: each row of the score regression stays within
  0.001 of its reference. On macOS, the install needs macOS 15 or later.
  Limit: GloVe (`glove-840b`) does not load on Python 3.14, because gensim (the extra `embedding` of
  `brainscore_language`) has no wheel for it.
  Limit: a model of `brainscore_vision` reads the frames of a video file on Linux only, because `eva-decord` is installed
  only there. On macOS it stops with an `ImportError` that names `eva-decord`. The video wrappers of this package read a
  video file with OpenCV and have no such limit.
- An install of 0.3.0rc2 needs a new environment, because `setup.sh --update` cannot change the Python of an environment.
  Download the new `setup.sh` and `environment-unified.yml` into a new empty folder and run
  `UMI_ENV_NAME=<new name> bash setup.sh` there. From this version, `setup.sh --update` compares the Python first and stops
  before it changes a repository. The `setup.sh` of 0.3.0rc2 has no such check: it moves the repositories, then pip stops.
- The 37 rows of the score regression state their values in the new environment, `reference-2026-12-27` (the lock above,
  on an NVIDIA A10G). 8 rows keep the bits of 0.3.0rc2, and the 29 rows below move. In the first 5 rows (Lahner2024 with
  `-visualROI`) the change of the ceiling and of the voxels that count, stated above, causes the difference, up to
  2.2e-03; the environment moves these rows by 1.2e-04 at most. It moves the other 24 rows by 2.6e-04 at most
  (`blip2-opt-2.7b` on `MajajHong2015public.IT-pls`); the accepted limit is 0.001. Compare a score bit for bit only with
  the value of its own environment. A Brain-Score 2.0 pair is listed with its full-digit score: its leaderboard value
  and its tolerance do not change, and the new score stays within the tolerance of its row. A second run, on the machine
  image of this environment, gave the same bits for the 37 rows.
  Limit: `legacy/alexnet` on `FreemanZiemba2013.V1-pls` and on `FreemanZiemba2013.V2-pls` is not verified in the new
  environment, because the data is private.

  | Subject | Benchmark | Value in 0.3.0rc2 | New value | Difference |
  | --- | --- | --- | --- | --- |
  | `vjepa2-vitl` | `Lahner2024-fMRI-naturalistic-visualROI` | 0.3992070929817832 | 0.40142346201477047 | +2.2e-03 |
  | `vjepa1-vitl` | `Lahner2024-fMRI-naturalistic-visualROI` | 0.5995419391487934 | 0.6016599190627981 | +2.1e-03 |
  | `clip-vit-b-32` | `Lahner2024-fMRI-naturalistic-frames-visualROI` | 0.4634699038941978 | 0.46489794270976575 | +1.4e-03 |
  | `videomae-base` | `Lahner2024-fMRI-naturalistic-visualROI` | 0.25468577100474954 | 0.255669690547152 | +9.8e-04 |
  | `clip-wav2vec2` | `Lahner2024-fMRI-naturalistic-multimodal-visualROI` | 0.4650992765349497 | 0.46570170033959774 | +6.0e-04 |
  | `blip2-opt-2.7b` | `MajajHong2015public.IT-pls` | 0.3336732201178536 | 0.33340891248765 | -2.6e-04 |
  | `legacy/hmax` | `MajajHong2015.V4-pls` | 0.032749661482278015 | 0.032637598031099314 | -1.1e-04 |
  | `vjepa1-wav2vec2` | `Lahner2024-fMRI-naturalistic-multimodal-auditoryROI` | 0.0759189412101096 | 0.07602401432378232 | +1.1e-04 |
  | `legacy/alexnet` | `Hebart2023-match` | 0.37471702326070433 | 0.374813321837817 | +9.6e-05 |
  | `legacy/alexnet` | `Rajalingham2018-i2n` | 0.3702114698148112 | 0.370161560082221 | -5.0e-05 |
  | `legacy/alexnet` | `MajajHong2015.V4-pls` | 0.4919152765977861 | 0.4919552126626299 | +4.0e-05 |
  | `legacy/hmax` | `Rajalingham2018-i2n` | -0.046353518724795734 | -0.04638539926948787 | -3.2e-05 |
  | `legacy/alexnet` | `MajajHong2015.IT-pls` | 0.41746951668719495 | 0.41747980940895446 | +1.0e-05 |
  | `legacy/hmax` | `MajajHong2015.IT-pls` | 0.047457617616182037 | 0.04744966969713073 | -7.9e-06 |
  | `legacy/alexnet` | `Allen2022_fmri_surface.IT-rdm` | 0.38078527348203073 | 0.38079049438646556 | +5.2e-06 |
  | `clip-vit-b-32` | `Pereira2018.243sentences-ridge` | 0.7966167125252321 | 0.7966175257773364 | +8.1e-07 |
  | `gpt2-small` | `Pereira2018.243sentences-ridge` | 0.8353275832482019 | 0.8353269150331939 | -6.7e-07 |
  | `gpt2-small` | `Fedorenko2016-ridge` | 0.4132172725795751 | 0.41321758294640076 | +3.1e-07 |
  | `gpt2-small` | `LeBel2023-UTS03-encoding-smoke` | 0.10012616962194443 | 0.10012611746788025 | -5.2e-08 |
  | `gpt2-small` | `LeBel2023-UTS03-encoding` | 0.10132698714733124 | 0.10132700204849243 | +1.5e-08 |
  | `clip-vit-b-32` | `MajajHong2015public.IT-pls` | 0.37394222899100477 | 0.37394224313519303 | +1.4e-08 |
  | `clip-wav2vec2` | `MajajHong2015public.IT-pls` | 0.37394222899100477 | 0.37394224313519303 | +1.4e-08 |
  | `gpt2-small` | `Futrell2018-pearsonr` | 0.46510346996391205 | 0.4651034630568238 | -6.9e-09 |
  | `clip-vit-b-32` | `Lahner2024-fMRI-naturalistic-frames` | 0.12983359975517855 | 0.12983359793292937 | -1.8e-09 |
  | `random-vit-b-32` | `MajajHong2015public.IT-pls` | 0.10386558821657678 | 0.10386558925391565 | +1.0e-09 |
  | `legacy/pixels` | `MajajHong2015.V4-pls` | 0.06117406569325281 | 0.0611740656932533 | +4.9e-16 |
  | `compact_vgg19_V4` | `MajajHong2015.IT-pls` | 0.25413549232253324 | 0.25413549232253335 | +1.1e-16 |
  | `legacy/pixels` | `MajajHong2015.IT-pls` | 0.01264034686327347 | 0.012640346863273378 | -9.2e-17 |
  | `oasm-sigma1.0` | `Fedorenko2016-ridge` | 5.47887608375941e-26 | 8.413988258275935e-26 | +2.9e-26 |

## 0.3.0rc2 (2026-12-22)

- A load that fails because a package is absent raises `brainscore.LoadError` with the install command, for each plugin
  of this package and of an outside package. Before, a package that the factory imports gave `ModuleNotFoundError`. A
  download with urllib (torchvision weights) that gets no answer, and a Hugging Face file that is neither in the cache
  nor reachable, raise `LoadError` too. The text of a `LoadError` no longer copies the text of its cause, which can
  hold a signed address or a password: it gives the class and the status, and the traceback shows the cause above it.
- `BrainScoreModel(...)` refuses, when it is built, an extractor key that is no input type, a
  `behavioral_readout_layer` that the extractor does not have, and a `region_layer_map` that no part of the model reads.
  Before, such a model failed at its first score or gave a wrong N/A. `load_model` gives the refusal of a readout layer
  as a `LoadError` with the nearest layer names. A bare network as an extractor is refused at its first call, with the
  wrapper to use; a torch module that takes stimuli and layers is a valid extractor, also without `layer_names()`.
- `list_tools()` gives a table of `identifier` and `source`, as the other listings do. Before, it gave a tuple of
  identifiers: write `list_tools()['identifier']`.
- `brainscore.tools.normalize_by_ceiling` keeps its name and gives another result. Old formula: `r / ceiling`. New formula:
  `sign(r) * r**2 / ceiling`, that of the benchmark scores. Do not compare a value of the old formula with a new one. The
  values of `score_budget_curve(..., noise_ceiling=...)` change with it. No benchmark score changes.
- `python -m brainscore.new model <identifier> --input text|audio|video` makes a model of text, sound or clips.
- `python -m brainscore` lists the commands. The benchmark template measures its ceiling from repeated trials and scores
  against their mean.
- Benchmarks of many brain units (Allen2022, Lahner2024, LeBel2023, Algonauts2025, Algonauts2027, Paugam2025,
  StLaurent2026) keep the result of each unit in one table, `score.attrs['unit_scores']`, with the rule that makes the
  number from it, `score.attrs['unit_rule']`. The new `region_score(score, mask)` (`brainscore.benchmarks`) gives the
  number from the table, to the bit, or the score of the units of a mask. No score changes. The attributes
  `per_voxel_r`, `voxel_mask_indices`, `per_vertex_r`, `per_parcel_r` and `target_index`, and the r of each unit under
  `per_participant` (Algonauts2027 `r`, Paugam2025 `per_parcel_r` and `parcel_names`), are removed: the table holds
  them. StLaurent2026 now keeps the r of each voxel. Allen2022 keeps `per_vertex` as before.
  See [The table of the units](docs/reference/scores.md#the-table-of-the-units).
- Algonauts 2027: one model score on the released data is verified for `Algonauts2027-fMRI-shinobi-cortex` (0.25037, against
  0.25032 from an independent run of the development kit's code). The scores of the two Mario benchmarks can still change.
  See the [benchmark page](brainscore/benchmarks/algonauts2027/README.md#verified-model-score).
  Limit: no model score on the released data of `Algonauts2027-fMRI-mario-cortex` or `Algonauts2027-fMRI-mario3-cortex`
  is verified against an independent run.
- New benchmark `Hebart2023-fMRI-things-cortex` and data set `hebart2023-things-fmri` (THINGS-fMRI, Hebart et al.
  2023): every brain-mask voxel of 3 participants, each in its own T1w space, fitted from the model's `cortex` layers; a
  voxel counts when its released test-set noise ceiling is above 10 percent and its r is finite. A file of a local build
  from OpenNeuro is read first when it is there; else the loader fetches the public hosted copy, the default of a new
  installation. Limit: the test images are new images of concepts that are also in
  the fit, not new concepts. See the [benchmark page](brainscore/benchmarks/hebart2023/README.md).
- New benchmark `Allen2022-fMRI-nsd-cortex-shared515-fsaverage5`: `Allen2022-fMRI-nsd-cortex-shared515` on the 20,484
  vertices of fsaverage5. A subject that takes clips only sees each image as a still clip of 3 s (`input_adaptation`).
  The values of the parent forms do not change.
- Models that predict the units of a brain space themselves: `responds_in` (`brainscore.model_helpers.direct`) gives
  the trait `units:<space>`. Such a subject is scored with no fit (a direct step) only by a benchmark whose channels it
  matches and that states a direct step for its space, or for a space with an exact index map from it: today the two
  Lahner2024 clip forms and the Allen2022 fsaverage5 variant, for `units:fsaverage5` (and `units:fsaverage` on the
  Allen2022 variant). Each other pair, for example a `units:fsaverage6` subject, is N/A; a direct score states
  `neural_response`. New models
  `tribe-v2` (direct) and `tribe-v2-fitted`. Limit: a Lahner2024 score of TRIBE v2 is not a score on unseen videos,
  because the Lahner2024 test-set videos are in its training runs. Both load the checkpoint `facebook/tribev2` at the
  pinned commit `f894e783020944dcd96e5568550afe2aa9743f9f` and state it in the provenance. The metric
  `direct_comparison` is removed. See
  [the tribe-v2 page](brainscore/models/tribe_v2/README.md).
- The activation cache key holds the code of each class of the model (its `_VERSION`, else the version of its library,
  else the syntax of its files: every `.py` file of a model plugin folder but `test.py`), and the path and the contents of
  each input file. Each write to a local store also attempts to append one line to a separate file beside the entry
  (`<entry>.writes.jsonl`), after the save (a failed append gives a warning and keeps the result); it is not part of the key, no lookup reads it, and an S3 store writes none.
  Each stored activation misses one time after
  this change and is computed again. Limit: a class with `_VERSION` whose values move with no raise of the number gives
  the stored values where no reference case or score regression runs the changed code. Limit: the key does not see a
  data file, an environment variable, a seed, the thread count, a GPU kernel or a library edited in place at one
  version, unless `cache_config()` and `file_inputs()` declare it. See [Activation caching](docs/reference/caching.md).
- transformers 5: the 37 rows of the score regression give the same bits with transformers 4.57.6 and with 5.27.1, the
  version that 0.3.0rc1 installs. The rows now name that environment. No score changes.
- New `brainscore_core.environment_check.bit_for_bit_differences`: the reasons why two scores
  are not comparable bit for bit (empty when they are). The score regression records and prints them.

## 0.3.0rc1 (2026-12-16)

The first beta version. It installs with the commits of [`install/peer-revisions.json`](install/peer-revisions.json)
(core `e99adb55`, vision `172a0e3b`, language `1b83b499`) and transformers 5.27.1.

Known limits:

- The scores of the [Algonauts 2027 benchmarks](brainscore/benchmarks/algonauts2027/README.md) can still change until
  a model score on the released data is verified.
- The vision models `efficientnet-b7` (a layer that it names is absent) and `convnext_tiny_imagenet1k_HAND` (its weights
  are no longer at their address) do not work.
- The wrapper of vision-language models for video gives wrong time labels to the recorded regions of a clip that is
  shorter than its sampling interval ([issue 149](https://github.com/KartikP/brainscore-unified/issues/149)).

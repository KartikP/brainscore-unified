# Algonauts 2027: within-game fMRI benchmarks

Registered identifiers, version 1: `Algonauts2027-fMRI-mario-cortex` (Super Mario Bros.), `Algonauts2027-fMRI-mario3-cortex` (Super Mario Bros. 3) and `Algonauts2027-fMRI-shinobi-cortex` (Shinobi III).

Reference: the Algonauts 2027 challenge, arXiv 2612.12155v1, and the official challenge page https://algonautsproject.com/2027/. The data are Courtois NeuroMod fMRI of people who play the games (TR 1.49 s, 1134 parcels of the `cneuromod2026` atlas). Each benchmark asks how well a model's response to a participant's own play predicts that participant's brain activity in one game. One data set and one benchmark per game; no score crosses games.

## Participants and visits

- Mario and Mario 3: participants 01, 02, 03, 05 and 06. Shinobi III: 01, 02 and 06. Each participant counts with equal weight.
- A visit is one whole session of one participant. `splits.py` gives each packaged visit one role: `fit`, `validation` or `test` (Mario 76/20/23, Mario 3 55/15/19, Shinobi III 23/6/6 visits). The lists are fixed (version `v1`); a new selection is a new benchmark version.
- The registered score fits on the `fit` visits and scores the `test` visits. `Algonauts2027Game.validate(subject)` runs the same steps for each participant on the `validation` visits. It reads no test file, and its score says `role: validation`, `evaluation: validation: not the registered score` and `leaderboard_eligible: False`.

## Data and media

1. Package the game from the release root `RELEASE`, which holds `mario/`, `mario3/` and `shinobi/`: `python -m brainscore.data package Algonauts2027-mario --source "$RELEASE"` (or `-mario3`, `-shinobi`); see `brainscore/data/algonauts2027/README.md`. The benchmark reads the packaged folder `$BRAINSCORE_DATA_HOME/algonauts2027-<game>` (`root=` in a test).
2. Make the media of each participant and role from the play videos of the release. This step alone needs PyAV, in the release range of the `test` extra; the supported installation already gives OpenCV through `brainscore-vision`. The build, the load and `audit` need no PyAV.

```
pip install "av>=17.1,<19"
RELEASE=/path/to/algonauts2027      # holds mario/, mario3/ and shinobi/
python -m brainscore.benchmarks.algonauts2027.media prepare --source "$RELEASE" \
    --package "$BRAINSCORE_DATA_HOME/algonauts2027-mario" --game mario --participant sub-01 --role fit
```

The files go to `<package>/media/<participant>/<role>/` with `manifest.csv`: for each measured interval a clip (`.mkv`, FFV1, the source frames of the interval), the frame nearest the middle of the interval (`.png`) and the mono sound (`.wav`, native rate). `audit` checks them. A registered run needs the `fit` and `test` media; a validation run needs the `fit` and `validation` media only.

Each `.wav` covers its whole interval. `audit` checks the sample count of each one against the interval at its rate, and it reads the last sample of each file. The one stated exception is `_SHORT_END` in `media.py`. The sound of one Super Mario Bros. validation video of participant 03 ends before its last interval (`video_scan` 40) ends. At 44100 Hz it lacks 44 samples, and the requested stop is 0.990930 ms after the first absent sample. That `.wav` keeps the 65665 measured samples in place of 65709, with no fill, stretch or repeat. The interval is named by the SHA-256 of its `stimulus_id`. It also needs the game, the participant, a validation visit, the `validation` role, the rate, the count and the time, and it must be the last interval of its video. Every other incomplete sound is an error. The sound of this interval cannot enter a predictor, because response `t` reads the feature rows `t - 6` to `t - 3` of its video. The fMRI response of this final interval remains a scored response.

## What the subject gets

- One row for each measured interval (one whole scan inside a play video), with only the inputs that the subject takes natively: the clip on `vision:video`; else the middle frame on `vision:image` (the score records `input_adaptation`, `frames_from_clip` at 745 ms); and the sound on `audio` when the subject takes sound. Nothing else: no label, role, scan, event or controller action.
- Output: `neural:cortex`, in one time bin of one scan (0 to 1490 ms). Several bins inside the scan are averaged (`time_bins_averaged`), as in each `VoxelBenchmark`: a pad bin (every unit NaN, which core accepts) is left out of the mean. A bin outside the scan or any other value that is not finite is an error.
- Passive sessions (no task), trial memory `none`, at most 2000 rows each, and no session holds rows of two roles. Each session's stimulus set is a table of its own rows only: its row index starts at 0 and its paths name only its rows. Its identifier names the data set, participant, role, a hash of the media manifest, the rows of a session, the batch (`batch0002of0003`) and the input columns.
- Rows are matched by `stimulus_id`. The units must have the same identity, order and count in each session and role. All units are kept: no projection and no reduction.

## The score

For each participant (`scoring.py`):

- Response `t` of a video comes from the feature rows `t - 6` to `t - 3` of the same video, oldest first. Each video starts again at `t = 6`. There is no padding and no window across a video.
- The fit is scikit-learn `RidgeCV` in float64, with an intercept and one penalty for all 1134 parcels. The penalty comes from 0.1, 1, 10, 100, 1000 and 10000, by the mean R2 over five contiguous, unshuffled row folds of the fit rows. The fit is then repeated on all fit rows.
- The score keeps the Pearson r of each parcel on the evaluation rows in `unit_scores` (space `cneuromod2026`; `region_score(score)` gives the value). An undefined r stays NaN and is counted, and the participant mean is then NaN.

The benchmark is a `VoxelBenchmark` (`brainscore/benchmarks/_voxel_benchmark.py`), which records, orders, averages and joins the participants; the parts of this data set are in `benchmark.py`. `tests/test_benchmarks/algonauts2027_frozen.json` holds the requests, the fit rows and the numbers of small synthetic runs of each game. A test runs the current class on the same synthetic data and compares its requests and fit rows with the file, and its numbers bit for bit on the machine and versions that made the file.

The benchmark value is the mean of the participant means. No ceiling is measured (`not_estimated`), so the value is the raw r. The score keeps the penalty, the r of each parcel, the undefined count, the visits and the counts of each participant, the protocol and the versions. It keeps no predictions and no fMRI values.

The memory plan counts the largest participant (its fit and test intervals and responses), 1134 targets, a `ridgecv` metric on four times the raw width, and no ceiling run. The probe is the first fit interval in the subject's own form.

## Verified model score

One model score on the released data is verified, for `Algonauts2027-fMRI-shinobi-cortex` with the code of version 0.3.0rc1.

- Model: a pretrained Slow R50 video network (`blocks.5.pool`, 8192 values, from 8 frames of each clip) and 20 mean cepstral coefficients of the sound of each interval. Together 8212 units, with no PCA. The model is not registered.
- Comparison: an independent run of the feature and fit code of the challenge's development kit on the same visits and rows. It reads the release files itself and uses no code of this package. One stated change: it assigns a frame to an interval with exact numbers, where the kit uses floating-point times.

| Mean Pearson r | This benchmark | Independent run |
|---|---|---|
| Participant 01, test visits | 0.25980 | 0.25974 |
| Participant 02, test visits | 0.26766 | 0.26764 |
| Participant 06, test visits | 0.22365 | 0.22359 |
| Registered score (mean of the participants) | 0.25037 | 0.25032 |
| Validation visits (`validate`) | 0.25267 | 0.25276 |

- The video features agree within 5e-6, and both runs select the same penalty, 10000, for each participant. For every parcel, the absolute difference in r is less than 0.00182 on both validation and test visits. The remaining difference comes from the sound: the two runs cut the sound of an interval by different conventions.
- The penalty 10000 is the largest value of the grid.
- The fit responses of the test call were replayed from the validation call of the same run; the test responses were computed new.

This does not verify: the two Mario benchmarks; a number of the challenge paper (its baseline uses a PCA, controller actions, game events and other visits); a subject on `vision:image`; a registered call that computes its fit responses new.

## Limits

- The registered game score is a within-game score on fixed visits. It does not reproduce the hidden in-distribution or All-Stars results of the challenge, or the tutorial value, which use other protocols.
- No real data, model or fit is run in the tests: a synthetic Shinobi III package, a participate-only subject and a stub ridge. The verified score above comes from a separate run on the released data.
- Limit: no model score on the released data of the two Mario benchmarks (`Algonauts2027-fMRI-mario-cortex`, `Algonauts2027-fMRI-mario3-cortex`) is verified against an independent run, so their scores can still change, also in a beta version.
- The whole feature matrix of the fit and of the evaluation role of one participant is held in memory before the fit.

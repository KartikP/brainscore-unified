# Algonauts 2027: game fMRI

The Algonauts 2027 challenge releases Courtois NeuroMod fMRI of people who play video games. This plugin packages three games, each as its own data set: Super Mario Bros. (`Algonauts2027-mario`), Super Mario Bros. 3 (`Algonauts2027-mario3`) and Shinobi III (`Algonauts2027-shinobi`), see below. Each other game gets its own data set.

Get the data as the challenge page states: https://algonautsproject.com/2027/data.html. Brain-Score hosts no copy.

## Build from the release

The three commands below accept one root of the original challenge release. The root holds `mario/`, `mario3/` and `shinobi/`. Each game folder holds its `fmri/` HDF5 time series and its annotated `gamelogs/.../game_events/*_desc-annotated_events.tsv` files.

```
RELEASE=/path/to/algonauts2027      # holds mario/, mario3/ and shinobi/
python -m brainscore.data package Algonauts2027-mario --source "$RELEASE"
python -m brainscore.data package Algonauts2027-mario3 --source "$RELEASE"
python -m brainscore.data package Algonauts2027-shinobi --source "$RELEASE"
```

Each build writes its own local folder `$BRAINSCORE_DATA_HOME/algonauts2027-<game>`. The files stay on your computer and are not uploaded. A load then gives one `NeuroidAssembly` for each participant (`load_dataset`) and its `StimulusSet` of intervals (`load_stimulus_set`), joined by `scan_id`. The media of the play videos are a separate step in [the benchmark README](../../benchmarks/algonauts2027/README.md).

## Load

```python
import brainscore

scans = brainscore.load_dataset('Algonauts2027-mario', 'sub-01')            # every scan of every run
intervals = brainscore.load_stimulus_set('Algonauts2027-mario', 'sub-01')   # the whole scans inside each play video
```

`scans` has one row for each scan (1.49 s) of each run, in session and run order, and one column for each of the 1134 parcels of the `cneuromod2026` atlas, in the column order of the source file (`neuroid_id` is the source column). Join a row of `intervals` to its scan by `scan_id`.

## How a scan is joined to a play video

The annotated event file of each run gives each repetition (`trial_type` `Repetition`) an onset and a duration in run seconds and its video (`stim_file`, in `game_replays/`). Scan `k` covers run seconds `[1.49 k, 1.49 (k + 1))`. It is an interval of the video when `ceil(onset / 1.49) <= k < floor((onset + duration) / 1.49)`, computed in exact decimals from the text of the file. `video_scan` counts the intervals of each video from 0, and `offset` is `1.49 k - onset`, the start of the scan in video seconds. Example: onset 0.013 s and duration 80.517 s give scans 1 to 53, and the first starts at 1.477 s of the video.

- A last scan that the video does not fill is not an interval. No other scan is dropped.
- A repetition whose `stim_file` is `Missing file`, or that contains no whole scan, is listed in `exclusions.csv` with the reason.
- The release documents a scanner limit of 600 scans (894 s). Two videos run past it (`SCANNER_LIMIT`), both of participant 05, run 04: `sub-05_ses-011_task-mario_run-04_level-w8l2_rep-001_recording.mp4` and `sub-05_ses-015_task-mario_run-04_level-w8l2_rep-001_recording.mp4`. Of each, only the whole scans before the end of the run are intervals. `partial_coverage.csv` gives the measured intervals and the number of whole scans after the last scan (`unavailable`), counted from the times and the scan count of the run. Session 011 (onset 565.905 s, duration 395.617 s, end 961.522 s) gives scans `ceil(565.905 / 1.49) = 380` to `floor(961.522 / 1.49) - 1 = 644`: 220 measured (380 to 599, the first 0.295 s into the video) and 45 after the last scan (600 to 644). Session 015 (onset 552.607 s, duration 343.000 s, end 895.607 s) gives scans 371 to `floor(895.607 / 1.49) - 1 = 600`: 229 measured (371 to 599, the first 0.183 s into the video) and 1 after the last scan (600). The release notes (`DATASET.md`, `mario/README.md`) name only the first video, with 44; the build uses the 45 and 1 from the event times. The build fails unless the run has 600 scans, the count after the last scan is the one in `SCANNER_LIMIT` and at least one scan is measured. Neither video is in `exclusions.csv`, and no scan of the run is dropped.
- The build fails when a run has fMRI but no event file or the reverse, when a scan falls in two videos, when any other video ends after the last scan (also by a part of a second), when bounds are not numbers or not positive, or when a run does not have 1134 columns.

## Limits

- The build checks the event times, the scan count and the parcel count of each run. A build of the whole release (participants 01, 02, 03, 05 and 06: 463 runs, 207,029 scans, 3,215 videos, 190,723 intervals, 2 partial videos with 46 unavailable intervals, no exclusions) gave the same values as a separate build of each participant, and its play and scan hours match the published Mario hours (80.4 and 85.7 hours in total). The decoding of the videos and the labels of controller actions and game events are not checked.
- A change of the parcel order in the source cannot be seen: the source file holds no parcel labels. The build keeps the order of the source.
- The videos are not read, not cut and not checked. No split into training and test sessions is made here.

## Super Mario Bros. 3

`Algonauts2027-mario3` is a separate data set with its own source folder (`sources/algonauts2027-mario3/mario3/`), output folder and loaders; nothing of it is shared with `Algonauts2027-mario`. The build reads `mario3/` with the rules above for scans, intervals, exclusions and the `runs.csv` and `partial_coverage.csv` tables, and adds these:

```python
scans = brainscore.load_dataset('Algonauts2027-mario3', 'sub-01')
intervals = brainscore.load_stimulus_set('Algonauts2027-mario3', 'sub-01')   # with level, marker, link, start_video
```

- Each video name must be `sub-XX_ses-NNN_task-mario3_run-NN_level-<level>_rep-<rep>_recording.mp4` of the participant, session and run of its event file. The level comes from that name. A different name, a Mario name or a video of another run is refused.
- Each `Repetition` with a video is one life. The event rows after it, up to the next `Repetition`, are its events. Each life must have exactly one `LevelStarted` or `LevelRestarted` event; a level marker before the first `Repetition` is refused. Other labels (actions, game events) are not read or compared with Mario.
- `lives.csv` has one row for each recorded life, also a life with no whole scan: its video, level, marker, `completed` (a `LevelCompleted` event), `link`, `start_video` and `intervals`. A start has link `start` and is its own start. A restart is `linked` to the start of an unbroken chain of lives of its level in its run. A `Missing file` repetition, a completion, a life of another level and the end of the run end the chain. A restart with no chain has link `unknown` and an empty `start_video`, and does not start a new chain. Its intervals are kept and usable like the others.
- Each interval row also has the `level`, `marker`, `link` and `start_video` of its life. `video_scan` starts at 0 in each video. No interval is dropped at the start of a video; a score that leaves out the first six intervals of each video does so itself.
- Four videos of level w6l5 run past the scanner limit of 600 scans (`SCANNER_LIMIT_MARIO3`). The build requires a run of 600 scans, the requested whole scans below, and the unavailable count of the release notes (`mario3/README.md`). Of each, only the measured scans are intervals; no scan is padded. Any other video that ends after the last scan stops the build.

| Participant, session, run, repetition | Requested scans (end left out) | Measured | Unavailable |
| --- | --- | ---: | ---: |
| 01, 016, 03, 002 | [470, 632) | 130 | 32 |
| 01, 017, 02, 002 | [553, 624) | 47 | 24 |
| 02, 019, 01, 002 | [495, 610) | 105 | 10 |
| 05, 002, 05, 001 | [360, 602) | 240 | 2 |

Limits of `Algonauts2027-mario3`:

- A build of the whole release gave 89 sessions, 332 runs, 113,463 scans, 94,264 intervals, 4,031 lives (1,574 starts and 2,457 restarts, of which 2,360 linked and 97 unknown), 358 missing videos and four partial videos with 68 unavailable intervals. All 128,667,042 values, the coordinates and the interval links matched a separate read of the source.
- No session phase (discovery or practice) and no attempt across a lost video is given: the event files have no field for them.
- The videos are not read, decoded or checked, and the parcel order cannot be seen in the source, as for Mario.
- The builder packages the data and does not evaluate models.

## Shinobi III

`Algonauts2027-shinobi` is a separate data set with its own source folder (`sources/algonauts2027-shinobi/shinobi/`), output folder and loaders. The build reads `shinobi/` with the rules above for scans, intervals, exclusions and the `runs.csv` and `partial_coverage.csv` tables, and adds these:

```python
scans = brainscore.load_dataset('Algonauts2027-shinobi', 'sub-01')
intervals = brainscore.load_stimulus_set('Algonauts2027-shinobi', 'sub-01')   # with level and stim_file
```

- Only participants 01, 02 and 06 are read. A time series file of another participant, of another game or an event folder with no time series stops the build.
- Each video name must be `sub-XX_ses-NNN_task-shinobi_run-NN_level-<level>_rep-<rep>_recording.mp4` of the participant, session and run of its event file. A video of another game, run, session or participant, a video of two repetitions and a run in two keys are refused.
- Each `Repetition` with a video is one play. No marker, controller action or game event is read, and no play is linked to another. A `Missing file` repetition is in `exclusions.csv` only.
- `plays.csv` has one row for each play, also a play with no whole scan: `participant`, `session`, `run`, `trial`, `video`, `level` (text, as in the video name: `1`, `4` or `5` in the release), `stim_file` (the source text) and `intervals`. Each interval row also has the `level` and `stim_file` of its play. `video_scan` starts at 0 in each video. No interval is dropped at the start of a video; a score that leaves out the first six intervals of each video does so itself.
- One video runs past the end of its run (`SCANNER_LIMIT_SHINOBI`): `sub-02_ses-013_task-shinobi_run-02_level-1_rep-002_recording.mp4` requests scans [337, 442), and the source run has 440 scans, not 600. Its 103 measured scans [337, 440) are intervals and `partial_coverage.csv` gives 2 unavailable. The build requires a run of 440 scans, these requested scans and this count, also when the video no longer runs past the end. Any other video that ends after the last scan stops the build. No scan is padded.

Limits of `Algonauts2027-shinobi`:

- A build of the whole release gave 35 sessions, 153 runs, 66,000 scans, 54,680 intervals, 484 plays, 114 missing videos and one partial video with 103 measured and 2 unavailable intervals. All 74,844,000 values, the source column order, the scan coordinates, the play identities and the intervals matched a separate read of the source.
- No session phase or split is given, and no interval is excluded. The videos are not read, decoded or checked, and the source holds no labels of the anatomical parcels, so their order cannot be seen, as for Mario.
- The builder packages the data and does not evaluate models.

## Rebuild

### Algonauts2027-mario

- Source: the Algonauts 2027 challenge data (Courtois NeuroMod), https://algonautsproject.com/2027/data.html; the page states the terms of use.
- Access: as the challenge page states (https://algonautsproject.com/2027/data.html); follow its access directions.
- Needs: h5py, pandas and xarray; one run in memory at a time and one session of output. One full build on a standard CPU, as an example: 36 s, 399 MiB peak memory, 1.02 GB of output (source size excluded).
- Command: `python -m brainscore.data package Algonauts2027-mario` with the source in `~/brainscore-data/sources/algonauts2027` (or `--source <folder>`): the release root with `mario/fmri/sub-XX_task-mario_space-MNI152NLin2009cAsym_atlas-cneuromod2026_desc-1134Parcels_timeseries.h5` (one array of scans x 1134 parcels for each `ses-NNN_run-NN`) and `mario/gamelogs/sub-XX/ses-NNN/game_events/sub-XX_ses-NNN_task-mario_run-NN_desc-annotated_events.tsv`; the play videos (`game_replays/`) are not read. Output (or `--output <new folder>`): the folder the benchmarks read, `$BRAINSCORE_DATA_HOME/algonauts2027-mario` (`~/brainscore-data/algonauts2027-mario` by default). A run into an output that exists is refused: to build again, delete the folder, then run the command again.
- Writes: `sub-XX/ses-NNN.nc` (every scan of each run, the 1134 parcels in source column order, `neuroid_id` the source column), `intervals.csv` (one row for each whole 1.49 s scan inside a play video: participant, session, run, scan, trial, video, the scan index inside the video and its start in the video), `exclusions.csv` (each repetition with no video file or no whole scan, with the reason), `partial_coverage.csv` (each video past the scanner limit: its measured intervals and the whole scans after the last scan) and `runs.csv` (the scan count of each run). No scan is dropped, no video is cut, and no split is made. Participants 01, 02, 03, 05 and 06; the build packages those that the source holds.
- Check: the printed counts; no sha1 is recorded for these files

### Algonauts2027-mario3

- Source: the Algonauts 2027 challenge data (Courtois NeuroMod), https://algonautsproject.com/2027/data.html; the page states the terms of use.
- Access: as the challenge page states (https://algonautsproject.com/2027/data.html); follow its access directions.
- Needs: h5py, pandas and xarray; one run in memory at a time and one session of output. One full build on a standard CPU, as an example: 39.59 s, 295 MiB peak memory, 0.571 GB of output (source data, download and verification excluded).
- Command: `python -m brainscore.data package Algonauts2027-mario3` with the source in `~/brainscore-data/sources/algonauts2027-mario3` (or `--source <folder>`): a folder with `mario3/fmri/sub-XX_task-mario3_space-MNI152NLin2009cAsym_atlas-cneuromod2026_desc-1134Parcels_timeseries.h5` (one array of scans x 1134 parcels for each `ses-NNN_run-NN`) and `mario3/gamelogs/sub-XX/ses-NNN/game_events/sub-XX_ses-NNN_task-mario3_run-NN_desc-annotated_events.tsv` of the release; the play videos are not read. Output (or `--output <new folder>`): the folder the benchmarks read, `$BRAINSCORE_DATA_HOME/algonauts2027-mario3` (`~/brainscore-data/algonauts2027-mario3` by default). A run into an output that exists is refused: to build again, delete the folder, then run the command again.
- Writes: the files of Algonauts2027-mario, from `mario3/`, and `lives.csv`: one row for each recorded life (a repetition with a video): its video, level, marker (`LevelStarted` or `LevelRestarted`), whether it completes the level, its link (`start`, `linked` or `unknown`), the video of its start (empty when unknown) and its interval count. `intervals.csv` also has the level, marker, link and start video of each interval. No scan is dropped, no video is cut, and no split, attempt across a lost video or phase is made. Participants 01, 02, 03, 05 and 06; the build packages those that the source holds.
- Check: the printed counts; no sha1 is recorded for these files

### Algonauts2027-shinobi

- Source: the Algonauts 2027 challenge data (Courtois NeuroMod), https://algonautsproject.com/2027/data.html; the page states the terms of use.
- Access: as the challenge page states (https://algonautsproject.com/2027/data.html); follow its access directions.
- Needs: h5py, pandas and xarray; one run in memory at a time and one session of output. One full build on a standard CPU, as an example: 20.287 s, 245 MiB peak memory, 0.330 GB of output (source data, transfer and verification excluded).
- Command: `python -m brainscore.data package Algonauts2027-shinobi` with the source in `~/brainscore-data/sources/algonauts2027-shinobi` (or `--source <folder>`): a folder with `shinobi/fmri/sub-XX_task-shinobi_space-MNI152NLin2009cAsym_atlas-cneuromod2026_desc-1134Parcels_timeseries.h5` (one array of scans x 1134 parcels for each `ses-NNN_run-NN`) and `shinobi/gamelogs/sub-XX/ses-NNN/game_events/sub-XX_ses-NNN_task-shinobi_run-NN_desc-annotated_events.tsv` of the release; the play videos are not read. Output (or `--output <new folder>`): the folder the benchmarks read, `$BRAINSCORE_DATA_HOME/algonauts2027-shinobi` (`~/brainscore-data/algonauts2027-shinobi` by default). A run into an output that exists is refused: to build again, delete the folder, then run the command again.
- Writes: the files of Algonauts2027-mario, from `shinobi/`, and `plays.csv`: one row for each recorded play (a repetition with a video): its video, level (text), source `stim_file` and interval count. `intervals.csv` also has the level and `stim_file` of each interval. No scan is dropped or padded, no video is cut, and no split, phase or link across videos is made. Participants 01, 02 and 06; the build packages those that the source holds.
- Check: the printed counts; no sha1 is recorded for these files

# Algonauts 2027: Super Mario Bros. fMRI

The Algonauts 2027 challenge releases Courtois NeuroMod fMRI of people who play video games. This plugin packages one game, Super Mario Bros., as one data set: `Algonauts2027-mario`. Each other game gets its own data set. No benchmark reads this data set yet.

Get the data as the challenge page states: https://algonautsproject.com/2027/data.html. Brain-Score hosts no copy.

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

## Rebuild

### Algonauts2027-mario

- Source: the Algonauts 2027 challenge data (Courtois NeuroMod), https://algonautsproject.com/2027/data.html; the page states the terms of use.
- Access: as the challenge page states (https://algonautsproject.com/2027/data.html); follow its access directions.
- Needs: h5py, pandas and xarray; one run in memory at a time and one session of output. One full build on a standard CPU, as an example: 36 s, 399 MiB peak memory, 1.02 GB of output (source size excluded).
- Command: `python -m brainscore.data package Algonauts2027-mario` with the source in `~/brainscore-data/sources/algonauts2027` (or `--source <folder>`): the release root with `mario/fmri/sub-XX_task-mario_space-MNI152NLin2009cAsym_atlas-cneuromod2026_desc-1134Parcels_timeseries.h5` (one array of scans x 1134 parcels for each `ses-NNN_run-NN`) and `mario/gamelogs/sub-XX/ses-NNN/game_events/sub-XX_ses-NNN_task-mario_run-NN_desc-annotated_events.tsv`; the play videos (`game_replays/`) are not read. Output (or `--output <new folder>`): the folder the benchmarks read, `$BRAINSCORE_DATA_HOME/algonauts2027-mario` (`~/brainscore-data/algonauts2027-mario` by default). A run into an output that exists is refused: to build again, delete the folder, then run the command again.
- Writes: `sub-XX/ses-NNN.nc` (every scan of each run, the 1134 parcels in source column order, `neuroid_id` the source column), `intervals.csv` (one row for each whole 1.49 s scan inside a play video: participant, session, run, scan, trial, video, the scan index inside the video and its start in the video), `exclusions.csv` (each repetition with no video file or no whole scan, with the reason), `partial_coverage.csv` (each video past the scanner limit: its measured intervals and the whole scans after the last scan) and `runs.csv` (the scan count of each run). No scan is dropped, no video is cut, and no split is made. Participants 01, 02, 03, 05 and 06; the build packages those that the source holds.
- Check: the printed counts; no sha1 is recorded for these files

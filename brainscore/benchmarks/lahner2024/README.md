# BOLD Moments fMRI benchmarks (Lahner et al. 2024)

Registered identifiers, version 2: `Lahner2024-fMRI-naturalistic`, `-naturalistic-visualROI`, `-naturalistic-frames`,
`-naturalistic-frames-visualROI`, `-naturalistic-multimodal`, `-naturalistic-multimodal-visualROI` and
`-naturalistic-multimodal-auditoryROI`.

Ten participants watched 3-second videos while they were scanned with fMRI (Lahner et al. 2024, Nature Communications
15:6241). A GLM gives one response for each video, participant and vertex of the fsaverage5 surface (20,484 vertices,
the left hemisphere first). The benchmark compares the model's response to each video with the mean response of the
ten participants.

## What it asks

- Input, one form for each identifier: the whole clip on `vision:video` (`-naturalistic`, `-visualROI`), or 3 frames of
  each clip on `vision:image` (`-frames`; at 0.5, 1.5 and 2.5 s, their responses averaged for each clip). The
  `-multimodal` identifiers send the clip, its frames and its sound (`vision:image`, `vision:video`, `audio`); a subject
  gets the streams it takes.
- Output: `neural:IT`; the `-multimodal` identifiers also ask for `neural:A1`. The whole-cortex identifiers predict every
  vertex from these regions.
- Trial memory: `none`.

## Data

- The responses: `load_dataset('Lahner2024-fMRI')`, hosted for the Brain-Score organization only, with no local build;
  see `brainscore/data/lahner2024/README.md`.
- The videos: the stimulus set `BOLDMoments`, hosted in the same way. The hosted files hold 1,026 of the 1,102 videos:
  933 of the 1,000 training-set videos and 93 of the 102 test-set videos.

## The score

One fit, as in the protocol of the data set: a scikit-learn ridge with the penalty fixed at 1, on the raw features, to
the mean of the ten participants for each video, fitted on the 933 training-set videos (each shown 3 times to a
participant). Pearson r of each vertex on the 93 test-set videos (each shown 10 times); no test-set video is in the fit.
The value is the median r over the vertices that count.

- Whole cortex (`-naturalistic`, `-frames`, `-multimodal`): every vertex; the raw median r, no ceiling.
- `-visualROI`: the vertices with a reliability of at least 0.3 on the training-set videos, chosen anywhere on the cortex, not by an atlas. The value is sign(m) m^2 / C: m the median r and C
  the median reliability of the same vertices on the test-set videos (`voxel_score`). The
  reliability is that of the mean over the ten participants, from the variance across them (`across_trial_variance`):
  a lower bound of the ceiling, so the score states an `interval`.
- `-multimodal-auditoryROI`: early auditory cortex, the lateral superior temporal gyrus and the planum, from the
  Destrieux atlas on fsaverage5 (nilearn downloads it at the first use); the raw median r.

The score keeps the r of each scored vertex in `unit_scores` (NaN where a vertex has none, with its reliability and
whether it counts), the rule of the value in `unit_rule`, the counts (`n_voxels_scored`, `n_voxels_excluded`) and the
fit (`fit`). The whole-cortex identifiers give all 20,484 vertices of fsaverage5. The `-visualROI` and `-auditoryROI`
identifiers give only the selected vertices; their `index` is their place among the 20,484, so they go back in place
before a surface plot. `region_score(score)` gives the value from the table.
[Whole-brain benchmarks](../../../docs/guides/whole_brain.md#see-it-on-the-brain) draws the table on the cortex
surface.

## Limits

- The target is the mean of the ten participants: the score describes the group, not one brain.
- The `-frames` identifiers show still frames: the model sees no motion and no order of events.
- The time-series class `Lahner2024BOLDMoments_timeresolved` (`benchmark_timeresolved.py`) is not registered: in the
  measurements of 2026-11-16 it did not separate trained models from the same models with random weights
  (`__init__.py`). Its visual-ROI vertices are chosen on the test-set videos (7,209 vertices), so its `-visualROI`
  score covers other vertices than this one.

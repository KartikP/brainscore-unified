# Preparing the macaque recordings

Turns the published recordings of Zhang et al. (2025) into the dataset that the neural predictivity benchmark reads. Steps 1 and 2 need numpy, scipy and Pillow only.

## Inputs

The recordings are at [osf.io/sdgkr](https://osf.io/sdgkr/) (CC BY 4.0). From there, take [`imageset/`](https://files.osf.io/v1/resources/sdgkr/providers/osfstorage/676335b62cc7fb43b8485489/?zip=) and the `cell list/` folders of [RM006](https://files.osf.io/v1/resources/sdgkr/providers/osfstorage/6763391acaa1107190ff21cb/?zip=) and [RM008](https://files.osf.io/v1/resources/sdgkr/providers/osfstorage/6763396194c7f7b5a9ff2436/?zip=). The neurons of the sessions used here are not on OSF itself but in two Box folders linked from its [wiki](https://osf.io/sdgkr/wiki/home/); on 15 December 2026 those links returned "404 not found".

Arrange the files like this:

```
<osf folder>/
    imageset/1001.bmp ...
    RM006/cell list/cell list ofc.txt, cell list vpa.txt
    RM008/cell list/cell list ofc.txt, cell list vpa.txt
<neuron folder>/
    RM006/m06cat246spk001a.mat ...      (also found in RM006/neurons/ or RM006/neurons sorted/)
    RM008/m08cat198spk001a.mat ...
```

Download the neurons of every session. Step 1 ranks the sessions by how many OFC and VPA units they have, so missing files would change which sessions are chosen.

## Run

```bash
bash brainscore/benchmarks/active_vision/prepare_neural_data/run_all.sh <osf folder> <neuron folder> <output folder>
```

| step | script | what it does |
|---|---|---|
| 1 | `step1_select_trials.py` | picks 7 sessions of monkey m06 and 8 of m08, and their correct search trials with at least two fixations; at most 1,000 per session |
| 2 | `step2_build_dataset.py` | draws the search scenes, cues and target masks; counts each unit's spikes between consecutive fixations |
| 3 | `step3_check_dataset.py` | compares the result with the paper: 15 sessions, 10,638 trials, 336 OFC and 881 VPA units |

Then move or link `<output folder>/dataset` to `$BRAINSCORE_DATA_HOME/active_vision/macaque`.

Steps 1 and 2 refuse to overwrite existing output, so use a new output folder for a new run.

## Output

- `trials.jsonl`: one line per trial, with its session, cue, fixations (degrees and 10 × 10 cell) and file names.
- `images/`: search scenes, cue displays and target masks.
- `neural_intervals/<session>/<trial>.npz`: `ofc_fixation_to_next_rate` and `vpa_fixation_to_next_rate` (fixations × units, spikes per second) with the unit names. Row *i* + 1 is the interval from the start of fixation *i* to the start of fixation *i* + 1.

## Where the code comes from

Steps 1 and 2 and `macaque_preprocessing/` were written by Aziz Ktari and are copied here. The only edits are marked `# avbench:`: the import path, and a configuration file of another tool that is now optional. On the same input they write the same files as the original scripts. They have been tested here on synthetic recordings in the published format, not on the real ones.

## Scoring

`neural/benchmark.py` holds the benchmark, `MacaqueSearchPredictivity(region)` for `OFC` or `VPA`. It is not registered: it has not been run on the real recordings. The fit is the one of the paper: PCA with 512 components and ridge with a penalty of 1e5, five folds of whole trials in each session, and the correlation of condition averages for each neuron.

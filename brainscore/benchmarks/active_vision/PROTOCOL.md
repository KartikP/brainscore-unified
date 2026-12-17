# Active vision benchmark: closed-loop protocol

This document answers the four questions the Brain-Score team asked: what the model receives at each step, how it returns fixation coordinates, when a trial ends, and how it is evaluated. The executable form is `protocol.py` and `environments/`; the environments follow the Brain-Score UMI v2 closed-loop contract (`reset() -> row`, `step(outputs) -> (row, reason)`), so `brainscore_core.streaming_helpers.environment_session` runs them as they are.

## 1. What the model receives at each step

One step is one row. A row has three entries.

| channel | payload |
|---|---|
| `vision:image` | path to the **full stimulus**, at native resolution, exactly as served in the source experiments (aspect-fit and zero-padded to the dataset frame). No retina or blur is applied. |
| `observation` | a mapping: `gaze_deg` (x, y), `gaze_px`, `step`, `max_steps`, `image_size_px`, `image_size_deg`, `px_per_deg`, `grid` (`{'n': 10, 'frame': 'image' or 'square'}`), `protocol`, `last_act_valid`, `last_act_clipped`, `answer_allowed`; on the first row also `cue_category` and `cue_image` |
| `instruction` | first row only: what the participants were told. This is the search category (COCO-Search18), the target-search instruction (Natural Design, Waldo; the target image is in `observation['cue_image']`), or the question (VQA) |

Gaze starts at the image centre, as in both source experiments.

**The model owns its retina.** In Brain-Score a model is a hypothesis about the whole system, including its front end. A model that does not foveate has no reason to move its eyes; that shows up in its behaviour (for example, answering at step 0), and the curves, scanpath and HSP metrics then score it as unlike humans. Adapting a model to the rows and acts (for a vision-language model: its prompts, chat format and the parsing of its text into acts) is the model's side, not the benchmark's.

Visual angle follows the source experiments:

| dataset | served frame (px) | display (deg) |
|---|---|---|
| COCO-Search18 | 1680 × 1050 | 54 × 35 |
| Natural Design | 1280 × 1024 | 40 × 32 |
| Waldo | 1280 × 1028 | 40 × 32 |
| AiR-D | square of side max(w, h), per trial | 30 × 30 |
| VQA-MHUG | square of side max(w, h), per trial | 26.2 × 11.5 |

Pixels per degree use the longer side: `max(w, h) / max(W_deg, H_deg)`.

## 2. How the model returns fixation coordinates

Exactly one act per row, on the `motor` channel:

```python
{'act': 'look',   'x': <deg>, 'y': <deg>}   # move gaze
{'act': 'answer', 'x': <deg>, 'y': <deg>}   # visual search: "the target is here"
{'act': 'answer', 'text': <str>}            # VQA
```

Coordinates are degrees of visual angle from the centre of the stimulus, with x pointing right and y pointing down.

Optional per-row outputs:

- `behavior:probabilities`: 100 values, the next-fixation distribution over the 10 × 10 grid, row-major. The grid is the one named in `observation['grid']`; `image` is the image split into 10 × 10 cells. HSP requires this output, and no other benchmark does.

**Answer policy.** An invalid act spends the step and leaves gaze where it was. Invalid acts include `None`, a malformed mapping, non-finite numbers, a VQA answer without text, a search answer without coordinates, and any answer in the fixate protocol. A look outside the stimulus is clipped to it and flagged. A run with more than 10 % invalid steps is flagged invalid in the score's `result_validity` attribute.

## 3. When a trial ends

| protocol | used for | ends `terminal` | ends `truncated` |
|---|---|---|---|
| `answer` (models that answer) | all five datasets | the model answers | after 15 steps |
| `fixate` (models that only look) | COCO-Search18 | a look lands on a target cell of the common 10 × 10 grid | after 8 fixations |
| `replay` (HSP) | COCO-Search18, Natural Design, AiR-D | after the participant's last fixation (at most 15 predictions) | — |

**Correctness.**

- **Visual search, answer protocol.** The answer is correct when the box of half-side 2° centred on the answered location contains at least one target-mask pixel. For COCO-Search18 the masks are the target bounding boxes.
- **Fixate protocol.** A fixation finds the target when the nearest cell of the 640 × 640 frame is a lenient target cell (a cell holding at least one target pixel).
- **VQA.** An answer is correct when its normalised form, after official VQA normalisation, equals a normalised ground-truth answer.

## 4. Evaluation

**Raw metrics** are the source projects' code, vendored with provenance headers (`_vendor/`).

**Normalisation** is new, because a Brain-Score benchmark needs one number:

`value = (raw − floor) / (ceiling − floor)`, clipped at 0 and not capped above 1.

- **ceiling:** human–human agreement, leave one participant out (model independent).
- **floor:** the uniform-chance subject run through the same closed loop. For the probability-mismatch metrics the floor is a subject that never answers. For HSP each metric's own chance subject is the floor, its map scored exactly as a model's map is (normalised, smoothed, scored): the flat map for NSS, AUC and LL, the centre-bias map for IG. A subject that returns that map scores 0.

For a lower-is-better metric (mismatch), the same formula puts the floor at 0 and humans at 1.

| family | raw metric | source |
|---|---|---|
| `multimatch` | mean of the MultiMatch shape, direction, length and position components against every participant on the trial; centre-normalised scanpaths truncated to 16 points | source `run_scansim_per_dataset.py` |
| `sequence_score` | Needleman–Wunsch agreement of MeanShift-cluster strings | same |
| `hsp_nss`, `hsp_auc`, `hsp_ll`, `hsp_ig` | the model's next-fixation map (smoothed, bandwidth 1 cell) scored at the participant's next fixation; LL is relative to uniform, IG to the centre bias | source `run_hsp_analysis.py` |
| `correct_mismatch`, `completed_mismatch` | Σ over steps 1..15 of \|model − mean human\| cumulative correct (completed) curve | source `performance_curve_analysis.py`, `collect_table1.py` |
| `saccade_jsd` | mean over five distributions (saccade direction, saccade amplitude, fixation eccentricity, joint amplitude × direction, direction change) of 1 − JSD/ln 2 against each participant, on the aligned grid. Horizontal/vertical variability and autocorrelation are reported, not scored | source `sfig4_5_saccades`, `fig3cd` |

Registered identifiers:

- `AV.<data>-<family>`, where `<data>` is `Chen2021.COCOSearch18`, `Zhang2018.NaturalDesign`, `Zhang2018.Waldo`, `Chen2020.AiRD` or `Sood2021.VQAMHUG`.
- `AV.Chen2021.COCOSearch18.fixate-{correct_mismatch,saccade_jsd}` for the `fixate` protocol.

The `hsp_*` families are not scored on Waldo and VQA-MHUG: there, participants do not predict each other's next fixation better than chance. That leaves 39 benchmarks.

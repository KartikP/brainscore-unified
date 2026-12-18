"""Closed-loop environment for visual search and VQA trials (UMI ``reset``/``step`` contract).

One environment object = one trial (one episode), as GridGame builds one environment per
episode. ``reset()`` returns the first row; ``step(outputs)`` takes the subject's outputs
(``{'motor': act, ...}``) and returns ``(row, reason)`` with reason ``None`` while the trial runs,
``'terminal'`` when it ends by the protocol's own rule and ``'truncated'`` at the step budget.

Rows (see PROTOCOL.md):

* ``vision:image`` - path to the served stimulus (full image, no retina applied; models own
  their retina).
* ``observation`` - gaze (deg and px), step index and budget, frame geometry, grid spec,
  validity of the last act; on the first row also the cue (``cue_image`` path for datasets
  where humans saw the target image, ``cue_category`` for COCO-Search18).
* ``instruction`` (first row only) - the search category or the question.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

from brainscore.benchmarks.active_vision.protocol import (ACT_ANSWER, ACT_INVALID, ACT_LOOK, END_TERMINAL, END_TRUNCATED,
                              MAX_FIXATIONS_FIXATE, MAX_STEPS_ANSWER, PROTOCOL_ANSWER,
                              PROTOCOL_FIXATE, TASK_VS, FixationActSpec, StepRecord,
                              Trial, TrialRun, jsonable_payload, parse_act)
from brainscore.benchmarks.active_vision import scoring
from brainscore.benchmarks.active_vision.metrics import grid_alignment


def _probabilities_from(outputs: Dict[str, Any]) -> Optional[np.ndarray]:
    p = outputs.get("behavior:probabilities") if isinstance(outputs, dict) else None
    if p is None:
        return None
    arr = np.asarray(getattr(p, "values", p), dtype=float).reshape(-1)
    if arr.size != 100 or not np.all(np.isfinite(arr)):
        return None
    return arr.reshape(10, 10)


class ActiveVisionEnvironment:
    """Visual search (answer or fixate protocol) and VQA (answer protocol)."""

    def __init__(self, trial: Trial, protocol: str = PROTOCOL_ANSWER, max_steps: Optional[int] = None):
        if protocol == PROTOCOL_FIXATE and trial.task != TASK_VS:
            raise ValueError("the fixate protocol is defined for visual search only")
        if protocol not in (PROTOCOL_ANSWER, PROTOCOL_FIXATE):
            raise ValueError(f"unknown protocol {protocol!r}")
        self.trial = trial
        self.protocol = protocol
        self.max_steps = int(max_steps if max_steps is not None else
                             (MAX_STEPS_ANSWER if protocol == PROTOCOL_ANSWER else MAX_FIXATIONS_FIXATE))
        self.grid_frame = "image" if protocol == PROTOCOL_ANSWER else "square"
        self._mask = None
        self._lenient = None
        self.run: Optional[TrialRun] = None

    # --- UMI optional specs -------------------------------------------------------------
    def action_spec(self):
        return FixationActSpec(self.trial.task)

    # --- helpers --------------------------------------------------------------------------
    @property
    def mask(self) -> Optional[np.ndarray]:
        if self._mask is None and self.trial.target_mask_path:
            f = self.trial.frame
            self._mask = scoring.load_target_mask(self.trial.target_mask_path, f.width, f.height)
        return self._mask

    def _row(self, first: bool, last_valid: bool = True, last_clipped: bool = False) -> Dict[str, Any]:
        f = self.trial.frame
        gaze_deg = f.px_to_deg(self._gaze)
        obs: Dict[str, Any] = {
            "dataset": self.trial.dataset, "trial_id": self.trial.trial_id, "task": self.trial.task,
            "protocol": self.protocol, "step": self._step, "max_steps": self.max_steps,
            "gaze_deg": (float(gaze_deg[0]), float(gaze_deg[1])),
            "gaze_px": (float(self._gaze[0]), float(self._gaze[1])),
            "image_size_px": f.size, "image_size_deg": f.size_deg, "px_per_deg": f.ppd,
            "grid": {"n": 10, "frame": self.grid_frame},
            "last_act_valid": bool(last_valid), "last_act_clipped": bool(last_clipped),
            "answer_allowed": self.protocol == PROTOCOL_ANSWER,
        }
        row: Dict[str, Any] = {"vision:image": self._image, "observation": obs}
        if first:
            obs["cue_category"] = self.trial.cue_category
            obs["cue_image"] = self.trial.cue_image_path
            row["instruction"] = self.trial.instruction
        return row

    # --- UMI contract ---------------------------------------------------------------------
    def reset(self, seed=None, **_):
        t = self.trial
        from brainscore.benchmarks.active_vision.data import served_image_path
        self._image = served_image_path(t)
        self._gaze: Tuple[float, float] = tuple(float(v) for v in t.frame.start_px)
        self._step = 0
        self._done = False
        self.run = TrialRun(dataset=t.dataset, trial_id=t.trial_id, trial_key=t.trial_key, task=t.task,
                            protocol=self.protocol, frame=t.frame)
        if self.protocol == PROTOCOL_FIXATE:
            square = t.metadata.get("square_mask_path")
            self._lenient = (grid_alignment.lenient_map_square(square) if square
                             else grid_alignment.lenient_map(self.mask, t.frame))
        return self._row(first=True)

    def step(self, outputs: Dict[str, Any]):
        if self._done:
            raise RuntimeError("step() after the trial ended")
        t, run = self.trial, self.run
        payload = outputs.get("motor") if isinstance(outputs, dict) else None
        act = parse_act(payload, t.task, t.frame)
        if act["act"] == ACT_ANSWER and self.protocol == PROTOCOL_FIXATE:
            act = {"act": ACT_INVALID, "reason": "answer_not_allowed_in_fixate_protocol"}
        rec = StepRecord(step=self._step, act=act["act"], gaze_px=self._gaze, reason=act.get("reason"),
                         prob_map=_probabilities_from(outputs), motor=jsonable_payload(payload))
        reason = None
        clipped = False
        if act["act"] == ACT_LOOK:
            raw = (act["x_px"], act["y_px"])
            if self.protocol == PROTOCOL_ANSWER:
                new = t.frame.clip_px(raw)  # source continuous action space: int pixels, clipped
                clipped = abs(new[0] - raw[0]) > 0.5 or abs(new[1] - raw[1]) > 0.5
            else:
                new = t.frame.clip_px_square(raw)  # grid frame: the padded square
                clipped = (new[0], new[1]) != (raw[0], raw[1])
            rec.fixation_px = (float(new[0]), float(new[1]))
            rec.clipped = clipped
            self._gaze = rec.fixation_px
            run.steps.append(rec)
            if self.protocol == PROTOCOL_FIXATE and grid_alignment.cell_hits(
                    grid_alignment.nearest_cell(grid_alignment.to_grid_frame(new, t.frame))[0], self._lenient):
                run.found_at = run.n_fixations
                run.correct = True
                reason = END_TERMINAL
        elif act["act"] == ACT_ANSWER:
            run.steps.append(rec)
            run.answered = True
            if t.task == TASK_VS:
                run.answer_px = t.frame.clip_px((act["x_px"], act["y_px"]))
                run.correct = scoring.vs_answer_correct(run.answer_px, self.mask, t.frame)
            else:
                run.answer_text = act["text"]
                run.correct = scoring.vqa_answer_correct(act["text"], t.gt_answers, t.dataset)
            reason = END_TERMINAL
        else:
            run.steps.append(rec)
        self._step += 1
        if reason is None and self._step >= self.max_steps:
            reason = END_TRUNCATED
        if reason is not None:
            self._done = True
            run.end_reason = reason
        return self._row(first=False, last_valid=act["act"] != ACT_INVALID, last_clipped=clipped), reason

    def close(self):
        pass

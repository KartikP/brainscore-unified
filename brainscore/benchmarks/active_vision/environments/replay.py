"""Human-scanpath replay for human scanpath prediction (HSP).

The model is conditioned on one participant's fixation history and, at every row, returns a
probability distribution over the 10x10 image grid for the participant's *next* fixation
(``behavior:probabilities``, 100 values, row-major). Its ``motor`` act, if any, is recorded and
ignored: gaze follows the participant.

Sequence (one shared definition for feeding and scoring; see README.md):
``hf = hsp_sequence_px(participant)`` - mapped into the served frame, centre-normalised,
snapped to the image grid with consecutive repeats pooled; ``hf[0]`` is the centre cell.
Row 0 shows the stimulus with gaze at the image centre (as the source HSP runner does); row ``k``
(k >= 1) has gaze at ``hf[k]``. The map returned at row ``k`` is scored against ``hf[k + 1]``.
The episode has ``min(len(hf) - 1, max_predictions)`` rows (source: HSP_max_fixations = 15).
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from brainscore.benchmarks.active_vision.environments.search import _probabilities_from
from brainscore.benchmarks.active_vision.protocol import (ACT_INVALID, END_TERMINAL, PROTOCOL_REPLAY, FixationActSpec, StepRecord,
                              Trial, TrialRun, jsonable_payload, parse_act)

MAX_PREDICTIONS = 15


class HumanReplayEnvironment:
    def __init__(self, trial: Trial, sequence_px: np.ndarray, subject_id: str, repeat_idx: int = 0,
                 max_predictions: int = MAX_PREDICTIONS):
        self.trial = trial
        self.sequence_px = np.asarray(sequence_px, dtype=float).reshape(-1, 2)
        self.subject_id = str(subject_id)
        self.repeat_idx = int(repeat_idx)
        self.n_rows = int(min(max(len(self.sequence_px) - 1, 0), max_predictions))
        self.run: Optional[TrialRun] = None

    def action_spec(self):
        return FixationActSpec(self.trial.task)

    def _row(self, first: bool) -> Dict[str, Any]:
        f = self.trial.frame
        g = self._gaze
        gd = f.px_to_deg(g)
        obs = {"dataset": self.trial.dataset, "trial_id": self.trial.trial_id, "task": self.trial.task,
               "protocol": PROTOCOL_REPLAY, "step": self._k, "max_steps": self.n_rows,
               "gaze_deg": (float(gd[0]), float(gd[1])), "gaze_px": (float(g[0]), float(g[1])),
               "image_size_px": f.size, "image_size_deg": f.size_deg, "px_per_deg": f.ppd,
               "grid": {"n": 10, "frame": "image"}, "answer_allowed": False,
               "replay": True, "predict": "probability of the next fixation over the 10x10 image grid"}
        row: Dict[str, Any] = {"vision:image": self._image, "observation": obs}
        if first:
            obs["cue_category"] = self.trial.cue_category
            obs["cue_image"] = self.trial.cue_image_path
            row["instruction"] = self.trial.instruction
        return row

    def reset(self, seed=None, **_):
        t = self.trial
        from brainscore.benchmarks.active_vision.data import served_image_path
        self._image = served_image_path(t)
        self._k = 0
        self._gaze = tuple(float(v) for v in t.frame.start_px)
        self.run = TrialRun(dataset=t.dataset, trial_id=t.trial_id, trial_key=t.trial_key, task=t.task,
                            protocol=PROTOCOL_REPLAY, frame=t.frame, replay_subject=self.subject_id,
                            extra={"repeat_idx": self.repeat_idx,
                                   "sequence_px": self.sequence_px.tolist()})
        if self.n_rows == 0:
            self.run.end_reason = END_TERMINAL
            return self._row(first=True), END_TERMINAL
        return self._row(first=True)

    def step(self, outputs: Dict[str, Any]):
        payload = outputs.get("motor") if isinstance(outputs, dict) else None
        act = parse_act(payload, self.trial.task, self.trial.frame) if payload is not None else {"act": ACT_INVALID}
        self.run.steps.append(StepRecord(step=self._k, act=act["act"], gaze_px=self._gaze,
                                         prob_map=_probabilities_from(outputs), motor=jsonable_payload(payload)))
        self._k += 1
        self._gaze = (float(self.sequence_px[self._k][0]), float(self.sequence_px[self._k][1]))
        reason = END_TERMINAL if self._k >= self.n_rows else None
        if reason:
            self.run.end_reason = reason
        return self._row(first=False), reason

    def close(self):
        pass

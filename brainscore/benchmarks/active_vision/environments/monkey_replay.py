"""Replay of a monkey's fixations during free-gaze visual search (Zhang et al. 2025), for neural
predictivity.

The Brain-Score team's description: "for neural evaluation, we can replay the monkey's fixations to
the model and compare model activity with recorded neural responses". One episode = one trial:

* row ``i`` (i = 0 .. n-2) shows the search scene with gaze on the monkey's retained fixation ``i``
  (``observation.gaze_deg`` / ``gaze_px``); the first row also carries the cue (``instruction`` = the
  cue category, ``observation.cue_image`` = the cue display the monkey saw);
* the subject reports its activity on ``neural:<region>`` at every row; its ``motor`` output is
  recorded and ignored (gaze follows the monkey);
* the episode ends (``terminal``) after row n-2: the activity after the last-but-one fixation is the
  last one with a recorded "next" interval. Trials end at the first target identification (the
  collaborator's trial preparation).

The pairing with neural responses, the conditions and the metric are in ``neural.predictivity``.
Trials come from the collaborator's prepared dataset (``neural.monkey``).
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from brainscore.benchmarks.active_vision.protocol import ACT_INVALID, END_TERMINAL, FixationActSpec, StepRecord, Trial, TrialRun, parse_act, \
    jsonable_payload

PROTOCOL_MONKEY_REPLAY = "monkey_replay"


class MonkeyReplayEnvironment:
    def __init__(self, trial: Trial, fixations_px: np.ndarray):
        self.trial = trial
        self.fixations_px = np.asarray(fixations_px, dtype=float).reshape(-1, 2)
        self.n_rows = max(len(self.fixations_px) - 1, 0)
        self.run: Optional[TrialRun] = None

    def action_spec(self):
        return FixationActSpec(self.trial.task)

    def _row(self, first: bool) -> Dict[str, Any]:
        f = self.trial.frame
        g = self.fixations_px[self._k]
        gd = f.px_to_deg(g)
        obs = {"dataset": self.trial.dataset, "trial_id": self.trial.trial_id, "task": self.trial.task,
               "protocol": PROTOCOL_MONKEY_REPLAY, "step": self._k, "max_steps": self.n_rows,
               "gaze_deg": (float(gd[0]), float(gd[1])), "gaze_px": (float(g[0]), float(g[1])),
               "image_size_px": f.size, "image_size_deg": f.size_deg, "px_per_deg": f.ppd,
               "grid": {"n": 10, "frame": "image"}, "answer_allowed": False, "replay": True}
        row: Dict[str, Any] = {"vision:image": self.trial.image_path, "observation": obs}
        if first:
            obs["cue_category"] = self.trial.cue_category
            obs["cue_image"] = self.trial.cue_image_path
            row["instruction"] = self.trial.instruction
        return row

    def reset(self, seed=None, **_):
        t = self.trial
        self._k = 0
        self.run = TrialRun(dataset=t.dataset, trial_id=t.trial_id, trial_key=t.trial_key, task=t.task,
                            protocol=PROTOCOL_MONKEY_REPLAY, frame=t.frame,
                            extra={"fixations_px": self.fixations_px.tolist(), **t.metadata.get("run_extra", {})})
        if self.n_rows == 0:
            self.run.end_reason = END_TERMINAL
            return self._row(first=True), END_TERMINAL
        return self._row(first=True)

    def step(self, outputs: Dict[str, Any]):
        payload = outputs.get("motor") if isinstance(outputs, dict) else None
        act = parse_act(payload, self.trial.task, self.trial.frame) if payload is not None else {"act": ACT_INVALID}
        g = self.fixations_px[self._k]
        self.run.steps.append(StepRecord(step=self._k, act=act["act"], gaze_px=(float(g[0]), float(g[1])),
                                         motor=jsonable_payload(payload)))
        self._k += 1
        reason = END_TERMINAL if self._k >= self.n_rows else None
        if reason:
            self.run.end_reason = reason
            return self._row(first=False) if self._k < len(self.fixations_px) else None, reason
        return self._row(first=False), reason

    def close(self):
        pass

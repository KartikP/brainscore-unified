"""The closed-loop protocol: what a model receives each step, how it answers, when a trial ends.

This module is the executable form of PROTOCOL.md. It has no Brain-Score import; the
environments in ``environments`` follow UMI's plain ``reset()`` / ``step()`` contract.

One step = one row sent to the model and exactly one act back on the ``motor`` channel:

* ``{'act': 'look', 'x': <deg>, 'y': <deg>}`` - move gaze. Degrees of visual angle from the
  centre of the served stimulus, x rightward, y downward.
* ``{'act': 'answer', 'x': <deg>, 'y': <deg>}`` - visual search: "the target is here".
* ``{'act': 'answer', 'text': <str>}`` - VQA answer.

Anything else (None, a malformed mapping, non-finite numbers, a VQA answer without text, a
visual-search answer without coordinates, any act in a replay) is an **invalid act**: the step
is spent and gaze stays where it was (the source code's behaviour on unparseable output).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from brainscore.benchmarks.active_vision.geometry import StimulusFrame

TASK_VS = "visual_search"
TASK_VQA = "vqa"

PROTOCOL_ANSWER = "answer"      # answer protocol: the trial ends when the model answers
PROTOCOL_FIXATE = "fixate"      # fixate protocol: the trial ends when a fixated grid cell holds the target
PROTOCOL_REPLAY = "replay"      # HSP: human (or monkey) fixations are replayed, motor ignored

ACT_LOOK = "look"
ACT_ANSWER = "answer"
ACT_INVALID = "invalid"

END_TERMINAL = "terminal"
END_TRUNCATED = "truncated"

MAX_STEPS_ANSWER = 15           # as in the paper (max_steps=15)
MAX_FIXATIONS_FIXATE = 8        # as in the source
ANSWER_RADIUS_DEG = 2.0         # half the side of the box around an answer
INVALID_RESULT_FRACTION = 0.10  # GridGame convention: > 10 % invalid steps flags the result

ANSWER_POLICY = (
    "An act that is not a valid look/answer for the task (None, malformed, non-finite, a VQA "
    "answer without text, a visual-search answer without coordinates) spends the step and leaves "
    "gaze where it was. Looks outside the stimulus are clipped to it and flagged. A trial cut off "
    "at the step budget without an answer counts as not completed and not correct. A run with more "
    "than 10 percent invalid steps is flagged invalid.")


@dataclass
class Trial:
    """One benchmark trial: everything the environment needs, nothing model-specific."""
    dataset: str
    trial_id: str            # unique within the dataset
    trial_key: str           # key shared with the human data (source ``_trial_canonical_key``)
    task: str                # TASK_VS or TASK_VQA
    image_path: str          # original image on disk
    frame: StimulusFrame     # served frame (size after aspect-fit padding) + display degrees
    instruction: str         # what humans were told: the search category or the question
    cue_category: Optional[str] = None
    cue_image_path: Optional[str] = None   # target image humans saw (Natural Design, Waldo)
    target_mask_path: Optional[str] = None
    gt_answers: Optional[List[str]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


def parse_act(payload: Any, task: str, frame: StimulusFrame) -> Dict[str, Any]:
    """Classify one ``motor`` payload. Never raises: invalid payloads come back as ACT_INVALID."""
    if not isinstance(payload, dict):
        return {"act": ACT_INVALID, "reason": "not_a_mapping"}
    kind = payload.get("act")
    if kind == ACT_LOOK or (kind == ACT_ANSWER and task == TASK_VS):
        try:
            x, y = float(payload["x"]), float(payload["y"])
        except (KeyError, TypeError, ValueError):
            return {"act": ACT_INVALID, "reason": f"{kind}_without_xy"}
        if not (math.isfinite(x) and math.isfinite(y)):
            return {"act": ACT_INVALID, "reason": "non_finite_xy"}
        px = frame.deg_to_px((x, y))
        return {"act": kind, "x_deg": x, "y_deg": y, "x_px": float(px[0]), "y_px": float(px[1])}
    if kind == ACT_ANSWER and task == TASK_VQA:
        text = payload.get("text")
        if not isinstance(text, str):
            return {"act": ACT_INVALID, "reason": "answer_without_text"}
        return {"act": ACT_ANSWER, "text": text}
    return {"act": ACT_INVALID, "reason": f"unknown_act:{kind!r}"}


class FixationActSpec:
    """UMI action specification (``validate`` + ``describe``) for the ``motor`` channel.

    It accepts every payload unchanged: UMI fails the whole episode when a spec rejects an
    action, while this benchmark's answer policy is that an invalid act spends one step.
    The environment classifies the act (``parse_act``) and records invalid ones.
    """

    def __init__(self, task: str):
        self.task = task

    def validate(self, value):
        return value

    def describe(self):
        answer = ({"act": "answer", "x": "deg", "y": "deg"} if self.task == TASK_VS
                  else {"act": "answer", "text": "str"})
        return {"kind": "active_vision_act", "frame": "stimulus_center_x_right_y_down",
                "units": "degrees of visual angle",
                "forms": [{"act": "look", "x": "deg", "y": "deg"}, answer],
                "answer_policy": ANSWER_POLICY}


# --------------------------------------------------------------------------------------
# What a run produces (one TrialRun per episode); the metrics read only these.
# --------------------------------------------------------------------------------------

@dataclass
class StepRecord:
    step: int                                   # 0-based model response index
    act: str                                    # ACT_LOOK / ACT_ANSWER / ACT_INVALID
    gaze_px: Tuple[float, float]                # gaze when the row was sent
    fixation_px: Optional[Tuple[float, float]] = None   # new gaze after a look (clipped)
    clipped: bool = False
    reason: Optional[str] = None                # why an act was invalid
    prob_map: Optional[np.ndarray] = None       # (10, 10) next-fixation distribution, if given
    motor: Any = None                           # the motor payload as sent (JSON-safe copy), for replay


@dataclass
class TrialRun:
    """Outcome of one episode."""
    dataset: str
    trial_id: str
    trial_key: str
    task: str
    protocol: str
    frame: StimulusFrame
    steps: List[StepRecord] = field(default_factory=list)
    end_reason: Optional[str] = None
    answered: bool = False
    answer_px: Optional[Tuple[float, float]] = None
    answer_text: Optional[str] = None
    correct: bool = False
    found_at: Optional[int] = None     # fixate protocol: fixation index (1-based) that hit the target
    replay_subject: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def fixations_px(self) -> np.ndarray:
        """(N, 2) fixations the model made (valid looks), excluding the initial centre."""
        pts = [s.fixation_px for s in self.steps if s.act == ACT_LOOK and s.fixation_px is not None]
        return np.asarray(pts, dtype=float).reshape(-1, 2)

    @property
    def n_fixations(self) -> int:
        return int(self.fixations_px.shape[0])

    @property
    def n_invalid(self) -> int:
        return sum(1 for s in self.steps if s.act == ACT_INVALID)

    @property
    def terminal_step(self) -> Optional[int]:
        """Fixation count at which the model chose to stop (None if cut off) - source convention."""
        if self.protocol == PROTOCOL_FIXATE:
            return self.found_at
        return self.n_fixations if self.answered else None

    @property
    def found_at_step(self) -> Optional[int]:
        if self.protocol == PROTOCOL_FIXATE:
            return self.found_at
        return self.n_fixations if (self.answered and self.correct) else None

    def to_json(self) -> Dict[str, Any]:
        d = asdict(self)
        d["frame"] = {"width": self.frame.width, "height": self.frame.height,
                      "display_deg": list(self.frame.display_deg)}
        for s in d["steps"]:
            if s["prob_map"] is not None:
                s["prob_map"] = np.asarray(s["prob_map"]).tolist()
        return d

    @classmethod
    def from_json(cls, d: Dict[str, Any]) -> "TrialRun":
        d = dict(d)
        fr = d.pop("frame")
        frame = StimulusFrame(int(fr["width"]), int(fr["height"]), tuple(fr["display_deg"]))
        steps = []
        for s in d.pop("steps"):
            s = dict(s)
            if s.get("prob_map") is not None:
                s["prob_map"] = np.asarray(s["prob_map"], dtype=float)
            for k in ("gaze_px", "fixation_px"):
                if s.get(k) is not None:
                    s[k] = tuple(s[k])
            steps.append(StepRecord(**s))
        if d.get("answer_px") is not None:
            d["answer_px"] = tuple(d["answer_px"])
        return cls(frame=frame, steps=steps, **d)


def jsonable_payload(payload: Any) -> Any:
    """JSON-safe copy of a motor payload (kept on the StepRecord so a run can be replayed exactly)."""
    if payload is None or isinstance(payload, (bool, int, float, str)):
        return payload
    if isinstance(payload, dict):
        out = {}
        for k, v in payload.items():
            if isinstance(v, (np.floating, np.integer)):
                v = v.item()
            out[str(k)] = v if (v is None or isinstance(v, (bool, int, float, str))) else repr(v)
        return out
    return repr(payload)


def result_validity(runs: List[TrialRun]) -> Dict[str, Any]:
    n_steps = sum(len(r.steps) for r in runs)
    n_invalid = sum(r.n_invalid for r in runs)
    frac = (n_invalid / n_steps) if n_steps else 0.0
    return {"n_steps": n_steps, "n_invalid_steps": n_invalid, "invalid_fraction": frac,
            "result_validity": "valid" if frac <= INVALID_RESULT_FRACTION else "invalid"}

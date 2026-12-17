"""Cumulative correct / completed curves and the probability-mismatch metrics.

Port of the source code's curve pipeline (``analysis/performance_curve_analysis.py``,
``analysis/finished_curve_analysis.py``, ``analysis/human_scanpath_loaders.py``,
``collect_table1.py``):

* Model, per trial: ``terminal = n_fixations`` if the model answered (else None) and
  ``found_at = n_fixations`` if it answered correctly (else None). ``n_fixations`` counts valid
  looks; a model that answers without moving its eyes has terminal 0 and counts from step 1.
* Correct curve ``c(k) = P(found_at <= k)``; completed curve ``f(k) = P(terminal <= k)``,
  k = 1..15, over all trials.
* Humans: per (subject, trial) ``terminal`` = number of fixations (VS: after the forced
  initial centre fixation, in the served frame; VQA: the recorded fixation count) and
  ``found_at = terminal`` if the participant was correct. Correct curve: mean over subjects
  of repeat-aware per-subject curves; completed curve: mean of per-subject curves.
* Correct (Completed) Probability Mismatch = sum_k |c_model(k) - c_human(k)| (probabilities).

Fixate protocol: the model's ``found_at`` is the first fixation whose square-grid cell
holds the target and nothing is "answered"; humans are aligned the same way
(``metrics.grid_alignment``).
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from brainscore.benchmarks.active_vision._vendor.vlm import human_scanpath_loaders as hsl
from brainscore.benchmarks.active_vision._vendor.vlm.sb_metrics import compute_prob_mismatch
from brainscore.benchmarks.active_vision.protocol import TASK_VQA, TrialRun

MAX_X = 15


def model_curves(runs: Sequence[TrialRun], max_x: int = MAX_X) -> Dict[str, np.ndarray]:
    """{'correct': (max_x,), 'completed': (max_x,)} as fractions (source ``_model_curve_values`` / 100)."""
    n = len(runs)
    ks = np.arange(1, max_x + 1)
    if n == 0:
        z = np.zeros(max_x)
        return {"correct": z, "completed": z}
    found = np.array([np.inf if r.found_at_step is None else r.found_at_step for r in runs], dtype=float)
    term = np.array([np.inf if r.terminal_step is None else r.terminal_step for r in runs], dtype=float)
    return {"correct": (found[None, :] <= ks[:, None]).sum(1) / n,
            "completed": (term[None, :] <= ks[:, None]).sum(1) / n}


def _human_pairs(dataset: str, trial_keys: Iterable[str], task: str,
                 served_size: Dict[str, Tuple[int, int]]) -> List[Tuple[str, str, Optional[int], int]]:
    """(subject, trial_key, found_at_or_None, terminal) for every human trial on ``trial_keys``.

    VS: ``compute_human_vs_curves`` (whole-scanpath mode): fixations mapped into the served frame
    (the count is unchanged by the mapping) and the dataset's correctness flag. VQA:
    ``compute_human_vqa_curves``: the recorded fixation count, trials without a flag skipped.
    """
    from brainscore.benchmarks.active_vision.humans import load_humans
    keys = set(trial_keys)
    out = []
    for ht in load_humans(dataset):
        if ht.trial_key not in keys:
            continue
        if task == TASK_VQA:
            if ht.is_correct is None:
                continue
            terminal = max(1, int(ht.fixation_count))
        else:
            if ht.xy.shape[0] == 0:
                continue
            terminal = int(ht.xy.shape[0])
        ic = bool(ht.is_correct) if ht.is_correct is not None else False
        out.append((ht.subject_id, ht.trial_key, terminal if ic else None, terminal))
    return out


def human_curves(pairs, task: str, max_x: int = MAX_X, exclude_subject: Optional[str] = None
                 ) -> Dict[str, np.ndarray]:
    """Mean human curves (fractions). ``pairs`` from ``_human_pairs``."""
    per_trial: Dict[str, Dict[str, list]] = {}
    flat: Dict[str, list] = {}
    for subj, key, found_at, term in pairs:
        if subj == exclude_subject:
            continue
        per_trial.setdefault(subj, {}).setdefault(key, []).append((found_at, term))
        flat.setdefault(subj, []).append((found_at, term))
    if task == TASK_VQA:
        correct, _, _ = hsl._per_subject_curve(flat, max_x, "found")
    else:
        correct, _, _ = hsl._repeat_aware_subject_curve(per_trial, max_x, "found")
    completed, _, _ = hsl._per_subject_curve({s: [(None, t) for (_f, t) in v] for s, v in flat.items()},
                                             max_x, "finished")
    return {"correct": np.asarray(correct) / 100.0, "completed": np.asarray(completed) / 100.0,
            "n_subjects": len(flat)}


def subject_curves(pairs, task: str, max_x: int = MAX_X) -> Dict[str, Dict[str, np.ndarray]]:
    subjects = sorted({p[0] for p in pairs})
    return {s: human_curves([p for p in pairs if p[0] == s], task, max_x) for s in subjects}


def probability_mismatch(model: np.ndarray, human: np.ndarray) -> float:
    return float(compute_prob_mismatch(np.asarray(model, float), np.asarray(human, float)))


def human_between_mismatch(pairs, task: str, max_x: int = MAX_X) -> Dict[str, float]:
    """Leave-one-subject-out reference: each participant's curve vs the mean of the others."""
    out = {"correct": [], "completed": []}
    for s, cur in subject_curves(pairs, task, max_x).items():
        rest = human_curves(pairs, task, max_x, exclude_subject=s)
        if rest["n_subjects"] == 0:
            continue
        for m in out:
            out[m].append(probability_mismatch(cur[m], rest[m]))
    return {m: float(np.mean(v)) if v else float("nan") for m, v in out.items()}

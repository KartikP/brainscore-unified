"""MultiMatch and Sequence Score between model and human scanpaths on the same trials.

Port of ``analysis/scanpath_similarity/run_scansim_per_dataset.py`` (source code):

* Scanpaths in the served frame (no grid), centre-normalised: a leading fixation within 5 % of
  the centre is dropped and the image centre prepended (``normalize_scanpath_with_center``).
  Model trials without a single look are skipped (``extract_model_scanpaths``).
* Truncation to ``max_step = max_steps + 1 = 16`` points (the prepended centre + 15).
* MultiMatch (vendored Wagner implementation, ``sb_metrics.multimatch``): shape, direction,
  length, position (duration dropped). Per model trial: mean over all humans on that trial;
  then mean over trials. Human-between: each human vs the other subjects on the trial.
* Sequence Score (Yang et al., 2020): per trial, MeanShift clusters of all human fixations
  (``clustering.build_clusters``); scanpaths become cluster strings, compared with
  Needleman-Wunsch (``nw_matching``) against every human string. Human-between excludes
  strings identical to the predicted one (the source's self-exclusion rule).
"""
from __future__ import annotations

from typing import Any, Dict, List, Sequence

import numpy as np

from brainscore.benchmarks.active_vision._vendor.vlm import clustering as clust_mod
from brainscore.benchmarks.active_vision._vendor.vlm import sb_metrics as M
from brainscore.benchmarks.active_vision.humans import load_humans, normalize_scanpath_with_center, scanpath_px
from brainscore.benchmarks.active_vision.protocol import TrialRun

MAX_STEP = 16
MM_COMPONENTS = ("shape", "direction", "length", "position")


def _record(xy: np.ndarray, name: str, subject: str, size) -> Dict[str, Any]:
    return {"name": name, "subject": subject, "task": "", "key": f"test-freeview--{name}",
            "X": [float(v) for v in xy[:, 0]], "Y": [float(v) for v in xy[:, 1]],
            "image_size": [int(size[0]), int(size[1])]}


def model_records(runs: Sequence[TrialRun]) -> List[Dict[str, Any]]:
    out = []
    for r in runs:
        fx = r.fixations_px
        if fx.shape[0] == 0:
            continue
        out.append(_record(normalize_scanpath_with_center(fx, r.frame.size), r.trial_key,
                           "model", r.frame.size))
    return out


def human_records(dataset: str, sizes: Dict[str, Sequence[int]]) -> List[Dict[str, Any]]:
    out = []
    for ht in load_humans(dataset):
        if ht.trial_key not in sizes or ht.xy.shape[0] == 0:
            continue
        size = tuple(int(v) for v in sizes[ht.trial_key])
        rec = _record(scanpath_px(ht, size), ht.trial_key, ht.subject_id, size)
        rec["repeat_idx"] = int(getattr(ht, "repeat_idx", 0) or 0)
        out.append(rec)
    return out


def _trunc(sp, n):
    k = min(len(sp["X"]), n)
    return {**sp, "X": list(sp["X"])[:k], "Y": list(sp["Y"])[:k]}


def _mm_one(p, cands, max_step):
    pt = _trunc(p, max_step)
    W, H = p["image_size"]
    return np.mean([M.multimatch(pt, _trunc(c, max_step), (W, H))[:4] for c in cands], axis=0)


def _n_jobs() -> int:
    import os
    return int(os.environ.get("AVBENCH_N_JOBS", max(1, (os.cpu_count() or 2) // 2)))


def multimatch(preds, refs, exclude_same_subject: bool = False, max_step: int = MAX_STEP) -> Dict[str, Any]:
    """``_compute_mm_excluding_self``; also returns the per-trial means (for SEM).

    Pairs are independent, so they run in parallel processes (``AVBENCH_N_JOBS``); the order of
    the per-scanpath means, and so every result, is the same as the serial loop.
    """
    by_name: Dict[str, list] = {}
    for r in refs:
        by_name.setdefault(r["name"], []).append(r)
    jobs = []
    for p in preds:
        cands = by_name.get(p["name"], [])
        if exclude_same_subject:
            cands = [c for c in cands if c["subject"] != p["subject"]]
        if cands:
            jobs.append((p, cands))
    n_jobs = _n_jobs()
    if n_jobs > 1 and len(jobs) > 200:
        from joblib import Parallel, delayed
        per_pred = Parallel(n_jobs=n_jobs, batch_size=32)(delayed(_mm_one)(p, c, max_step) for p, c in jobs)
    else:
        per_pred = [_mm_one(p, c, max_step) for p, c in jobs]
    if not per_pred:
        mean = np.full(4, np.nan)
    else:
        mean = np.mean(per_pred, axis=0)
    out = {c: float(mean[i]) for i, c in enumerate(MM_COMPONENTS)}
    out["average"] = float(np.mean(mean))
    out["n"] = len(per_pred)
    out["per_scanpath_average"] = [float(np.mean(v)) for v in per_pred]
    return out


def build_clusters(human_recs):
    return clust_mod.build_clusters(human_recs)


def sequence_score(preds, clusters, max_step: int = MAX_STEP, exclude_same_string: bool = False) -> Dict[str, Any]:
    """``_compute_ss_excluding_self``."""
    scores: List[float] = []
    for sp in preds:
        key = sp["key"]
        if key not in clusters:
            continue
        ms = clusters[key]
        pred_string = M.scanpath2clusters(ms["cluster"], sp)
        strings = list(ms["strings"])
        if exclude_same_string:
            strings = [s for s in strings if s != pred_string]
        if not strings:
            continue
        per_gt = [M.nw_matching(pred_string[:max_step], gt[:max_step]) for gt in strings if gt]
        if per_gt:
            scores.append(float(np.mean(per_gt)))
    return {"score": float(np.mean(scores)) if scores else float("nan"), "n": len(scores),
            "per_scanpath": scores}


def compare(runs: Sequence[TrialRun], dataset: str, human_between: bool = True) -> Dict[str, Any]:
    """Model-vs-human MultiMatch and Sequence Score on the trials the model looked in."""
    preds = model_records(runs)
    sizes = {r.trial_key: r.frame.size for r in runs}
    keys = {p["name"] for p in preds}
    humans_all = human_records(dataset, {k: v for k, v in sizes.items() if k in keys})
    human_keys = {h["name"] for h in humans_all}
    preds = [p for p in preds if p["name"] in human_keys]
    clusters = build_clusters(humans_all)
    out = {"model": {"multimatch": multimatch(preds, humans_all),
                     "sequence_score": sequence_score(preds, clusters)},
           "n_trials": len({p["name"] for p in preds}), "n_scanpaths": len(preds)}
    if human_between:
        out["human"] = {"multimatch": multimatch(humans_all, humans_all, exclude_same_subject=True),
                        "sequence_score": sequence_score(humans_all, clusters, exclude_same_string=True)}
    return out

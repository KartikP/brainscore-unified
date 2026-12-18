# ruff: noqa: F401, F601, F841
# Copied unchanged from the analysis code of the paper (README.md)
# Local edits (if any) are marked with "# avbench:" comments.
"""Core HSP scoring: apply NSS/AUC/IG/LL to a model fixation-probability map at a
human fixation, and aggregate to per-(subject, trial) matrices.

Reuses `hsp_metrics.py` (kept byte-identical to visions) for NSS/AUC and
`hsp_baselines.infogain` for IG/LL. Aggregation mirrors the reference scripts:
per-(subject, trial) mean over steps -> [n_subjects, n_trials] matrix -> per-subject
mean over trials -> mean +/- std/sqrt(n) over subjects.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

from brainscore.benchmarks.active_vision._vendor.vlm import hsp_metrics  # avbench:
from brainscore.benchmarks.active_vision._vendor.vlm.hsp_baselines import infogain, uniform_map  # avbench:

METRICS = ("NSS", "AUC", "IG", "LL")


def score_fixation(
    prob_map,
    center_bias_map,
    gt_y: int,
    gt_x: int,
    uniform_baseline: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Score one prediction map at one human fixation cell.

    ``prob_map`` and ``center_bias_map`` are (H, W) at the same resolution;
    ``gt_y, gt_x`` are integer indices of the human fixation in that frame.
    IG baseline = center bias; LL baseline = uniform (visions convention).
    """
    prob_map = np.asarray(prob_map, dtype=float)
    center_bias_map = np.asarray(center_bias_map, dtype=float)
    gt_y, gt_x = int(gt_y), int(gt_x)
    if uniform_baseline is None:
        uniform_baseline = uniform_map(prob_map.shape)
    # Flat-map NSS guard: hsp_metrics.NSS is undefined for a (near-)constant map (the
    # Uniform/chance baseline) — it divides float-noise by float-noise and returns a
    # garbage ~1.0. A flat prediction carries no normalized-saliency signal, so
    # NSS := 0. `hsp_metrics.py` itself is left untouched; only this wrapper guards
    # the degeneracy. See the highlighted NSS note in
    # "reports/11. Human Scanpath Prediction analysis.md".
    if np.ptp(prob_map) <= 1e-12 * max(1.0, abs(float(prob_map.mean()))):
        nss = 0.0
    else:
        nss = float(hsp_metrics.NSS(prob_map, gt_y, gt_x))
    return {
        "NSS": nss,
        "AUC": float(hsp_metrics.AUC(prob_map, gt_y, gt_x)),
        "IG": float(infogain(prob_map, center_bias_map, gt_y, gt_x)),
        "LL": float(infogain(prob_map, uniform_baseline, gt_y, gt_x)),
    }


def aggregate(
    records: Sequence[Dict], subjects: Sequence[str], trials: Sequence[str]
) -> Dict[str, np.ndarray]:
    """Build per-metric [n_subjects, n_trials] matrices from per-fixation records.

    Each record is a dict with 'subject', 'trial', 'repeat' (defaults to 0
    when absent), and metric values. A cell is computed in two steps: first
    the mean over that (subject, trial, repeat)'s fixation steps, then the
    mean over repeats — so datasets where a subject performs a trial more
    than once (e.g. natural_design) are averaged repeat-then-trial rather
    than pooling all repeats' raw steps together. For datasets with exactly
    one repeat per trial this is numerically identical to a flat step-mean.
    """
    s_idx = {s: i for i, s in enumerate(subjects)}
    t_idx = {t: i for i, t in enumerate(trials)}
    ns, nt = len(subjects), len(trials)
    acc = {m: [[{} for _ in range(nt)] for _ in range(ns)] for m in METRICS}
    for r in records:
        si = s_idx.get(r.get("subject"))
        ti = t_idx.get(r.get("trial"))
        if si is None or ti is None:
            continue
        rep = r.get("repeat", 0) or 0
        for m in METRICS:
            v = r.get(m)
            if v is not None and np.isfinite(v):
                acc[m][si][ti].setdefault(rep, []).append(float(v))
    mats: Dict[str, np.ndarray] = {}
    for m in METRICS:
        mat = np.full((ns, nt), np.nan, dtype=float)
        for si in range(ns):
            for ti in range(nt):
                by_repeat = acc[m][si][ti]
                repeat_means = [np.mean(vals) for vals in by_repeat.values() if vals]
                if repeat_means:
                    mat[si, ti] = float(np.mean(repeat_means))
        mats[m] = mat
    return mats


def summarize(
    mats: Dict[str, np.ndarray], aggregate_over: str = "subjects"
) -> Dict[str, Dict[str, float]]:
    """Per-metric mean +/- SEM over the chosen generalization unit.

    ``aggregate_over='subjects'`` (default, the reference convention): per-subject
    mean over trials, then mean +/- std/sqrt(n) over subjects.

    ``aggregate_over='trials'``: per-trial mean over subjects, then mean +/- std/sqrt(n)
    over trials. **This is required when the run drew one random subject per trial**
    (``--HSP_one_subject_per_trial 1``). In that design the [n_subjects, n_trials]
    matrix holds exactly one filled cell per trial and each subject appears on only a
    handful of trials, so a per-subject mean is computed over ~1 trial and the
    across-subject SEM measures sampling noise rather than between-observer variance.
    Collapsing the subject axis instead makes each trial contribute once, which is the
    correct unit when the trial/image is what is being generalized over.

    The default is left at 'subjects' so existing scored runs reproduce unchanged.
    """
    if aggregate_over not in ("subjects", "trials"):
        raise ValueError(
            f"aggregate_over must be 'subjects' or 'trials', got {aggregate_over!r}"
        )
    out: Dict[str, Dict[str, float]] = {}
    for m, mat in mats.items():
        with np.errstate(invalid="ignore"):
            # axis=1 -> collapse trials, leaving one value per subject.
            # axis=0 -> collapse subjects, leaving one value per trial.
            units = np.nanmean(mat, axis=1 if aggregate_over == "subjects" else 0)
        units = units[np.isfinite(units)]
        n = int(units.shape[0])
        out[m] = {
            "mean": float(units.mean()) if n else float("nan"),
            "sem": float(units.std() / np.sqrt(n)) if n else float("nan"),
            "aggregate_over": aggregate_over,
            # Key name kept as n_subjects when aggregating over subjects so existing
            # readers of summary.json keep working; n_trials is added alongside.
            ("n_subjects" if aggregate_over == "subjects" else "n_trials"): n,
        }
    return out

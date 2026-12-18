"""Human scanpath prediction: NSS, AUC, LL (vs uniform) and IG (vs centre bias).

The method is that of Kümmerer and Bethge (2021, arXiv:2102.12239), as implemented in ViSioNS (Travi et al., 2022).

Port of ``analysis/HSP/run_hsp_analysis.py`` (``build_records``) with the canonical paper
settings: model maps Gaussian-smoothed with bandwidth 1 cell (``smooth_prob_map``); centre bias
= ``center_bias.pkl`` resized to the grid (``load_center_bias``); per-fixation scores by
``hsp_scoring.score_fixation`` (flat maps get NSS 0); the human ceiling at step ``k`` is a fixed-
bandwidth (1 cell) Gaussian KDE of every *other* participant's fixation ``k`` on that trial
(``human_ceiling_source='dataset'``); aggregation = mean over steps per (subject, trial, repeat),
mean over repeats, mean over subjects per trial, then mean +/- SEM over trials
(``aggregate`` + ``summarize(aggregate_over='trials')``).

Only rows where the subject returned a map are scored for the model; the baselines and the
human ceiling reported next to it use the same rows (the paper's matched comparison), while the
benchmark ceiling (``human_reference``) is computed on every replay row, independent of the
model.
"""
from __future__ import annotations

import functools
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from brainscore.benchmarks.active_vision._vendor.vlm.hsp_baselines import gaussian_kde_fixed, load_center_bias, smooth_prob_map, uniform_map
from brainscore.benchmarks.active_vision._vendor.vlm.hsp_scoring import METRICS, aggregate, score_fixation, summarize
from brainscore.benchmarks.active_vision.protocol import TrialRun

GRID = (10, 10)
SMOOTHING_BANDWIDTH = 1.0
GOLD_BANDWIDTH = 1.0
MODEL_KEY, CB_KEY, UNIFORM_KEY, HUMAN_KEY = "Model", "Center Bias", "Uniform", "Human"
# The chance subjects scored exactly as a model is (their maps normalised, smoothed, scored): the
# benchmark's floors. The source's "Uniform" / "Center Bias" rows score the unsmoothed maps; the
# zero-padded smoothing applied to every model map moves mass away from the grid edges, so a
# subject that returns the uniform map does not score the "Uniform" row (README.md).
UNIFORM_SUBJECT_KEY, CB_SUBJECT_KEY = "Uniform subject", "Center Bias subject"


def cell_of(x: float, y: float, frame: Tuple[int, int], grid=GRID) -> Tuple[int, int]:
    """``_cell_of``: (x, y) in the (W, H) frame -> (row, col)."""
    W, H = float(frame[0]), float(frame[1])
    gw, gh = int(grid[0]), int(grid[1])
    col = int(np.clip(np.floor(x / (W / gw)), 0, gw - 1))
    row = int(np.clip(np.floor(y / (H / gh)), 0, gh - 1))
    return row, col


@functools.lru_cache(maxsize=4)
def _maps(shape=(10, 10)):
    return load_center_bias(shape, source="pkl"), uniform_map(shape)


class HumanSequences:
    """All participants' HSP sequences per trial: ``{trial_key: [(subject, repeat, (N,2) px), ...]}``."""

    def __init__(self, dataset: str, sizes: Dict[str, Tuple[int, int]]):
        from brainscore.benchmarks.active_vision.humans import hsp_sequence_px, load_humans
        self.sizes = dict(sizes)
        # One sequence per (subject, trial, repeat); a later record replaces an earlier one, as the
        # source's dict does. This matters only for the 26 COCO-Search18 images searched for two
        # targets, which share one trial key (README.md, "kept as in the source").
        latest: Dict[Tuple[str, str, int], np.ndarray] = {}
        for ht in load_humans(dataset):
            if ht.trial_key not in self.sizes or ht.xy.shape[0] == 0:
                continue
            seq = hsp_sequence_px(ht, self.sizes[ht.trial_key], GRID)
            latest[(ht.trial_key, str(ht.subject_id), int(getattr(ht, "repeat_idx", 0) or 0))] = seq
        self.by_trial: Dict[str, List[Tuple[str, int, np.ndarray]]] = {}
        for (trial, subj, rep), seq in latest.items():
            self.by_trial.setdefault(trial, []).append((subj, rep, seq))

    def others_at(self, trial: str, ti: int, exclude_subject: str) -> List[Tuple[float, float]]:
        W, H = self.sizes[trial]
        gw, gh = GRID
        return [(float(seq[ti][0]) * gw / W, float(seq[ti][1]) * gh / H)
                for (s, _r, seq) in self.by_trial.get(trial, []) if s != exclude_subject and ti < len(seq)]


def score_rows(rows: Sequence[Dict[str, Any]], humans: HumanSequences,
               smoothing_bandwidth: float = SMOOTHING_BANDWIDTH) -> Dict[str, List[Dict[str, Any]]]:
    """Score prediction rows ``{subject, trial, repeat, step, sequence (N,2), prob_map or None}``.

    Row ``step = k`` predicts ``sequence[k + 1]``. Returns per-fixation records per row key.
    """
    cb_map, uni_map = _maps(GRID[::-1])
    recs: Dict[str, List[Dict[str, Any]]] = {MODEL_KEY: [], CB_KEY: [], UNIFORM_KEY: [], HUMAN_KEY: [],
                                             UNIFORM_SUBJECT_KEY: [], CB_SUBJECT_KEY: []}

    def as_model(m):   # exactly the model branch below (normalise, then smooth): same float ties
        m = np.asarray(m, dtype=float).reshape(GRID[1], GRID[0])
        m = m / m.sum()
        return smooth_prob_map(m, smoothing_bandwidth) if smoothing_bandwidth > 0 else m
    uni_subject, cb_subject = as_model(uni_map), as_model(cb_map)
    for r in rows:
        seq, k = r["sequence"], int(r["step"])
        ti = k + 1
        if ti >= len(seq):
            continue
        frame = humans.sizes[r["trial"]]
        row, col = cell_of(float(seq[ti][0]), float(seq[ti][1]), frame)
        base = {"subject": r["subject"], "trial": r["trial"], "repeat": r.get("repeat", 0), "step": k}
        if r.get("prob_map") is not None:
            pm = np.asarray(r["prob_map"], dtype=float).reshape(GRID[1], GRID[0])
            pm = pm / pm.sum() if pm.sum() > 0 else uni_map
            mm = smooth_prob_map(pm, smoothing_bandwidth) if smoothing_bandwidth > 0 else pm
            recs[MODEL_KEY].append({**base, **score_fixation(mm, cb_map, row, col, uniform_baseline=uni_map)})
        if r.get("prob_map") is None and not r.get("score_baselines_without_map", False):
            continue
        recs[CB_KEY].append({**base, **score_fixation(cb_map, cb_map, row, col, uniform_baseline=uni_map)})
        recs[UNIFORM_KEY].append({**base, **score_fixation(uni_map, cb_map, row, col, uniform_baseline=uni_map)})
        recs[UNIFORM_SUBJECT_KEY].append({**base, **score_fixation(uni_subject, cb_map, row, col,
                                                                   uniform_baseline=uni_map)})
        recs[CB_SUBJECT_KEY].append({**base, **score_fixation(cb_subject, cb_map, row, col, uniform_baseline=uni_map)})
        pts = humans.others_at(r["trial"], ti, exclude_subject=r["subject"])
        gold = gaussian_kde_fixed(pts, GRID[::-1], bandwidth=GOLD_BANDWIDTH)
        recs[HUMAN_KEY].append({**base, **score_fixation(gold, cb_map, row, col, uniform_baseline=uni_map)})
    return recs


def summarize_records(records: List[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
    if not records:
        return {m: {"mean": float("nan"), "sem": float("nan"), "n_trials": 0} for m in METRICS}
    subjects = sorted({r["subject"] for r in records})
    trials = sorted({r["trial"] for r in records})
    return summarize(aggregate(records, subjects, trials), aggregate_over="trials")


def rows_from_runs(runs: Sequence[TrialRun]) -> List[Dict[str, Any]]:
    rows = []
    for r in runs:
        seq = np.asarray(r.extra["sequence_px"], dtype=float)
        for s in r.steps:
            rows.append({"subject": r.replay_subject, "trial": r.trial_key, "repeat": r.extra.get("repeat_idx", 0),
                         "step": s.step, "sequence": seq, "prob_map": s.prob_map})
    return rows


def evaluate(runs: Sequence[TrialRun], humans: HumanSequences) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Model, centre-bias, uniform and human rows on the rows where the model gave a map."""
    recs = score_rows(rows_from_runs(runs), humans)
    out = {k: summarize_records(v) for k, v in recs.items()}
    n_rows = sum(len(r.steps) for r in runs)
    out["coverage"] = {"n_rows": n_rows, "n_scored": len(recs[MODEL_KEY]),
                       "fraction_scored": (len(recs[MODEL_KEY]) / n_rows) if n_rows else float("nan")}
    return out


def human_reference(replays: Sequence[Tuple[str, str, int, np.ndarray]], humans: HumanSequences,
                    max_predictions: int = 15) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Model-independent references on every replay row: human ceiling, centre bias, uniform."""
    rows = []
    for subject, trial, repeat, seq in replays:
        n = int(min(max(len(seq) - 1, 0), max_predictions))
        for k in range(n):
            rows.append({"subject": subject, "trial": trial, "repeat": repeat, "step": k, "sequence": seq,
                         "prob_map": None, "score_baselines_without_map": True})
    recs = score_rows(rows, humans)
    return {k: summarize_records(v) for k, v in recs.items() if k != MODEL_KEY}

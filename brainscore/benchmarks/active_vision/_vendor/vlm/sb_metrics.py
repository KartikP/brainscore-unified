# ruff: noqa: F401, F601, F841
# From Scanpath_Prediction (https://github.com/cvlab-stonybrook/Scanpath_Prediction, MIT, Copyright (c) 2020
# CVLab@StonyBrook).
# Licence texts: _vendor/THIRD_PARTY_LICENSES.md.
# Copied unchanged from the analysis code of the paper (README.md)
# Local edits (if any) are marked with "# avbench:" comments. Do not edit otherwise;
# re-vendor instead, so the port stays diffable against the source.
"""Scanpath similarity metrics, vendored near-verbatim from
https://github.com/cvlab-stonybrook/Scanpath_Prediction/blob/master/irl_dcb/metrics.py

Modifications:
- ``utils.get_num_step2target`` is replaced by a local helper using the
  bbox-vs-fovea logic (we never need the IRL utils).
- Duration similarity is intentionally left in ``multimatch()``'s output but
  callers slice ``[:4]`` to drop it (we have no model fixation durations).
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

from .multimatch import docomparison


# ---------------------------------------------------------------------------
# MultiMatch
# ---------------------------------------------------------------------------

def multimatch(s1: dict, s2: dict, im_size):
    s1x = s1['X']
    s1y = s1['Y']
    l1 = len(s1x)
    if l1 < 3:
        scanpath1 = np.ones((3, 3), dtype=np.float32)
        scanpath1[:l1, 0] = s1x
        scanpath1[:l1, 1] = s1y
    else:
        scanpath1 = np.ones((l1, 3), dtype=np.float32)
        scanpath1[:, 0] = s1x
        scanpath1[:, 1] = s1y
    s2x = s2['X']
    s2y = s2['Y']
    l2 = len(s2x)
    if l2 < 3:
        scanpath2 = np.ones((3, 3), dtype=np.float32)
        scanpath2[:l2, 0] = s2x
        scanpath2[:l2, 1] = s2y
    else:
        scanpath2 = np.ones((l2, 3), dtype=np.float32)
        scanpath2[:, 0] = s2x
        scanpath2[:, 1] = s2y
    mm = docomparison(scanpath1, scanpath2, sz=tuple(im_size))
    return mm[0]


def compute_mm(human_trajs, model_trajs, im_w, im_h, tasks=None):
    """Return per-task (or overall) mean MultiMatch over (model, all-matching-humans) pairs.

    Each traj must have keys ``name`` (trial key), ``task``, ``X``, ``Y``.
    """
    all_mm_scores = []
    for traj in model_trajs:
        img_name = traj['name']
        task = traj['task']
        gt_trajs = [
            x for x in human_trajs
            if x['name'] == img_name and x['task'] == task
        ]
        if not gt_trajs:
            continue
        per_pair = [
            multimatch(traj, gt_traj, (im_w, im_h))[:4]
            for gt_traj in gt_trajs
        ]
        all_mm_scores.append((task, np.mean(per_pair, axis=0)))

    if not all_mm_scores:
        return np.array([np.nan, np.nan, np.nan, np.nan])
    if tasks is not None:
        mm_tasks = {}
        for task in tasks:
            mm = np.array([x[1] for x in all_mm_scores if x[0] == task])
            mm_tasks[task] = np.mean(mm, axis=0) if mm.size else np.array(
                [np.nan, np.nan, np.nan, np.nan]
            )
        return mm_tasks
    return np.mean([x[1] for x in all_mm_scores], axis=0)


# ---------------------------------------------------------------------------
# Sequence Score
# ---------------------------------------------------------------------------

def scanpath2clusters(meanshift, scanpath):
    string = []
    xs = scanpath['X']
    ys = scanpath['Y']
    for i in range(len(xs)):
        symbol = meanshift.predict([[xs[i], ys[i]]])[0]
        string.append(symbol)
    return string


def zero_one_similarity(a, b):
    return 1.0 if a == b else 0.0


def nw_matching(pred_string, gt_string, gap=0.0):
    F = np.zeros((len(pred_string) + 1, len(gt_string) + 1), dtype=np.float32)
    for i in range(1 + len(pred_string)):
        F[i, 0] = gap * i
    for j in range(1 + len(gt_string)):
        F[0, j] = gap * j
    for i in range(1, 1 + len(pred_string)):
        for j in range(1, 1 + len(gt_string)):
            a = pred_string[i - 1]
            b = gt_string[j - 1]
            match = F[i - 1, j - 1] + zero_one_similarity(a, b)
            delete = F[i - 1, j] + gap
            insert = F[i, j - 1] + gap
            F[i, j] = np.max([match, delete, insert])
    score = F[len(pred_string), len(gt_string)]
    return score / max(len(pred_string), len(gt_string))


def compute_SS(preds, clusters, truncate, reduce='mean'):
    """Per-prediction sequence-score result list.

    Cluster keys must already match each prediction's key. ``preds`` items
    must have ``key``, ``task``, ``name``, ``X``, ``Y``.
    """
    results = []
    for scanpath in preds:
        key = scanpath['key']
        if key not in clusters:
            continue
        ms = clusters[key]
        strings = ms['strings']
        cluster = ms['cluster']
        pred = scanpath2clusters(cluster, scanpath)
        scores = []
        for gt in strings:
            if len(gt) > 0:
                p = pred[:truncate] if len(pred) > truncate else pred
                g = gt[:truncate] if len(gt) > truncate else gt
                scores.append(nw_matching(p, g))
        if not scores:
            continue
        result = {
            'task': scanpath['task'],
            'name': scanpath['name'],
            'key': key,
        }
        if reduce == 'mean':
            result['score'] = float(np.array(scores).mean())
        elif reduce == 'max':
            result['score'] = float(max(scores))
        else:
            raise NotImplementedError
        results.append(result)
    return results


def get_seq_score(preds, clusters, max_step, tasks=None):
    results = compute_SS(preds, clusters, truncate=max_step)
    if not results:
        return float('nan') if tasks is None else {t: float('nan') for t in tasks}
    if tasks is None:
        return float(np.mean([r['score'] for r in results]))
    out = {}
    for task in tasks:
        vals = [r['score'] for r in results if r['task'] == task]
        out[task] = float(np.mean(vals)) if vals else float('nan')
    return out


# ---------------------------------------------------------------------------
# Scanpath ratio
# ---------------------------------------------------------------------------

def scanpath_ratio(traj, bbox):
    """Stony-Brook scanpath_ratio: target_dist(start, target_center) / traj_dist."""
    X = np.asarray(traj['X'], dtype=float)
    Y = np.asarray(traj['Y'], dtype=float)
    if X.size < 2:
        return float('nan')
    dx = X[1:] - X[:-1]
    dy = Y[1:] - Y[:-1]
    traj_dist = float(np.sum(np.sqrt(dx ** 2 + dy ** 2)))
    if traj_dist <= 0:
        return float('nan')
    cx, cy = float(X[0]), float(Y[0])
    tx = float(bbox[0]) + float(bbox[2]) / 2.0
    ty = float(bbox[1]) + float(bbox[3]) / 2.0
    target_dist = float(np.sqrt((tx - cx) ** 2 + (ty - cy) ** 2))
    return min(target_dist / traj_dist, 1.0)


def _num_step_to_bbox(
    xs: Sequence[float],
    ys: Sequence[float],
    bbox_xywh: Sequence[float],
) -> int:
    """Replicates Stony-Brook's ``utils.get_num_step2target`` semantics:
    return the (1-based) index of the first fixation that falls inside the
    target bbox (xywh). Returns ``len(xs)+1`` if never inside.
    """
    bx, by, bw, bh = (float(v) for v in bbox_xywh)
    for i, (x, y) in enumerate(zip(xs, ys), start=1):
        if (bx <= x <= bx + bw) and (by <= y <= by + bh):
            return i
    return len(xs) + 1


def compute_avgSPRatio(trajs, target_bbox_xywh: Dict[str, Sequence[float]], max_step, tasks=None):
    """Average scanpath ratio over trajs whose bbox is reachable within ``max_step``.

    ``target_bbox_xywh`` is keyed by ``traj['name']`` (i.e. trial key) and stores
    bboxes as ``(x, y, w, h)`` tuples in the same image frame as the scanpath.
    """
    all_sp_ratios: List[tuple] = []
    for traj in trajs:
        bbox = target_bbox_xywh.get(traj['name'])
        if bbox is None:
            continue
        num_step = _num_step_to_bbox(traj['X'], traj['Y'], bbox)
        if num_step > max_step + 1:
            continue
        sp = {'X': list(traj['X'])[:num_step], 'Y': list(traj['Y'])[:num_step]}
        if len(sp['X']) <= 1:
            continue
        r = scanpath_ratio(sp, bbox)
        if r != r:  # NaN
            continue
        all_sp_ratios.append((traj['task'], r))

    if not all_sp_ratios:
        return float('nan') if tasks is None else {t: float('nan') for t in tasks}
    if tasks is not None:
        out = {}
        for task in tasks:
            vals = [r for (t, r) in all_sp_ratios if t == task]
            out[task] = float(np.mean(vals)) if vals else float('nan')
        return out
    return float(np.mean([r for (_t, r) in all_sp_ratios]))


def scanpath_ratio_endpoint(traj) -> float:
    """Endpoint-anchored scanpath ratio for tasks without an explicit target.

    ``ratio = ||xy_last - xy_first|| / sum(||xy_{i+1} - xy_i||)`` (in [0, 1]).

    A scanpath that goes straight from start to end yields 1; less efficient
    paths yield smaller values. Returns ``nan`` if the scanpath has fewer
    than 2 fixations or zero total saccade distance.
    """
    X = np.asarray(traj['X'], dtype=float)
    Y = np.asarray(traj['Y'], dtype=float)
    if X.size < 2:
        return float('nan')
    dx = X[1:] - X[:-1]
    dy = Y[1:] - Y[:-1]
    traj_dist = float(np.sum(np.sqrt(dx ** 2 + dy ** 2)))
    if traj_dist <= 0:
        return float('nan')
    end_dist = float(np.sqrt((X[-1] - X[0]) ** 2 + (Y[-1] - Y[0]) ** 2))
    return min(end_dist / traj_dist, 1.0)


def compute_avgSPRatio_endpoint(trajs) -> float:
    """Mean endpoint-anchored scanpath ratio over ``trajs`` (skipping NaN)."""
    vals: List[float] = []
    for traj in trajs:
        r = scanpath_ratio_endpoint(traj)
        if r == r:  # not NaN
            vals.append(r)
    if not vals:
        return float('nan')
    return float(np.mean(vals))


# ---------------------------------------------------------------------------
# CDF-based metrics (TFP-AUC, Probability mismatch)
# ---------------------------------------------------------------------------

def compute_cdf_auc(cdf):
    if isinstance(cdf, dict):
        return {k: v[0] + v[-1] + float(np.sum(v[1:-1])) for k, v in cdf.items()}
    return float(cdf[0] + cdf[-1] + np.sum(cdf[1:-1]))


def compute_prob_mismatch(cdf, human_mean_cdf):
    if isinstance(cdf, dict):
        return {
            k: float(np.sum(np.abs(np.asarray(v) - np.asarray(human_mean_cdf))))
            for k, v in cdf.items()
        }
    return float(np.sum(np.abs(np.asarray(cdf) - np.asarray(human_mean_cdf))))

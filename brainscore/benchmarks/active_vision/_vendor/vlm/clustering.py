# ruff: noqa: F401, F601, F841
# After Scanpath_Prediction (https://github.com/cvlab-stonybrook/Scanpath_Prediction, MIT, Copyright (c) 2020
# CVLab@StonyBrook).
# Licence texts: _vendor/THIRD_PARTY_LICENSES.md.
# Copied unchanged from the analysis code of the paper (README.md)
# Local edits (if any) are marked with "# avbench:" comments. Do not edit otherwise;
# re-vendor instead, so the port stays diffable against the source.
"""MeanShift clustering for the Sequence Score metric.

Mirrors the Stony-Brook ``Scanpath_Prediction`` recipe (their ``accuracy.py``
build_clusters): per (task, trial), gather all human fixation points across
subjects and fit ``sklearn.cluster.MeanShift`` with the bandwidth estimated
by ``estimate_bandwidth(quantile=0.1, n_samples=500)``. For each subject
``compute_SS`` then quantises their fixations into the cluster ids.

The dummy center fixation prepended by ``normalize_scanpath_with_center`` is
*kept* in both the clustering input and the per-subject string so the
quantisation is consistent with the predictions we will score later.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Sequence

import numpy as np

try:
    from sklearn.cluster import MeanShift, estimate_bandwidth
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "scanpath_similarity.clustering requires scikit-learn"
    ) from e


def _fit_meanshift(points: np.ndarray, fallback_bandwidth: float) -> MeanShift:
    if points.shape[0] < 2:
        ms = MeanShift(bandwidth=fallback_bandwidth)
        ms.fit(points)
        return ms
    bw = estimate_bandwidth(
        points,
        quantile=0.1,
        n_samples=min(500, points.shape[0]),
    )
    if not np.isfinite(bw) or bw <= 0:
        bw = fallback_bandwidth
    ms = MeanShift(bandwidth=float(bw))
    ms.fit(points)
    return ms


def build_clusters(
    human_scanpaths: Sequence[Dict[str, Any]],
    fallback_bandwidth: float = 80.0,
) -> Dict[str, Dict[str, Any]]:
    """Build the clusters dict consumed by ``sb_metrics.compute_SS``.

    Returns ``{key: {'cluster': MeanShift, 'strings': [List[int], ...]}}``.
    Trials with fewer than 2 distinct human fixation points are skipped.
    """
    by_key_points: Dict[str, List[List[float]]] = defaultdict(list)
    by_key_subject_xy: Dict[str, Dict[str, List[List[float]]]] = defaultdict(
        lambda: defaultdict(list)
    )

    for sp in human_scanpaths:
        key = sp['key']
        xs = sp['X']
        ys = sp['Y']
        for x, y in zip(xs, ys):
            by_key_points[key].append([float(x), float(y)])
            by_key_subject_xy[key][sp['subject']].append([float(x), float(y)])

    clusters: Dict[str, Dict[str, Any]] = {}
    for key, pts in by_key_points.items():
        arr = np.asarray(pts, dtype=float)
        if arr.shape[0] < 2:
            continue
        try:
            ms = _fit_meanshift(arr, fallback_bandwidth=fallback_bandwidth)
        except Exception:
            continue
        strings: List[List[int]] = []
        for subj_pts in by_key_subject_xy[key].values():
            spa = np.asarray(subj_pts, dtype=float)
            if spa.shape[0] == 0:
                continue
            labels = ms.predict(spa).astype(int).tolist()
            strings.append(labels)
        clusters[key] = {'cluster': ms, 'strings': strings}
    return clusters

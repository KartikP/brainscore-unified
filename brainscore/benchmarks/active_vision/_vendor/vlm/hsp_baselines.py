# ruff: noqa: F401, F601, F841
# infogain, the centre-bias functions and hsp_data/ are from ViSioNS (https://github.com/NeuroLIAA/visions, MIT,
# Copyright (c) 2021 Fermin Travi).
# Licence texts: _vendor/THIRD_PARTY_LICENSES.md.
# Copied unchanged from the analysis code of the paper (README.md)
# Local edits (if any) are marked with "# avbench:" comments.
"""Center bias and baseline maps for HSP scoring.

`infogain` is byte-identical to the NeuroLIAA/visions benchmark
(`Metrics/scripts/human_scanpath_prediction.py`); the cat2000 KDE center-bias path
(`gaussian_kde`, `search_bandwidth`, `load_center_bias_fixations`) is ported from the
project's reference HSP scripts (same visions logic). `hsp_metrics.py` is kept as-is
and imported by the scorer.

Consistency rule (see the plan): the model IG and the center-bias baseline use the
**same** center-bias map, at the **same** resolution as everything else scored.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np

HSP_DIR = Path(__file__).resolve().parent / "hsp_data"  # avbench: data files moved next to the module
CENTER_BIAS_NPZ = HSP_DIR / "center_bias.npz"
CAT2000_JSON = HSP_DIR / "cat2000_fixations.json"


# ---------------------------------------------------------------------------
# IG / LL core (ported verbatim from visions) and the LL uniform baseline
# ---------------------------------------------------------------------------
def infogain(s_map, baseline_map, ground_truth_fixation_y, ground_truth_fixation_x):
    """Per-fixation information gain (bits) of s_map over baseline_map. Verbatim
    from the visions benchmark; IG uses baseline=center-bias, LL uses baseline=uniform."""
    eps = 2.2204e-16
    s_map = s_map / np.sum(s_map)
    baseline_map = baseline_map / np.sum(baseline_map)
    return np.log2(eps + s_map[ground_truth_fixation_y, ground_truth_fixation_x]) - np.log2(
        eps + baseline_map[ground_truth_fixation_y, ground_truth_fixation_x]
    )


def uniform_map(shape: Tuple[int, int]) -> np.ndarray:
    """Uniform density over (H, W). The LL baseline."""
    h, w = int(shape[0]), int(shape[1])
    return np.ones((h, w), dtype=float) / (h * w)


# ---------------------------------------------------------------------------
# Center bias
# ---------------------------------------------------------------------------
def _resize_renormalize(density: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
    """Resize a 2D density to (H, W) via linear interpolation and renormalize to 1."""
    from scipy.ndimage import zoom

    density = np.asarray(density, dtype=float)
    h, w = int(shape[0]), int(shape[1])
    if density.shape != (h, w):
        density = zoom(density, (h / density.shape[0], w / density.shape[1]), order=1)
    density = np.clip(density, 0.0, None)
    s = density.sum()
    return density / s if s > 0 else uniform_map(shape)


def load_center_bias(shape: Tuple[int, int], source: str = "pkl") -> np.ndarray:
    """Center-bias density at (H, W).

    - ``source="pkl"`` (default): load the precomputed ``center_bias.pkl`` and
      resize + renormalize to ``shape`` (robust, dataset-agnostic).
    - ``source="cat2000_kde"``: recompute via Gaussian KDE from
      ``cat2000_fixations.json`` at ``shape`` (the reference / visions path).
    """
    if source == "pkl":
        cb = np.load(CENTER_BIAS_NPZ)["center_bias"]  # avbench: the same array, not pickled
        return _resize_renormalize(np.asarray(cb, dtype=float), shape)
    if source == "cat2000_kde":
        return _center_bias_cat2000_kde(shape)
    raise ValueError(f"unknown center bias source: {source!r} (use 'pkl' or 'cat2000_kde')")


# ---- reference cat2000 KDE path (optional) --------------------------------
def _rescale_coordinate(value, old_size, new_size):
    return int((value / old_size) * new_size)


def _load_center_bias_fixations(shape: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray]:
    with open(CAT2000_JSON, "r") as f:
        cb = json.load(f)
    # cat2000 frame is 1920x1080 (verified: 96% of fixations in-frame).
    xs = np.array([_rescale_coordinate(x, 1920, shape[1]) for x in cb["X"]])
    ys = np.array([_rescale_coordinate(y, 1080, shape[0]) for y in cb["Y"]])
    return xs, ys


def _search_bandwidth(values: np.ndarray, shape: Tuple[int, int], splits: int = 5) -> float:
    from sklearn.model_selection import GridSearchCV
    from sklearn.neighbors import KernelDensity

    if np.log(shape[0] * shape[1]) < 10:
        bandwidths = 10 ** np.linspace(-1, 1, 100)
    else:
        bandwidths = np.linspace(15, 70, 200)
    n_splits = min(values.shape[0], splits)
    grid = GridSearchCV(
        KernelDensity(kernel="gaussian"), {"bandwidth": bandwidths}, n_jobs=-1, cv=n_splits
    )
    grid.fit(values)
    return grid.best_params_["bandwidth"]


def gaussian_kde(xs, ys, shape: Tuple[int, int], bandwidth: Optional[float] = None) -> np.ndarray:
    """Gaussian-KDE density over (H, W) from fixation coords (ported from visions)."""
    from sklearn.neighbors import KernelDensity

    values = np.vstack([ys, xs]).T
    if bandwidth is None:
        bandwidth = _search_bandwidth(values, shape)
    x, y = np.mgrid[0 : shape[0], 0 : shape[1]] + 0.5
    positions = np.vstack([x.ravel(), y.ravel()]).T
    gkde = KernelDensity(kernel="gaussian", bandwidth=bandwidth).fit(values)
    scores = np.exp(gkde.score_samples(positions))
    return scores.reshape(shape)


def _center_bias_cat2000_kde(shape: Tuple[int, int]) -> np.ndarray:
    xs, ys = _load_center_bias_fixations(shape)
    cb = gaussian_kde(xs, ys, (int(shape[0]), int(shape[1])))
    s = cb.sum()
    return cb / s if s > 0 else uniform_map(shape)


# ---------------------------------------------------------------------------
# Gold-standard (human ceiling): fixed-bandwidth KDE of a small point set
# ---------------------------------------------------------------------------
def gaussian_kde_fixed(points_xy: Sequence[Tuple[float, float]], shape: Tuple[int, int],
                       bandwidth: float) -> np.ndarray:
    """Isotropic Gaussian KDE (fixed bandwidth, in pixels of the (H, W) frame) over
    a small set of (x, y) points. Used for the leave-one-subject-out human ceiling,
    where each step has only a handful of other-subject fixations. Sums to 1."""
    h, w = int(shape[0]), int(shape[1])
    pts = np.asarray(points_xy, dtype=float).reshape(-1, 2)
    if pts.shape[0] == 0:
        return uniform_map(shape)
    yy, xx = np.mgrid[0:h, 0:w]
    inv2s2 = 1.0 / (2.0 * float(bandwidth) ** 2)
    density = np.zeros((h, w), dtype=float)
    for px, py in pts:
        density += np.exp(-((xx - px) ** 2 + (yy - py) ** 2) * inv2s2)
    s = density.sum()
    return density / s if s > 0 else uniform_map(shape)


def smooth_prob_map(prob_map: np.ndarray, bandwidth: float) -> np.ndarray:
    """Gaussian-smooth a dense probability map with the same isotropic,
    fixed-bandwidth kernel used by ``gaussian_kde_fixed`` for the human
    leave-one-out gold standard (bandwidth in grid cells).

    This exists so the model's own (often very peaked, near-delta) fixation
    map undergoes comparable smoothing to what the sparse human fixations
    and center-bias baseline already get, before scoring — otherwise the
    model is compared unfairly against smoother reference distributions.
    Equivalent to convolving with the same Gaussian kernel as
    ``gaussian_kde_fixed`` (zero-padded at the grid edges) and renormalizing
    to sum to 1.
    """
    from scipy.ndimage import gaussian_filter

    pm = np.asarray(prob_map, dtype=float)
    smoothed = gaussian_filter(pm, sigma=float(bandwidth), mode="constant", cval=0.0)
    s = smoothed.sum()
    return smoothed / s if s > 0 else uniform_map(pm.shape)

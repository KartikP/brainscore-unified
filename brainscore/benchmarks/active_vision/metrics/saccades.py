"""Saccade statistics, directional biases and their Jensen-Shannon divergence to humans.

Port of the source analyses (``analysis/supp/sfig4_5_saccades`` and
``analysis/fig3_biases/fig3cd_variability_autocorrelation.py``). All quantities are computed on
grid-aligned scanpaths in the 640x640 frame (``grid_alignment.align``), fixations 1..8 after
the prepended centre (``max_valid_n_fixations = 9``), sizes in units of half the frame (/320):

* saccade direction      angle of fixation_i - fixation_{i-1}, i = 1..8, 15 bins over [0, 360]
* saccade amplitude      |fixation_i - fixation_{i-1}| / 320, 15 bins
* fixation eccentricity  |fixation_i - centre| / 320, 15 bins
* joint amp x direction  10 x 10 histogram (direction x amplitude), epsilon 1e-12
* direction change       signed angle between consecutive saccades (i >= 2), 15 bins over [0, 360]

Distributions are pooled per participant (per run for a model); ``get_the_pdf`` uses closed bins.
JSD (natural log, inputs clipped at 1e-10) of the model against each participant, averaged over
participants; the human reference is leave-one-participant-out. Horizontal-vertical biases
(reported, not scored): SD(x) - SD(y) over pooled fixations and the mean over the first four
consecutive-fixation pairs of Spearman r(y) - r(x).

Bin ranges (README.md): the source took the amplitude/eccentricity ranges from the pooled
data of the searchers it compared; a benchmark score cannot depend on the other models, so the
ranges are the grid's geometric limits.
"""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
from scipy.stats import spearmanr

IMG = 640
MAX_VALID_N_FIXATIONS = 9
N_BINS = 15
N_JOINT_BINS = 10
MAX_N_CORR_PAIRS = 4
MAX_AMPLITUDE = float(np.hypot(576, 576) / (IMG // 2))   # cell centres 31 -> 607 on both axes
MAX_ECCENTRICITY = float(np.hypot(289, 289) / (IMG // 2))  # centre 320 -> corner cell centre
DISTRIBUTIONS = ("saccade_direction", "saccade_amplitude", "fixation_eccentricity",
                 "joint_amplitude_direction", "direction_change")


# ---------------- helpers copied unchanged -----------------------------------------------
def kl_divergence(P, Q, epsilon=1e-10):
    P = P / np.sum(P)
    Q = Q / np.sum(Q)
    P = np.clip(P, epsilon, None)
    Q = np.clip(Q, epsilon, None)
    return np.sum(P * np.log(P / Q))


def js_divergence(P, Q):
    M = 0.5 * (P + Q)
    return 0.5 * kl_divergence(P, M) + 0.5 * kl_divergence(Q, M)


def get_the_pdf(data, minimum, maximum, n_bins):
    bin_edges = np.linspace(minimum, maximum, n_bins + 1)
    data = np.asarray(data, dtype=float)
    n_fixations = len(data)
    pdf = np.zeros(n_bins)
    if n_fixations == 0:
        return np.full(n_bins, 1.0 / n_bins)
    for i in range(n_bins):
        pdf[i] = len(np.where((data >= bin_edges[i]) & (data <= bin_edges[i + 1]))[0]) / n_fixations
    s = np.sum(pdf)
    return pdf / s if s > 0 else np.full(n_bins, 1.0 / n_bins)


def saccades_of(seq, max_valid_n_fixations=MAX_VALID_N_FIXATIONS):
    """``get_saccade_sizes_from_fixation_sequence``: (sizes, absolute angles in degrees)."""
    sizes, angles = [], []
    for i in range(1, min(max_valid_n_fixations, len(seq))):
        v = np.asarray(seq[i], float) - np.asarray(seq[i - 1], float)
        sizes.append(np.linalg.norm(v) / (IMG // 2))
        angles.append(np.degrees(np.arctan2(v[1], v[0])) % 360)
    return sizes, angles


def eccentricities_of(seq, max_valid_n_fixations=MAX_VALID_N_FIXATIONS):
    """``sfig5d_fixation_eccentricity_hist`` extraction: |fixation - centre| / 320."""
    c = np.array([IMG // 2, IMG // 2], float)
    return [np.linalg.norm(np.asarray(seq[i], float) - c) / (IMG // 2)
            for i in range(1, min(max_valid_n_fixations, len(seq)))]


def direction_changes_of(seq, max_valid_n_fixations=MAX_VALID_N_FIXATIONS):
    """``sfig5hi_saccade_direction_change`` extraction (NaN for zero-length vectors, then dropped)."""
    out = []
    for i in range(2, min(max_valid_n_fixations, len(seq))):
        cur, prev, pprev = (np.asarray(seq[j], float) for j in (i, i - 1, i - 2))
        a, b = prev - pprev, cur - prev
        if np.linalg.norm(a) > 0 and np.linalg.norm(b) > 0:
            ang = np.arctan2(b[1], b[0]) - np.arctan2(a[1], a[0])
            out.append((np.degrees(ang) + 360) % 360)
    return out


def compute_js_hist(angles, sizes, angle_edges, size_edges, epsilon=1e-12):
    if len(angles) == 0:
        h = np.ones((len(angle_edges) - 1, len(size_edges) - 1), dtype=float)
        return h / h.size
    h, _, _ = np.histogram2d(np.asarray(angles), np.asarray(sizes), bins=[angle_edges, size_edges])
    h = h.astype(float) + epsilon
    return h / np.sum(h)


# ---------------- per-participant distributions ----------------------------------------
def distributions(scanpaths: Sequence[np.ndarray]) -> Dict[str, np.ndarray]:
    """Pooled distributions of one participant / one model run (aligned 640-frame scanpaths)."""
    sizes, angles, ecc, dchg = [], [], [], []
    for seq in scanpaths:
        s, a = saccades_of(seq)
        sizes += s
        angles += a
        ecc += eccentricities_of(seq)
        dchg += direction_changes_of(seq)
    return {
        "saccade_direction": get_the_pdf(angles, 0, 360, N_BINS),
        "saccade_amplitude": get_the_pdf(sizes, 0, MAX_AMPLITUDE, N_BINS),
        "fixation_eccentricity": get_the_pdf(ecc, 0, MAX_ECCENTRICITY, N_BINS),
        "joint_amplitude_direction": compute_js_hist(angles, sizes, np.linspace(0, 360, N_JOINT_BINS + 1),
                                                     np.linspace(0, MAX_AMPLITUDE, N_JOINT_BINS + 1)).ravel(),
        "direction_change": get_the_pdf(dchg, 0, 360, N_BINS),
    }


def hv_bias(scanpaths: Sequence[np.ndarray]) -> Dict[str, float]:
    """``get_fixations_xy_autocorrs_and_vars_a_sub`` on fixations 1..8."""
    fm = np.full((len(scanpaths), MAX_VALID_N_FIXATIONS - 1, 2), np.nan)
    for t, seq in enumerate(scanpaths):
        for i, f in enumerate(np.asarray(seq, float)[1:MAX_VALID_N_FIXATIONS]):
            fm[t, i] = f
    x, y = fm[:, :, 0].ravel(), fm[:, :, 1].ravel()
    x, y = x[~np.isnan(x)], y[~np.isnan(y)]
    xc, yc = [], []
    for i in range(MAX_VALID_N_FIXATIONS - 2):
        x1, x2, y1, y2 = fm[:, i, 0], fm[:, i + 1, 0], fm[:, i, 1], fm[:, i + 1, 1]
        ok = ~np.isnan(x1) & ~np.isnan(x2) & ~np.isnan(y1) & ~np.isnan(y2)
        if ok.sum() > 1:
            xc.append(spearmanr(x1[ok], x2[ok])[0])
            yc.append(spearmanr(y1[ok], y2[ok])[0])
        else:
            xc.append(np.nan)
            yc.append(np.nan)
    d = np.asarray(yc[:MAX_N_CORR_PAIRS]) - np.asarray(xc[:MAX_N_CORR_PAIRS])
    return {"sd_x_minus_sd_y": float(np.std(x) - np.std(y)) if x.size and y.size else float("nan"),
            "corr_y_minus_corr_x": float(np.nanmean(d)) if np.isfinite(d).any() else float("nan")}


def jsd_to_humans(model: Dict[str, np.ndarray], humans: Sequence[Dict[str, np.ndarray]],
                  eps: float = 1e-10) -> Dict[str, float]:
    """Mean over participants of JSD(human, clip(model)), per distribution."""
    return {k: float(np.mean([js_divergence(h[k], np.clip(model[k], eps, None)) for h in humans]))
            for k in DISTRIBUTIONS}


def human_between(humans: Sequence[Dict[str, np.ndarray]], eps: float = 1e-10) -> Dict[str, float]:
    """Leave-one-participant-out: each participant vs every other, averaged."""
    out = {}
    for k in DISTRIBUTIONS:
        vals = []
        for i, hi in enumerate(humans):
            others = [js_divergence(hj[k], np.clip(hi[k], eps, None)) for j, hj in enumerate(humans) if j != i]
            if others:
                vals.append(np.mean(others))
        out[k] = float(np.mean(vals)) if vals else float("nan")
    return out


def similarity(jsd: Dict[str, float]) -> float:
    """Benchmark raw value: mean over the five distributions of 1 - JSD / ln 2 (in [0, 1])."""
    return float(np.mean([1.0 - jsd[k] / np.log(2.0) for k in DISTRIBUTIONS]))

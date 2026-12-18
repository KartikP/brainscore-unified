"""Chance subjects that give each score its floor, and the reference maps.

* ``UniformPolicy`` - the source code's ``random_chance`` agent: every step a fixation drawn
  uniformly over the image, never answers; next-fixation map uniform over the grid.
* ``CenterBiasPolicy`` - the ``center_bias`` agent: fixations drawn i.i.d. from the centre-bias
  prior (``center_bias.pkl`` resized to the served frame), never answers; next-fixation map =
  the centre-bias prior on the 10x10 grid.

Both are seeded; a trial's draws depend only on (seed, trial_id), so results do not depend on
trial order. They return looks in degrees, as any subject does.
"""
from __future__ import annotations

import functools
import zlib
from typing import Any, Dict, Tuple

import numpy as np

from brainscore.benchmarks.active_vision._vendor.vlm.hsp_baselines import load_center_bias, uniform_map


NEXT_FIXATION_MAP = "behavior:probabilities"


@functools.lru_cache(maxsize=64)
def center_bias_cdf(w: int, h: int) -> np.ndarray:
    prior = np.asarray(load_center_bias((h, w)), dtype=np.float64).ravel()
    return np.cumsum(prior / prior.sum())


@functools.lru_cache(maxsize=8)
def center_bias_grid(n: int = 10) -> np.ndarray:
    m = np.asarray(load_center_bias((n, n)), dtype=float)
    return m / m.sum()


class _SeededPolicy:
    identifier = "baseline"

    def __init__(self, seed: int = 42):
        self.seed = int(seed)
        self._rng = None

    def reset(self):
        self._rng = None

    def _rng_for(self, obs: Dict[str, Any]) -> np.random.Generator:
        if self._rng is None:
            key = zlib.crc32(f"{obs.get('dataset')}:{obs.get('trial_id')}".encode()) & 0xFFFFFFFF
            self._rng = np.random.default_rng([self.seed, key])
        return self._rng

    @staticmethod
    def _to_deg(obs, x_px, y_px) -> Tuple[float, float]:
        w, h = obs["image_size_px"]
        ppd = obs["px_per_deg"]
        return ((x_px - w / 2.0) / ppd, (y_px - h / 2.0) / ppd)


class UniformPolicy(_SeededPolicy):
    identifier = "avb-uniform"

    def __call__(self, row):
        obs = row["observation"]
        rng = self._rng_for(obs)
        w, h = obs["image_size_px"]
        x, y = self._to_deg(obs, rng.uniform(0, w), rng.uniform(0, h))
        return {"motor": {"act": "look", "x": x, "y": y},
                NEXT_FIXATION_MAP: uniform_map((10, 10)).ravel()}


class CenterBiasPolicy(_SeededPolicy):
    identifier = "avb-center-bias"

    def __call__(self, row):
        obs = row["observation"]
        rng = self._rng_for(obs)
        w, h = (int(v) for v in obs["image_size_px"])
        cdf = center_bias_cdf(w, h)
        idx = int(np.clip(np.searchsorted(cdf, rng.random(), side="right"), 0, cdf.size - 1))
        yy, xx = np.unravel_index(idx, (h, w))
        x, y = self._to_deg(obs, float(xx), float(yy))
        return {"motor": {"act": "look", "x": x, "y": y},
                NEXT_FIXATION_MAP: center_bias_grid(10).ravel()}


class NeverAnswerPolicy(_SeededPolicy):
    """Floor of the probability-mismatch scores: looks at the centre and never answers."""
    identifier = "avb-never-answers"

    def __call__(self, row):
        return {"motor": {"act": "look", "x": 0.0, "y": 0.0}}

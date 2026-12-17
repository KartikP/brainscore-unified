"""Human eye-tracking reference data, mapped into each trial's served frame.

Loading is the source code's ``analysis/human_scanpath_loaders.py`` (vendored): one
``HumanTrial`` per (subject, trial[, repeat]) with fixations in the dataset's native frame and
the participant's correctness flag. This module maps them into the served frame and builds the
sequences each metric uses, with the source projects' conventions:

* ``scanpath_px``       - mapped fixations, centre-normalised (``normalize_scanpath_with_center``:
                          a leading fixation within 5 % of the centre is dropped and the image
                          centre is prepended). Used by MultiMatch / Sequence Score.
* ``hsp_sequence_px``   - the same, snapped to the 10x10 image grid with consecutive repeats
                          pooled (cell centres). Replayed and scored by HSP.
"""
from __future__ import annotations

import functools
from typing import Dict, List, Sequence, Tuple

import numpy as np

from brainscore.benchmarks.active_vision._vendor.vlm import human_scanpath_loaders as hsl
from brainscore.benchmarks.active_vision._vendor.vlm.human_scanpath_loaders import HumanTrial, map_xy_aspect_fit_pad, snap_to_grid

# avbench dataset name -> source loader key
VLM_NAME = {"COCO-Search18": "coco_search18", "NaturalDesign": "natural_design", "Waldo": "waldo",
            "AiR-D": "AiR_D", "VQA-MHUG": "VQA_MHUG"}

DEFAULT_CENTER_TOL_FRAC = 0.05


def normalize_scanpath_with_center(xy: np.ndarray, image_size: Tuple[int, int],
                                   center_tol_frac: float = DEFAULT_CENTER_TOL_FRAC) -> np.ndarray:
    """Copied unchanged from the analysis code of the paper."""
    W, H = float(image_size[0]), float(image_size[1])
    cx, cy = W / 2.0, H / 2.0
    tol = center_tol_frac * max(W, H)

    if xy.size == 0:
        return np.array([[cx, cy]], dtype=float)

    arr = np.asarray(xy, dtype=float).reshape(-1, 2)
    if arr.shape[0] >= 1:
        d0 = float(np.hypot(arr[0, 0] - cx, arr[0, 1] - cy))
        if d0 <= tol:
            arr = arr[1:]
    return np.concatenate([np.array([[cx, cy]]), arr], axis=0)


@functools.lru_cache(maxsize=None)
def load_humans(dataset: str) -> Tuple[HumanTrial, ...]:
    trials, _n_subjects, _n_trials = hsl.HUMAN_LOADERS[VLM_NAME[dataset]]()
    return tuple(trials)


def humans_by_key(dataset: str) -> Dict[str, List[HumanTrial]]:
    out: Dict[str, List[HumanTrial]] = {}
    for ht in load_humans(dataset):
        out.setdefault(ht.trial_key, []).append(ht)
    return out


def mapped_px(ht: HumanTrial, size: Tuple[int, int]) -> np.ndarray:
    return map_xy_aspect_fit_pad(ht.xy, ht.orig_image_size, size)


def scanpath_px(ht: HumanTrial, size: Tuple[int, int]) -> np.ndarray:
    return normalize_scanpath_with_center(mapped_px(ht, size), size)


def hsp_sequence_px(ht: HumanTrial, size: Tuple[int, int], grid: Tuple[int, int] = (10, 10)) -> np.ndarray:
    """Centre-first, grid-snapped, repeat-pooled sequence (``_load_human_fixations``)."""
    xy = scanpath_px(ht, size)
    return snap_to_grid(xy, image_size=size, grid_size=grid)


def select_replay_subject(records: Sequence[HumanTrial], trial_id: str, seed: int = 0) -> HumanTrial:
    """One (subject, repeat) per trial, the source HSP draw (``select_one_human_trial_per_trial``)."""
    from brainscore.benchmarks.active_vision._vendor.vlm.hsp_select import select_one_human_trial_per_trial
    return select_one_human_trial_per_trial(list(records), seed=seed, trial_id=trial_id)[0]

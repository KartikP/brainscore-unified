"""Monkey trials for neural predictivity, read from the collaborator's prepared dataset.

The dataset is the output of ``scripts/prepare_neural_data/`` (the collaborator's preprocessing), at ``roots.macaque_processed`` of your paths file: ``trials.jsonl`` with
one record per trial - session, rendered search scene (``scene_path``, 800 x 600 px for the 40 x 30
deg display), cue display, target mask, retained fixations (``fixations``: degrees, y up, with their
10x10 ``grid_row`` / ``grid_col``) and ``neural_path``, an ``.npz`` holding
``<region>_fixation_to_next_rate`` (fixations x neurons; row ``i + 1`` = spikes per second in
[onset_i, onset_{i+1})) and ``<region>_unit_ids``, with ``<region>`` in lower case: ``ofc``, ``vpa``.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

from brainscore.benchmarks.active_vision.geometry import StimulusFrame
from brainscore.benchmarks.active_vision.protocol import TASK_VS, Trial

DATASET = "Zhang2025"
DISPLAY_X_RANGE = (-20.0, 20.0)   # macaque_preprocessing.constants
DISPLAY_Y_RANGE = (-15.0, 15.0)
REGIONS = ("OFC", "VPA")


def processed_root() -> Path:
    from brainscore.benchmarks.active_vision import paths
    return Path(paths.get("roots.macaque_processed"))


def deg_to_scene_px(x_deg: float, y_deg: float, size: Tuple[int, int]) -> Tuple[float, float]:
    """``render.display_to_pixel``: display degrees (y up) -> scene pixels (y down)."""
    w, h = size
    return ((x_deg - DISPLAY_X_RANGE[0]) / (DISPLAY_X_RANGE[1] - DISPLAY_X_RANGE[0]) * w,
            (DISPLAY_Y_RANGE[1] - y_deg) / (DISPLAY_Y_RANGE[1] - DISPLAY_Y_RANGE[0]) * h)


def cue_category(record: Dict) -> int:
    """``build_aligned_sessions``: the cue object's category = cue_object_id // 1000."""
    return int(record["trial"]["cue_object_id"]) // 1000


def load_records(root: Optional[Path] = None, sessions: Optional[Iterable[str]] = None) -> List[Dict]:
    root = Path(root) if root is not None else processed_root()
    keep = set(sessions) if sessions is not None else None
    out = []
    for line in (root / "trials.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            if keep is None or str(r["session"]) in keep:
                out.append(r)
    return out


def trial_and_fixations(record: Dict, root: Optional[Path] = None) -> Tuple[Trial, np.ndarray]:
    """The benchmark Trial of a record and its retained fixations in scene pixels."""
    from PIL import Image
    root = Path(root) if root is not None else processed_root()
    scene = root / record["scene_path"]
    with Image.open(scene) as im:
        size = im.size
    deg = (DISPLAY_X_RANGE[1] - DISPLAY_X_RANGE[0], DISPLAY_Y_RANGE[1] - DISPLAY_Y_RANGE[0])
    cat = cue_category(record)
    fixations = np.array([deg_to_scene_px(f["x_deg"], f["y_deg"], size) for f in record["fixations"]], float)
    trial = Trial(dataset=DATASET, trial_id=str(record["trial_id"]), trial_key=str(record["trial_id"]), task=TASK_VS,
                  image_path=str(scene), frame=StimulusFrame(size[0], size[1], deg), instruction=f"category {cat}",
                  cue_category=str(cat), cue_image_path=str(root / record["cue_display_path"]),
                  target_mask_path=str(root / record["target_mask_path"]),
                  metadata={"session": str(record["session"]), "monkey": record.get("monkey"),
                            "cue_category_id": cat,
                            "cells": [(int(f["grid_row"]), int(f["grid_col"])) for f in record["fixations"]],
                            "run_extra": {"session": str(record["session"])}})
    return trial, fixations


def neural_rates(record: Dict, region: str, root: Optional[Path] = None) -> Tuple[np.ndarray, np.ndarray]:
    """(fixations x neurons rates, unit ids) of ``region`` for one trial."""
    root = Path(root) if root is not None else processed_root()
    with np.load(root / record["neural_path"]) as z:
        key = region.lower()      # the prepared files name their arrays ofc_... / vpa_...
        return (np.asarray(z[f"{key}_fixation_to_next_rate"], np.float32),
                np.asarray(z[f"{key}_unit_ids"]).astype(str))


def predictivity(records: Iterable[Dict], features: Dict[str, np.ndarray], region: str,
                 root: Optional[Path] = None, **kwargs) -> Dict[str, object]:
    """Neural predictivity of ``region`` from the model's replay-row features.

    ``features[trial_id]``: (n_fixations - 1, d) - the ``neural:<model region>`` outputs at replay rows
    0 .. n-2 (``MonkeyReplayEnvironment``). Sessions are scored separately (neuron identities differ)."""
    from brainscore.benchmarks.active_vision.neural.predictivity import region_predictivity
    sessions: Dict[str, List[Dict[str, object]]] = {}
    unit_ids: Dict[str, np.ndarray] = {}
    for r in records:
        tid = str(r["trial_id"])
        if tid not in features or len(r["fixations"]) < 2:
            continue
        rates, ids = neural_rates(r, region, root)
        if rates.shape[1] == 0:
            continue
        s = str(r["session"])
        if s in unit_ids and not np.array_equal(unit_ids[s], ids):
            raise ValueError(f"{s}: neuron identities differ across trials")
        unit_ids[s] = ids
        sessions.setdefault(s, []).append({"trial_id": tid, "features": features[tid], "rates": rates,
                                           "cells": [(f["grid_row"], f["grid_col"]) for f in r["fixations"]],
                                           "cue_category": cue_category(r)})
    res = region_predictivity(sessions, **kwargs)
    res["region"] = region
    return res

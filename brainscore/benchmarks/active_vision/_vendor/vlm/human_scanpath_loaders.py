# ruff: noqa: F401, F601, F841
# Copied unchanged from the analysis code of the paper (README.md)
# Local edits (if any) are marked with "# avbench:" comments. Do not edit otherwise;
# re-vendor instead, so the port stays diffable against the source.
"""Human scanpath loaders for the performance/miss curve analyses.

Each loader returns a list of `HumanTrial` records. The xy fixations are kept in
the dataset's native (or canonical) image frame; the consumer is responsible
for mapping them into the model's `image_size` frame using
`map_xy_aspect_fit_pad` so that geometry matches the model's served image and
the per-trial target mask.

Dataset-specific notes (see `*_scanpath_inspection.py` for source loaders):

- coco_search18: per-trial image dimensions come from `trials_properties.json`
  (`image_width`/`image_height`); model serves images at 1680x1050. xy lives
  in the native image frame.
- natural_design: stimuli are 1280x1024; canonical display matches that frame.
  Human xy lives in the 1280x1024 frame.
- waldo: human xy is recorded in the canonical 1280x1028 display frame
  (stimuli are 1453x933 on disk and resized for plotting).
- AiR_D, VQA_MHUG: VQA tasks - no spatial target available. The loaders return
  xy and the subject correctness flag; oracle (spatial) human curves are
  undefined and consumers should fall back to the whole_scanpath accuracy.
"""

from __future__ import annotations

import json
import math
import pickle
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


# Default sidecar locations (relative to repo root). Used to read per-trial
# image sizes for the VQA datasets, mirroring `datasets/loaders.py`.
# avbench: sidecars ship with active_vision (active_vision/data/sidecars); data roots come from active_vision.paths.
_REPO_ROOT_FOR_LOADERS = Path(__file__).resolve().parents[2] / "data" / "sidecars"  # avbench:
VQA_MHUG_SIZES_JSON = _REPO_ROOT_FOR_LOADERS / "vqa_mhug_per_trial_image_sizes.json"  # avbench:
AIR_D_SIZES_JSON = _REPO_ROOT_FOR_LOADERS / "air_d_per_trial_image_sizes.json"  # avbench:
AIR_D_QID_SUBSET_JSON = _REPO_ROOT_FOR_LOADERS / "air_d_question_ids.json"  # avbench:
from brainscore.benchmarks.active_vision.paths import vlm_datasets_root as _vlm_datasets_root  # avbench:
_VLM_DATASETS_ROOT = str(_vlm_datasets_root())  # avbench:


def _load_qid_size_sidecar(path: Path) -> Dict[str, Tuple[int, int]]:
    if not path.exists():
        raise FileNotFoundError(f"per-trial image-size sidecar not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected an object mapping qid -> [w, h]")
    out: Dict[str, Tuple[int, int]] = {}
    for qid, entry in raw.items():
        if isinstance(entry, (list, tuple)) and len(entry) == 2:
            out[str(qid)] = (int(entry[0]), int(entry[1]))
    return out


def _load_air_d_qid_subset(path: Path) -> set:
    if not path.exists():
        return set()
    rows = json.loads(path.read_text(encoding="utf-8"))
    out: set = set()
    if isinstance(rows, list):
        for r in rows:
            if isinstance(r, dict) and "question_id" in r:
                out.add(str(r["question_id"]))
    return out


# ---------------------------------------------------------------------------
# Common record + xy mapping helper
# ---------------------------------------------------------------------------

@dataclass
class HumanTrial:
    """One subject's scanpath on one trial.

    `xy` is in the native (orig_image_w, orig_image_h) frame. Consumers must
    use `map_xy_aspect_fit_pad` to project into the model's image frame
    before computing per-step fovea overlap against the target mask.

    `repeat_idx` disambiguates datasets where a subject performs the same
    trial more than once (e.g. natural_design: 0 or 1). It is 0 for every
    other dataset, where each subject sees each trial exactly once.
    """
    subject_id: str
    trial_key: str
    xy: np.ndarray  # (N, 2) float
    orig_image_size: Tuple[int, int]  # (w, h)
    is_correct: Optional[bool]
    fixation_count: int
    repeat_idx: int = 0
    # coco_search18 only: the searched category (`target_object`). 26 images are searched
    # for two different targets, and their two trials share one canonical `trial_key`
    # (see `_canonical_coco_image_name`); (target_category, trial_key) tells them apart.
    # None for every other dataset. Not read here.
    target_category: Optional[str] = None


def map_xy_aspect_fit_pad(
    xy: np.ndarray,
    orig_size: Tuple[int, int],
    target_size: Tuple[int, int],
) -> np.ndarray:
    """Apply the same aspect-fit + center-pad mapping used by
    `preprocessing.targets.resize_and_pad_to_size_np` to xy points.
    """
    if xy.size == 0:
        return xy.astype(float)
    ow, oh = float(orig_size[0]), float(orig_size[1])
    tw, th = float(target_size[0]), float(target_size[1])
    if ow <= 0 or oh <= 0 or tw <= 0 or th <= 0:
        return xy.astype(float)
    scale = min(tw / ow, th / oh)
    new_w = max(1, int(round(ow * scale)))
    new_h = max(1, int(round(oh * scale)))
    new_w = min(new_w, int(tw))
    new_h = min(new_h, int(th))
    x_offset = int(th // 2 - new_h // 2)  # not used but kept for symmetry
    x_pad = int(tw // 2 - new_w // 2)
    y_pad = int(th // 2 - new_h // 2)
    out = np.empty_like(xy, dtype=float)
    out[:, 0] = xy[:, 0].astype(float) * scale + x_pad
    out[:, 1] = xy[:, 1].astype(float) * scale + y_pad
    return out


def snap_to_grid(
    xy: np.ndarray,
    image_size: Tuple[int, int],
    grid_size: Tuple[int, int] = (10, 10),
) -> np.ndarray:
    """Snap fixations to grid-cell centres and pool consecutive identical cells.

    Parameters
    ----------
    xy : (N, 2) float array of (x, y) fixations in the *image_size* frame.
    image_size : (width, height) of the image in pixels.
    grid_size : (grid_w, grid_h) — cols map to the x-axis, rows to the y-axis.

    Returns
    -------
    (M, 2) float array with M ≤ N.  Each fixation is replaced by the centre
    of its grid cell, then consecutive fixations landing in the same cell are
    merged into one.
    """
    if xy.size == 0:
        return np.asarray(xy, dtype=float)
    W, H = float(image_size[0]), float(image_size[1])
    n_cols, n_rows = int(grid_size[0]), int(grid_size[1])
    cell_w = W / n_cols
    cell_h = H / n_rows
    arr = np.asarray(xy, dtype=float).reshape(-1, 2)
    col_idx = np.clip(np.floor(arr[:, 0] / cell_w).astype(int), 0, n_cols - 1)
    row_idx = np.clip(np.floor(arr[:, 1] / cell_h).astype(int), 0, n_rows - 1)
    cx = (col_idx + 0.5) * cell_w
    cy = (row_idx + 0.5) * cell_h
    snapped = np.column_stack([cx, cy])
    # Remove consecutive fixations that land in the same cell.
    keep = np.ones(len(snapped), dtype=bool)
    keep[1:] = (col_idx[1:] != col_idx[:-1]) | (row_idx[1:] != row_idx[:-1])
    return snapped[keep]


def snap_to_grid_indices(
    xy: np.ndarray,
    image_size: Tuple[int, int],
    grid_size: Tuple[int, int] = (10, 10),
) -> Tuple[np.ndarray, np.ndarray]:
    """Snap fixations to grid-cell indices and pool consecutive identical cells.

    Uses the same floor-division logic and consecutive-dedup as ``snap_to_grid``
    for exact consistency, but also returns the grid indices alongside pixel centers.

    Parameters
    ----------
    xy : (N, 2) float array of (x, y) fixations in the *image_size* frame.
    image_size : (width, height) of the image in pixels.
    grid_size : (grid_w, grid_h).

    Returns
    -------
    pixel_centers : (M, 2) float array — pixel centre of each snapped grid cell.
    grid_indices  : (M, 2) int array  — (col, row) grid index of each snapped cell.
    Both arrays have the same M (consecutive same-cell fixations merged into one).
    """
    if xy.size == 0:
        return np.empty((0, 2), dtype=float), np.empty((0, 2), dtype=int)
    W, H = float(image_size[0]), float(image_size[1])
    n_cols, n_rows = int(grid_size[0]), int(grid_size[1])
    cell_w = W / n_cols
    cell_h = H / n_rows
    arr = np.asarray(xy, dtype=float).reshape(-1, 2)
    col_idx = np.clip(np.floor(arr[:, 0] / cell_w).astype(int), 0, n_cols - 1)
    row_idx = np.clip(np.floor(arr[:, 1] / cell_h).astype(int), 0, n_rows - 1)
    cx = (col_idx + 0.5) * cell_w
    cy = (row_idx + 0.5) * cell_h
    pixel_centers = np.column_stack([cx, cy])
    grid_indices = np.column_stack([col_idx, row_idx])
    # Remove consecutive fixations that land in the same cell.
    keep = np.ones(len(pixel_centers), dtype=bool)
    keep[1:] = (col_idx[1:] != col_idx[:-1]) | (row_idx[1:] != row_idx[:-1])
    return pixel_centers[keep], grid_indices[keep]


def compute_dva_grid_size(
    img_size_dva: Tuple[float, float],
    cell_size_dva: float,
) -> Tuple[int, int]:
    """Compute a (rows, cols) grid so each cell spans ~cell_size_dva × cell_size_dva dva.

    Parameters
    ----------
    img_size_dva : (width_dva, height_dva) of the image in degrees of visual angle.
    cell_size_dva : desired cell edge length in degrees of visual angle.

    Returns
    -------
    (rows, cols) such that rows ≈ height_dva / cell_size_dva,
    cols ≈ width_dva / cell_size_dva.  Both are at least 1.
    """
    if cell_size_dva <= 0:
        raise ValueError(f"cell_size_dva must be > 0, got {cell_size_dva}")
    w_dva, h_dva = float(img_size_dva[0]), float(img_size_dva[1])
    cols = max(1, round(w_dva / cell_size_dva))
    rows = max(1, round(h_dva / cell_size_dva))
    return (rows, cols)


def _finite_xy(arr: np.ndarray) -> np.ndarray:
    if arr.size == 0:
        return arr.astype(float)
    return arr[np.isfinite(arr).all(axis=1)].astype(float)


def _drop_initial_center_fixation(xy: np.ndarray) -> np.ndarray:
    """Drop the leading fixation if it exists.

    Used for datasets whose recording protocol forces an initial central
    fixation (coco_search18, natural_design, waldo). The model benchmark
    treats its center fixation as 'step 0' (not counted in the cumulative
    curve), so dropping the human's leading center fixation aligns step 1
    of both curves to the first *post-center* saccade.
    """
    if xy.shape[0] <= 1:
        return xy[:0]  # return empty so the trial is filtered out
    return xy[1:]


def _canonical_coco_image_name(name: str) -> str:
    candidate = Path(str(name).strip()).name
    if not candidate:
        return candidate
    stem = Path(candidate).stem
    suffix = Path(candidate).suffix.lower() or ".jpg"
    if re.fullmatch(r"100000\d{6}", stem):
        stem = "000000" + stem[-6:]
    return f"{stem}{suffix}"


# ---------------------------------------------------------------------------
# COCO-Search18
# ---------------------------------------------------------------------------

def load_coco_search18_humans(
    coco18_root: Path = Path(_VLM_DATASETS_ROOT + "/VS/coco18_test_dataset"),
) -> Tuple[List[HumanTrial], int, int]:
    human_data_root = coco18_root / "human_data"
    scanpaths_root = human_data_root / "human_scanpaths"
    trial_properties_path = human_data_root / "trials_properties.json"

    with trial_properties_path.open("r", encoding="utf-8") as f:
        props = json.load(f)
    if not isinstance(props, list):
        raise RuntimeError(f"{trial_properties_path}: expected list")

    size_by_image: Dict[str, Tuple[int, int]] = {}
    for item in props:
        if not isinstance(item, dict):
            continue
        name = item.get("image")
        if not isinstance(name, str) or not name:
            continue
        canon = _canonical_coco_image_name(name)
        w = int(item.get("image_width", 0) or 0)
        h = int(item.get("image_height", 0) or 0)
        if w > 0 and h > 0:
            size_by_image[canon] = (w, h)

    trials: List[HumanTrial] = []
    subject_files = sorted(scanpaths_root.glob("*.json"))
    subjects_seen: set[str] = set()
    trial_keys_seen: set[str] = set()

    for path in subject_files:
        try:
            with path.open("r", encoding="utf-8") as f:
                raw = json.load(f)
        except Exception:
            continue
        if not isinstance(raw, dict):
            continue

        subject_id = path.stem
        if subject_id.endswith("_scanpaths"):
            subject_id = subject_id[: -len("_scanpaths")]
        subjects_seen.add(subject_id)

        for image_key_raw, entry in raw.items():
            if not isinstance(entry, dict):
                continue
            canon_key = _canonical_coco_image_name(image_key_raw)
            x = np.asarray(entry.get("X", []), dtype=float)
            y = np.asarray(entry.get("Y", []), dtype=float)
            n = min(x.size, y.size)
            if n == 0:
                continue
            xy = _finite_xy(np.column_stack((x[:n], y[:n])))
            if xy.shape[0] == 0:
                continue
            # coco_search18 protocol forces an initial central fixation; drop it
            # so cumulative-found step 1 aligns with model step 1 (first LOOK).
            xy = _drop_initial_center_fixation(xy)
            if xy.shape[0] == 0:
                continue
            target_found = entry.get("target_found")
            is_correct = bool(target_found) if isinstance(target_found, bool) else None
            orig_size = size_by_image.get(canon_key, (0, 0))
            if orig_size == (0, 0):
                continue
            trial_keys_seen.add(canon_key)
            trials.append(HumanTrial(
                subject_id=subject_id,
                trial_key=canon_key,
                xy=xy,
                orig_image_size=orig_size,
                is_correct=is_correct,
                fixation_count=int(xy.shape[0]),
                target_category=(str(entry["target_object"])
                                 if entry.get("target_object") is not None else None),
            ))

    return trials, len(subjects_seen), len(trial_keys_seen)


# ---------------------------------------------------------------------------
# Natural Design
# ---------------------------------------------------------------------------

NUM_ND_IMAGES = 240
NUM_ND_TRIALS_PER_SUBJECT = 480


def load_natural_design_humans(
    nd_root: Path = Path(_VLM_DATASETS_ROOT + "/VS/natural_desgin"),
) -> Tuple[List[HumanTrial], int, int]:
    from scipy.io import loadmat
    psy_root = nd_root / "psy"
    subjects_dir = psy_root / "ProcessScanpath_naturaldesign"
    seq_path = psy_root / "naturaldesign_seq.mat"
    seq = np.asarray(loadmat(seq_path, squeeze_me=True)["seq"]).ravel()

    # canonical natural_design display: 1024w x 1280h? actually image is 1280x1024
    # Stimuli are 1280x1024; xy is recorded in stimulus pixel frame.
    canonical_size = (1280, 1024)

    subject_files = sorted(
        p for p in subjects_dir.glob("subj*.mat") if not p.stem.endswith("_oracle")
    )

    trials: List[HumanTrial] = []
    subjects_seen: set[str] = set()
    trial_keys_seen: set[str] = set()

    for mat_path in subject_files:
        data = loadmat(mat_path, squeeze_me=True, struct_as_record=False)
        fix_data = data["FixData"]
        fix_x = fix_data.Fix_posx
        fix_y = fix_data.Fix_posy
        subjclickwrong = np.asarray(data["subjclickwrong"]).ravel()
        if fix_x.shape[0] != NUM_ND_TRIALS_PER_SUBJECT:
            continue

        subject_id = mat_path.stem
        subjects_seen.add(subject_id)
        for trial_idx in range(NUM_ND_TRIALS_PER_SUBJECT):
            x = np.atleast_1d(np.asarray(fix_x[trial_idx])).astype(float).ravel()
            y = np.atleast_1d(np.asarray(fix_y[trial_idx])).astype(float).ravel()
            n = min(x.size, y.size)
            if n == 0:
                continue
            xy = _finite_xy(np.column_stack((x[:n], y[:n])))
            if xy.shape[0] == 0:
                continue
            # natural_design protocol forces an initial central fixation; drop it.
            xy = _drop_initial_center_fixation(xy)
            if xy.shape[0] == 0:
                continue
            is_correct = None
            if trial_idx < subjclickwrong.size:
                v = subjclickwrong[trial_idx]
                try:
                    if not np.isnan(float(v)):
                        is_correct = bool(int(v) == 0)
                except (TypeError, ValueError):
                    pass
            # Image index mapping from seq: ((seq[t]-1) % 240) + 1
            if trial_idx >= seq.size:
                continue
            sv = seq[trial_idx]
            try:
                if np.isnan(float(sv)):
                    continue
            except (TypeError, ValueError):
                continue
            image_idx = int(((int(sv) - 1) % NUM_ND_IMAGES) + 1)
            trial_key = f"{image_idx:03d}"
            repeat_idx = (int(sv) - 1) // NUM_ND_IMAGES
            trial_keys_seen.add(trial_key)
            trials.append(HumanTrial(
                subject_id=subject_id,
                trial_key=trial_key,
                xy=xy,
                orig_image_size=canonical_size,
                is_correct=is_correct,
                fixation_count=int(xy.shape[0]),
                repeat_idx=repeat_idx,
            ))

    return trials, len(subjects_seen), len(trial_keys_seen)


# ---------------------------------------------------------------------------
# Waldo
# ---------------------------------------------------------------------------

def load_waldo_humans(
    waldo_root: Path = Path(_VLM_DATASETS_ROOT + "/VS/waldo"),
    canonical_size: Tuple[int, int] = (1280, 1028),
) -> Tuple[List[HumanTrial], int, int]:
    from scipy.io import loadmat
    psy_root = waldo_root / "psy"
    subjects_dir = psy_root / "ProcessScanpath_waldo"
    seq_path = psy_root / "waldo_seq.mat"
    waldo_mat_path = psy_root / "waldo.mat"

    target_data = loadmat(waldo_mat_path, squeeze_me=True)
    my_data = target_data["MyData"]
    target_names: List[str] = []
    for entry in my_data:
        name = entry["targetname"] if hasattr(entry, "__getitem__") else getattr(entry, "targetname")
        if isinstance(name, np.ndarray):
            name = name.item()
        target_names.append(str(name))

    seq = np.asarray(loadmat(seq_path, squeeze_me=True)["seq"]).ravel()
    num_trials = int(seq.shape[0])

    subject_files = sorted(
        p for p in subjects_dir.glob("subj*.mat") if not p.stem.endswith("_oracle")
    )

    trials: List[HumanTrial] = []
    subjects_seen: set[str] = set()
    trial_keys_seen: set[str] = set()

    for mat_path in subject_files:
        data = loadmat(mat_path, squeeze_me=True, struct_as_record=False)
        fix_data = data["FixData"]
        fix_x = fix_data.Fix_posx
        fix_y = fix_data.Fix_posy
        subjclickwrong = np.asarray(data["subjclickwrong"]).ravel()
        if fix_x.shape[0] != num_trials:
            continue

        subject_id = mat_path.stem
        subjects_seen.add(subject_id)
        for t in range(num_trials):
            x = np.atleast_1d(np.asarray(fix_x[t])).astype(float).ravel()
            y = np.atleast_1d(np.asarray(fix_y[t])).astype(float).ravel()
            n = min(x.size, y.size)
            if n == 0:
                continue
            xy = _finite_xy(np.column_stack((x[:n], y[:n])))
            if xy.shape[0] == 0:
                continue
            # waldo protocol forces an initial central fixation; drop it.
            xy = _drop_initial_center_fixation(xy)
            if xy.shape[0] == 0:
                continue
            is_correct = None
            if t < subjclickwrong.size:
                v = subjclickwrong[t]
                try:
                    if not np.isnan(float(v)):
                        is_correct = bool(int(v) == 0)
                except (TypeError, ValueError):
                    pass
            sv = seq[t]
            try:
                if np.isnan(float(sv)):
                    continue
            except (TypeError, ValueError):
                continue
            idx_in_table = int(sv) - 1
            if not (0 <= idx_in_table < len(target_names)):
                continue
            stim_name = target_names[idx_in_table]  # e.g. cropped_5_11.jpg
            trial_key = Path(stim_name).stem  # cropped_5_11
            trial_keys_seen.add(trial_key)
            trials.append(HumanTrial(
                subject_id=subject_id,
                trial_key=trial_key,
                xy=xy,
                orig_image_size=canonical_size,
                is_correct=is_correct,
                fixation_count=int(xy.shape[0]),
            ))

    return trials, len(subjects_seen), len(trial_keys_seen)


# ---------------------------------------------------------------------------
# AiR-D (VQA - no spatial)
# ---------------------------------------------------------------------------

def load_aird_humans(
    aird_root: Path = Path(_VLM_DATASETS_ROOT + "/VQA/AiR_D"),
    sizes_json: Path = AIR_D_SIZES_JSON,
    qid_subset_json: Path = AIR_D_QID_SUBSET_JSON,
) -> Tuple[List[HumanTrial], int, int]:
    from scipy.io import loadmat
    fix_root = aird_root / "air-fixations" / "fix"
    answers_path = aird_root / "air-fixations" / "consolidated_answers.json"
    questions_path = aird_root / "GQA" / "val_balanced_questions.json"

    with answers_path.open("r", encoding="utf-8") as f:
        answer_data = json.load(f)
    with questions_path.open("r", encoding="utf-8") as f:
        questions = json.load(f)

    if "answer" not in answer_data:
        return [], 0, 0
    gt_by_qid = {qid: str(v).strip().lower() for qid, v in answer_data["answer"].items()}

    qid_sizes = _load_qid_size_sidecar(sizes_json)
    qid_subset = _load_air_d_qid_subset(qid_subset_json) or set(qid_sizes.keys())

    trials: List[HumanTrial] = []
    subjects_seen: set[str] = set()
    trial_keys_seen: set[str] = set()

    if not fix_root.exists():
        return [], 0, 0

    for q_dir in fix_root.iterdir():
        if not q_dir.is_dir():
            continue
        qid = q_dir.name
        if qid not in qid_subset:
            continue
        if qid not in gt_by_qid or qid not in questions:
            continue
        gt = gt_by_qid[qid]
        orig_size = qid_sizes.get(qid)
        if orig_size is None:
            continue
        trial_keys_seen.add(qid)
        for mat_path in sorted(q_dir.glob("*.mat")):
            subject_id = mat_path.stem
            try:
                data = loadmat(mat_path, squeeze_me=True)
            except Exception:
                continue
            xy_raw = data.get("xy")
            if xy_raw is None:
                continue
            xy = np.asarray(xy_raw, dtype=float)
            if xy.ndim != 2:
                continue
            if xy.shape[1] != 2 and xy.shape[0] == 2:
                xy = xy.T
            if xy.shape[1] != 2:
                continue
            xy = _finite_xy(xy)
            if xy.shape[0] == 0:
                continue
            subj_answer = answer_data.get(subject_id, {}).get(qid)
            is_correct: Optional[bool]
            if subj_answer is None or (isinstance(subj_answer, float) and math.isnan(subj_answer)):
                is_correct = None
            else:
                is_correct = bool(str(subj_answer).strip().lower() == gt)
            subjects_seen.add(subject_id)
            trials.append(HumanTrial(
                subject_id=subject_id,
                trial_key=qid,
                xy=xy,
                orig_image_size=orig_size,
                is_correct=is_correct,
                fixation_count=int(xy.shape[0]),
            ))

    return trials, len(subjects_seen), len(trial_keys_seen)


# ---------------------------------------------------------------------------
# VQA-MHUG (VQA - no spatial)
# ---------------------------------------------------------------------------

def load_vqa_mhug_humans(
    mhug_root: Path = Path(_VLM_DATASETS_ROOT + "/VQA/VQA_MHUG"),
    plate: str = "imgplate",
    sizes_json: Path = VQA_MHUG_SIZES_JSON,
) -> Tuple[List[HumanTrial], int, int]:
    mhug_dir = mhug_root / "mhug"
    gaze_path = mhug_dir / "vqa-mhug_gaze.pickle"
    answers_path = mhug_dir / "vqa-mhug_answers.pickle"
    bbox_path = mhug_dir / "vqa-mhug_bboxes.pickle"
    if not gaze_path.exists() or not answers_path.exists() or not bbox_path.exists():
        return [], 0, 0
    with gaze_path.open("rb") as f:
        gaze_df = pickle.load(f)
    with answers_path.open("rb") as f:
        answers_df = pickle.load(f)
    with bbox_path.open("rb") as f:
        bbox_df = pickle.load(f)

    qid_sizes = _load_qid_size_sidecar(sizes_json)

    # Filter to accurate eye, then to chosen plate.
    try:
        gaze_df = gaze_df.query("eye == accurate_eye")
    except Exception:
        pass
    gaze_df = gaze_df[gaze_df["plate"] == plate]

    trials: List[HumanTrial] = []
    subjects_seen: set[str] = set()
    trial_keys_seen: set[str] = set()

    qids = list(gaze_df.index.get_level_values(0).unique())
    for qid_value in qids:
        qid_str = str(qid_value)
        if qid_str not in qid_sizes:
            continue
        orig_size = qid_sizes[qid_str]
        # IMG-token bbox (display rectangle of the image during the imgplate
        # epoch). Fixations falling outside this rectangle are dropped before
        # being remapped into image-pixel coordinates -- mirrors the
        # `vqa_mhug_scanpath_inspection.py` reference loader.
        if qid_value not in bbox_df.index:
            continue
        bbox_rows = bbox_df.loc[[qid_value]]
        img_rows = bbox_rows[bbox_rows["token"] == "IMG"]
        if img_rows.empty:
            continue
        r = img_rows.iloc[0]
        xmin = float(r["xmin"]); ymin = float(r["ymin"])
        xmax = float(r["xmax"]); ymax = float(r["ymax"])
        bw = max(xmax - xmin, 1e-6); bh = max(ymax - ymin, 1e-6)
        w_img, h_img = int(orig_size[0]), int(orig_size[1])
        try:
            qgaze = gaze_df.loc[qid_value]
        except KeyError:
            continue
        if hasattr(qgaze, "index") and qgaze.empty:
            continue
        on_img = (
            (qgaze["x"] >= xmin) & (qgaze["x"] <= xmax)
            & (qgaze["y"] >= ymin) & (qgaze["y"] <= ymax)
        )
        qgaze = qgaze[on_img]
        if qgaze.empty:
            continue
        try:
            qans = answers_df.loc[qid_value] if qid_value in answers_df.index else None
        except Exception:
            qans = None
        trial_keys_seen.add(qid_str)
        participants = sorted(qgaze.index.get_level_values(0).unique(), key=lambda s: str(s))
        for participant in participants:
            sub = qgaze.loc[participant].sort_index()
            xy_screen = sub[["x", "y"]].to_numpy(dtype=float)
            xy_screen = _finite_xy(xy_screen)
            if xy_screen.shape[0] == 0:
                continue
            xy = np.empty_like(xy_screen, dtype=float)
            xy[:, 0] = (xy_screen[:, 0] - xmin) / bw * w_img
            xy[:, 1] = (xy_screen[:, 1] - ymin) / bh * h_img
            is_correct: Optional[bool] = None
            if qans is not None and not (hasattr(qans, "empty") and qans.empty):
                try:
                    if participant in qans.index:
                        row = qans.loc[participant]
                        acc = row.get("accuracy") if hasattr(row, "get") else row["accuracy"]
                        if acc is not None and not (isinstance(acc, float) and math.isnan(float(acc))):
                            is_correct = bool(float(acc) == 1.0)
                except Exception:
                    pass
            subj_id = str(participant)
            subjects_seen.add(subj_id)
            trials.append(HumanTrial(
                subject_id=subj_id,
                trial_key=qid_str,
                xy=xy,
                orig_image_size=(w_img, h_img),
                is_correct=is_correct,
                fixation_count=int(xy.shape[0]),
            ))

    return trials, len(subjects_seen), len(trial_keys_seen)


# ---------------------------------------------------------------------------
# Curve aggregation
# ---------------------------------------------------------------------------

@dataclass
class HumanCurveData:
    """Per-step mean and SEM across subjects (or simple horizontal accuracy
    line for VQA datasets).
    """
    x_vals: List[int]
    mean: List[float]
    sem: List[float]
    n_subjects: int
    n_trials_used: int
    is_horizontal: bool = False  # True for VQA: single accuracy value


def _per_subject_curve(
    per_subject_pairs: Dict[str, List[Tuple[Optional[int], int]]],
    max_fix: int,
    metric: str,  # "found", "miss", or "finished"
) -> Tuple[List[float], List[float], int]:
    """Compute mean ± SEM across subjects of cumulative-found / miss /
    finished by-step.

    `per_subject_pairs[subj] = [(found_at_step_or_None, terminal_step), ...]`
    """
    x_vals = list(range(1, max_fix + 1))
    subject_curves: List[List[float]] = []
    for subj, pairs in per_subject_pairs.items():
        n = len(pairs)
        if n == 0:
            continue
        ys: List[float] = []
        for k in x_vals:
            if metric == "found":
                # cumulative found by step k
                c = sum(
                    1 for (found_at, _term) in pairs
                    if (found_at is not None and found_at <= k)
                )
            elif metric == "finished":
                # cumulative finished (hit or miss) by step k
                c = sum(1 for (_fa, term) in pairs if term <= k)
            else:  # miss
                c = sum(
                    1 for (found_at, term) in pairs
                    if (term <= k and (found_at is None or found_at > k))
                )
            ys.append(100.0 * c / float(n))
        subject_curves.append(ys)

    if not subject_curves:
        return ([0.0] * max_fix, [0.0] * max_fix, 0)

    arr = np.asarray(subject_curves, dtype=float)
    mean = arr.mean(axis=0).tolist()
    if arr.shape[0] > 1:
        sem = (arr.std(axis=0, ddof=1) / math.sqrt(arr.shape[0])).tolist()
    else:
        sem = [0.0] * arr.shape[1]
    return mean, sem, arr.shape[0]


def _repeat_aware_subject_curve(
    per_subject_per_trial: Dict[str, Dict[str, List[Tuple[Optional[int], int]]]],
    max_fix: int,
    metric: str,  # "found", "miss", or "finished"
) -> Tuple[List[float], List[float], int]:
    """Like `_per_subject_curve`, but averages repeats within a trial first.

    `per_subject_per_trial[subj][trial_key] = [(found_at_or_None, terminal), ...]`
    with one entry per repeat (session) of that trial for that subject. For
    datasets where every trial has exactly one repeat this is numerically
    identical to `_per_subject_curve` on the flattened pairs.
    """
    x_vals = list(range(1, max_fix + 1))
    subject_curves: List[List[float]] = []
    for subj, per_trial in per_subject_per_trial.items():
        trial_groups = [pairs for pairs in per_trial.values() if pairs]
        if not trial_groups:
            continue
        ys: List[float] = []
        for k in x_vals:
            trial_fracs: List[float] = []
            for pairs in trial_groups:
                n_rep = len(pairs)
                if metric == "found":
                    c = sum(
                        1 for (found_at, _term) in pairs
                        if (found_at is not None and found_at <= k)
                    )
                elif metric == "finished":
                    c = sum(1 for (_fa, term) in pairs if term <= k)
                else:  # miss
                    c = sum(
                        1 for (found_at, term) in pairs
                        if (term <= k and (found_at is None or found_at > k))
                    )
                trial_fracs.append(100.0 * c / float(n_rep))
            ys.append(sum(trial_fracs) / float(len(trial_fracs)))
        subject_curves.append(ys)

    if not subject_curves:
        return ([0.0] * max_fix, [0.0] * max_fix, 0)

    arr = np.asarray(subject_curves, dtype=float)
    mean = arr.mean(axis=0).tolist()
    if arr.shape[0] > 1:
        sem = (arr.std(axis=0, ddof=1) / math.sqrt(arr.shape[0])).tolist()
    else:
        sem = [0.0] * arr.shape[1]
    return mean, sem, arr.shape[0]


def compute_human_vs_curves(
    human_trials: Sequence[HumanTrial],
    model_trial_keys: set,
    model_image_size: Tuple[int, int],
    fovea_radius_px: float,
    target_mask_lookup: Dict[str, np.ndarray],
    max_fix: int,
    hit_criterion: str = "bounding_box",
    grid_size: Optional[Tuple[int, int]] = None,
) -> Tuple[HumanCurveData, HumanCurveData, HumanCurveData, HumanCurveData]:
    """Returns (cumulative_whole, cumulative_oracle, miss_whole, miss_oracle).

    `hit_criterion` selects bounding-box (default) vs mask oracle overlap.
    If `grid_size` is given (rows, cols), fixations are snapped to grid-cell
    centres and consecutive same-cell duplicates are pooled before any curve
    computation.
    """
    from brainscore.benchmarks.active_vision._vendor.vlm.vs_eval import (  # avbench: was analysis.performance_curve_analysis
        _fovea_box_target_overlap,
        _grid_cell_hits_bbox,
        _target_bbox_from_mask,
    )

    used_keys: set[str] = set()
    # subject_id -> trial_key -> [(found_at_or_None, terminal), ...] (one entry
    # per repeat/session of that trial for that subject).
    per_subject_whole: Dict[str, Dict[str, List[Tuple[Optional[int], int]]]] = {}
    per_subject_oracle: Dict[str, Dict[str, List[Tuple[Optional[int], int]]]] = {}

    bbox_cache: Dict[str, Optional[Tuple[int, int, int, int]]] = {}

    for ht in human_trials:
        if ht.trial_key not in model_trial_keys:
            continue
        mask = target_mask_lookup.get(ht.trial_key)
        if mask is None:
            continue
        used_keys.add(ht.trial_key)
        if ht.xy.shape[0] == 0:
            continue
        xy_mapped = map_xy_aspect_fit_pad(ht.xy, ht.orig_image_size, model_image_size)
        if grid_size is not None:
            xy_mapped = snap_to_grid(xy_mapped, model_image_size, grid_size)
        # whole_scanpath: termination = total fixations, correct = is_correct flag
        terminal = int(xy_mapped.shape[0])
        ic = bool(ht.is_correct) if ht.is_correct is not None else False
        whole_pair = (terminal if ic else None, terminal)

        if ht.trial_key not in bbox_cache:
            bbox_cache[ht.trial_key] = _target_bbox_from_mask(mask, threshold=0.5)
        target_bbox = bbox_cache[ht.trial_key]

        # oracle: per-step hit check
        # With grid snapping the seen region is the full grid cell; use
        # cell-vs-bbox overlap.  Without snapping, use the fovea-box.
        oracle_found_at: Optional[int] = None
        for k_idx in range(xy_mapped.shape[0]):
            cx = float(xy_mapped[k_idx, 0])
            cy = float(xy_mapped[k_idx, 1])
            if grid_size is not None:
                hit = _grid_cell_hits_bbox(cx, cy, model_image_size, grid_size, target_bbox)
            else:
                icx = int(round(cx))
                icy = int(round(cy))
                if icx < 0 or icy < 0 or icx >= model_image_size[0] or icy >= model_image_size[1]:
                    continue
                hit = _fovea_box_target_overlap(
                    mask=mask,
                    target_bbox=target_bbox,
                    center_xy=(icx, icy),
                    fovea_radius_px=float(fovea_radius_px),
                    criterion=hit_criterion,
                )
            if hit:
                oracle_found_at = k_idx + 1
                break
        oracle_pair = (oracle_found_at, terminal)

        per_subject_whole.setdefault(ht.subject_id, {}).setdefault(ht.trial_key, []).append(whole_pair)
        per_subject_oracle.setdefault(ht.subject_id, {}).setdefault(ht.trial_key, []).append(oracle_pair)

    x_vals = list(range(1, max_fix + 1))
    mean_w, sem_w, ns = _repeat_aware_subject_curve(per_subject_whole, max_fix, "found")
    mean_o, sem_o, _ = _repeat_aware_subject_curve(per_subject_oracle, max_fix, "found")
    mean_mw, sem_mw, _ = _repeat_aware_subject_curve(per_subject_whole, max_fix, "miss")
    mean_mo, sem_mo, _ = _repeat_aware_subject_curve(per_subject_oracle, max_fix, "miss")

    nt = len(used_keys)
    return (
        HumanCurveData(x_vals, mean_w, sem_w, ns, nt, False),
        HumanCurveData(x_vals, mean_o, sem_o, ns, nt, False),
        HumanCurveData(x_vals, mean_mw, sem_mw, ns, nt, False),
        HumanCurveData(x_vals, mean_mo, sem_mo, ns, nt, False),
    )


def compute_human_vqa_curves(
    human_trials: Sequence[HumanTrial],
    model_trial_keys: set,
    max_fix: int,
    grid_size: Optional[Tuple[int, int]] = None,
) -> Tuple[HumanCurveData, HumanCurveData]:
    """For VQA datasets there is no spatial GT, so only the `whole_scanpath`
    mode is meaningful. Build cumulative-found / cumulative-missed curves over
    the number of fixations the participant actually made before answering.

    Per (subject, trial):
        - terminal_step = fixation_count (number of fixations recorded)
        - found_at_step = terminal_step if `is_correct` else None
    Then aggregate across subjects with `_per_subject_curve` (mean ± SEM
    across subjects, same convention as VS curves).
    """
    per_subject_pairs: Dict[str, List[Tuple[Optional[int], int]]] = {}
    used_keys: set = set()
    for ht in human_trials:
        if ht.trial_key not in model_trial_keys:
            continue
        if ht.is_correct is None:
            continue
        if grid_size is not None and ht.xy is not None and ht.xy.size > 0:
            snapped_xy = snap_to_grid(ht.xy, ht.orig_image_size, grid_size)
            terminal = max(1, int(snapped_xy.shape[0]))
        else:
            terminal = max(1, int(ht.fixation_count))
        found_at = terminal if bool(ht.is_correct) else None
        per_subject_pairs.setdefault(ht.subject_id, []).append((found_at, terminal))
        used_keys.add(ht.trial_key)

    x_vals = list(range(1, max_fix + 1))
    if not per_subject_pairs:
        zero = [0.0] * max_fix
        return (
            HumanCurveData(x_vals, zero, zero, 0, 0, False),
            HumanCurveData(x_vals, zero, zero, 0, 0, False),
        )

    mean_f, sem_f, ns = _per_subject_curve(per_subject_pairs, max_fix, "found")
    mean_m, sem_m, _ = _per_subject_curve(per_subject_pairs, max_fix, "miss")
    nt = len(used_keys)
    return (
        HumanCurveData(x_vals, mean_f, sem_f, ns, nt, False),
        HumanCurveData(x_vals, mean_m, sem_m, ns, nt, False),
    )


# Loader registry used by analysis scripts.
HUMAN_LOADERS: Dict[str, Any] = {
    "coco_search18": load_coco_search18_humans,
    "natural_design": load_natural_design_humans,
    "waldo": load_waldo_humans,
    "AiR_D": load_aird_humans,
    "VQA_MHUG": load_vqa_mhug_humans,
}

VQA_DATASETS = {"AiR_D", "VQA_MHUG"}
VS_DATASETS_WITH_HUMANS = {"coco_search18", "natural_design", "waldo"}

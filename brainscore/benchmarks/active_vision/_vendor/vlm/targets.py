# ruff: noqa: F401, F601, F841
# Copied unchanged from the analysis code of the paper (README.md)
# Local edits (if any) are marked with "# avbench:" comments. Do not edit otherwise;
# re-vendor instead, so the port stays diffable against the source.
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image


def _normalize_size_xy(size_xy: Sequence[int]) -> Tuple[int, int]:
    if len(size_xy) != 2:
        raise ValueError("size_xy must contain exactly two values in (w,h) order")
    target_w = int(size_xy[0])
    target_h = int(size_xy[1])
    if target_w <= 0 or target_h <= 0:
        raise ValueError("size_xy values must be positive integers in (w,h) order")
    return (target_w, target_h)


def resize_image(image: np.ndarray, target_size_xy: Sequence[int]) -> np.ndarray:
    try:
        import cv2  # type: ignore
    except Exception as e:
        raise RuntimeError("OpenCV is required for VS preprocessing (pip install opencv-python).") from e

    target_w, target_h = _normalize_size_xy(target_size_xy)
    original_height, original_width = image.shape[:2]
    scaling_factor = min(target_w / original_width, target_h / original_height)

    new_height = max(1, int(round(original_height * scaling_factor)))
    new_width = max(1, int(round(original_width * scaling_factor)))
    new_height = min(new_height, target_h)
    new_width = min(new_width, target_w)
    return cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_LINEAR)


def resize_and_pad_to_size_np(image: np.ndarray, img_size_xy: Sequence[int]) -> np.ndarray:
    target_w, target_h = _normalize_size_xy(img_size_xy)
    resized = resize_image(image=image, target_size_xy=(target_w, target_h))

    if resized.ndim == 2:
        padded = np.zeros((target_h, target_w), dtype=resized.dtype)
        y0 = int(target_h // 2 - resized.shape[0] // 2)
        x0 = int(target_w // 2 - resized.shape[1] // 2)
        padded[y0 : y0 + resized.shape[0], x0 : x0 + resized.shape[1]] = resized
        return padded

    channels = resized.shape[2]
    padded = np.zeros((target_h, target_w, channels), dtype=resized.dtype)
    y0 = int(target_h // 2 - resized.shape[0] // 2)
    x0 = int(target_w // 2 - resized.shape[1] // 2)
    padded[y0 : y0 + resized.shape[0], x0 : x0 + resized.shape[1], :] = resized
    return padded


def preprocess_pil_image_exact(img: Image.Image, img_size_xy: Sequence[int]) -> Image.Image:
    arr = np.asarray(img)
    padded = resize_and_pad_to_size_np(arr, img_size_xy)
    if padded.ndim == 2:
        return Image.fromarray(padded.astype(np.uint8), mode="L")
    return Image.fromarray(padded.astype(np.uint8), mode="RGB")


def get_lenient_gt_target_locs(mask: np.ndarray, img_size_xy: Sequence[int], grid_size_xy: Sequence[int]) -> np.ndarray:
    try:
        from skimage.measure import block_reduce  # type: ignore
    except Exception as e:
        raise RuntimeError("scikit-image is required for lenient target mapping (pip install scikit-image).") from e

    target_w, target_h = _normalize_size_xy(img_size_xy)
    grid_w, grid_h = _normalize_size_xy(grid_size_xy)
    block_h = max(1, target_h // grid_h)
    block_w = max(1, target_w // grid_w)
    reduced = block_reduce(mask, (block_h, block_w), np.max)
    reduced = reduced[0:grid_h, 0:grid_w]
    return reduced.flatten()


def load_mask_and_compute_lenient_target_locs(
    target_mask_path: Optional[str], img_size_xy: Sequence[int], grid_size_xy: Sequence[int]
) -> Optional[List[float]]:
    if not target_mask_path:
        return None

    p = Path(target_mask_path)
    if not p.exists():
        return None

    if p.suffix.lower() == ".npy":
        raw = np.load(str(p))
    else:
        raw = np.asarray(Image.open(p))

    if raw.ndim == 3:
        raw = raw[..., 0]
    if raw.max() > 1:
        raw = raw / 255.0

    padded = resize_and_pad_to_size_np(raw.astype(np.float64), img_size_xy)
    locs = get_lenient_gt_target_locs(padded, img_size_xy, grid_size_xy)
    return [float(v) for v in locs.tolist()]


def load_mask_for_continuous_eval(
    target_mask_path: Optional[str],
    img_size_xy: Sequence[int],
) -> Optional[np.ndarray]:
    if not target_mask_path:
        return None

    p = Path(target_mask_path)
    if not p.exists():
        return None

    if p.suffix.lower() == ".npy":
        raw = np.load(str(p))
    else:
        raw = np.asarray(Image.open(p))

    if raw.ndim == 3:
        raw = raw[..., 0]
    raw = raw.astype(np.float32)
    if raw.size == 0:
        return None
    max_v = float(np.max(raw))
    if max_v > 1.0:
        raw = raw / 255.0

    padded = resize_and_pad_to_size_np(raw, img_size_xy)
    return np.clip(padded, 0.0, 1.0).astype(np.float32)

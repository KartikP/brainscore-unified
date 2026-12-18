# Written by Aziz Ktari. Edits are marked `# avbench:`.
"""Reconstruct cue and visual-search displays from released object patches."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image

from .constants import (
    DISPLAY_X_RANGE,
    DISPLAY_Y_RANGE,
    OBJECT_HALF_SIZE_DEG,
    STIMULUS,
)

BACKGROUND_RGB = (80, 80, 80)
VISIBLE_STIMULUS_ROWS = tuple(range(10)) + (11,)


def _object_id(value: float) -> int:
    if not math.isfinite(float(value)):
        raise ValueError(f"Invalid object id {value!r}")
    return int(value)


def object_patch(imageset: Path, object_id: int) -> Image.Image:
    path = imageset / f"{object_id}.bmp"
    if not path.is_file():
        raise FileNotFoundError(f"Missing object patch: {path}")
    with Image.open(path) as image:
        return image.convert("RGB")


def display_to_pixel(
    x_deg: float,
    y_deg: float,
    *,
    size: tuple[int, int],
) -> tuple[float, float]:
    width, height = size
    x = (x_deg - DISPLAY_X_RANGE[0]) / (
        DISPLAY_X_RANGE[1] - DISPLAY_X_RANGE[0]
    ) * width
    y = (DISPLAY_Y_RANGE[1] - y_deg) / (
        DISPLAY_Y_RANGE[1] - DISPLAY_Y_RANGE[0]
    ) * height
    return x, y


def _paste_at_degrees(
    canvas: Image.Image,
    patch: Image.Image,
    x_deg: float,
    y_deg: float,
) -> None:
    width, height = canvas.size
    object_width = round(
        2 * OBJECT_HALF_SIZE_DEG / (DISPLAY_X_RANGE[1] - DISPLAY_X_RANGE[0]) * width
    )
    object_height = round(
        2 * OBJECT_HALF_SIZE_DEG / (DISPLAY_Y_RANGE[1] - DISPLAY_Y_RANGE[0]) * height
    )
    resized = patch.resize((object_width, object_height), Image.Resampling.BILINEAR)
    center_x, center_y = display_to_pixel(x_deg, y_deg, size=canvas.size)
    left = round(center_x - object_width / 2)
    top = round(center_y - object_height / 2)
    canvas.paste(resized, (left, top))


def stimulus_records(raw_stimuli: np.ndarray) -> list[dict[str, int | float]]:
    values = np.asarray(raw_stimuli, dtype=float)
    if values.ndim != 2 or values.shape[1] < 5:
        raise ValueError(f"Unexpected SearchSti trial shape {values.shape}")
    records: list[dict[str, int | float]] = []
    for source_index in VISIBLE_STIMULUS_ROWS:
        if source_index >= len(values):
            raise ValueError(
                f"SearchSti has {len(values)} rows; expected visible row {source_index}"
            )
        row = values[source_index]
        object_id = _object_id(row[STIMULUS["object_id"]])
        if object_id == 9999:
            continue
        records.append(
            {
                "source_index": source_index,
                "object_id": object_id,
                "location_index": int(row[STIMULUS["location_index"]]),
                "x_deg": float(row[STIMULUS["x"]]),
                "y_deg": float(row[STIMULUS["y"]]),
                "role": int(row[STIMULUS["role"]]),
            }
        )
    return records


def render_search_scene(
    raw_stimuli: np.ndarray,
    imageset: Path,
    *,
    size: tuple[int, int] = (800, 600),
) -> tuple[Image.Image, list[dict[str, int | float]]]:
    canvas = Image.new("RGB", size, BACKGROUND_RGB)
    records = stimulus_records(raw_stimuli)
    for record in records:
        patch = object_patch(imageset, int(record["object_id"]))
        _paste_at_degrees(
            canvas, patch, float(record["x_deg"]), float(record["y_deg"])
        )
    return canvas, records


def render_cue_display(
    imageset: Path,
    cue_object_id: int,
    *,
    size: tuple[int, int] = (800, 600),
) -> Image.Image:
    canvas = Image.new("RGB", size, BACKGROUND_RGB)
    _paste_at_degrees(canvas, object_patch(imageset, cue_object_id), 0.0, 0.0)
    return canvas


def render_target_mask(
    x_deg: float,
    y_deg: float,
    *,
    size: tuple[int, int] = (800, 600),
) -> Image.Image:
    """Render the chosen target's known 2.4-degree square as a binary mask."""
    mask = Image.new("L", size, 0)
    width, height = size
    object_width = round(
        2 * OBJECT_HALF_SIZE_DEG / (DISPLAY_X_RANGE[1] - DISPLAY_X_RANGE[0]) * width
    )
    object_height = round(
        2 * OBJECT_HALF_SIZE_DEG / (DISPLAY_Y_RANGE[1] - DISPLAY_Y_RANGE[0]) * height
    )
    center_x, center_y = display_to_pixel(x_deg, y_deg, size=size)
    left = round(center_x - object_width / 2)
    top = round(center_y - object_height / 2)
    right = left + object_width
    bottom = top + object_height
    mask.paste(255, (left, top, right, bottom))
    return mask


def save_cue_assets(imageset: Path, cue_object_id: int, output_dir: Path) -> dict[str, str]:
    patches = output_dir / "patches"
    displays = output_dir / "displays"
    patches.mkdir(parents=True, exist_ok=True)
    displays.mkdir(parents=True, exist_ok=True)
    patch_path = patches / f"{cue_object_id}.png"
    display_path = displays / f"{cue_object_id}.png"
    if not patch_path.exists():
        object_patch(imageset, cue_object_id).save(patch_path)
    if not display_path.exists():
        render_cue_display(imageset, cue_object_id).save(display_path)
    return {"cue_patch": str(patch_path), "cue_display": str(display_path)}

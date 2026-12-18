# Written by Aziz Ktari. Edits are marked `# avbench:`.
"""Clean monkey fixations and map display coordinates to a 10x10 grid."""

from __future__ import annotations

import math

import numpy as np

from .constants import DISPLAY_X_RANGE, DISPLAY_Y_RANGE, FIXATION
from .contracts import Fixation


def _optional_int(value: float) -> int | None:
    return int(value) if math.isfinite(float(value)) else None


def coordinate_to_grid(
    x: float,
    y: float,
    *,
    grid_size: int = 10,
    x_range: tuple[float, float] = DISPLAY_X_RANGE,
    y_range: tuple[float, float] = DISPLAY_Y_RANGE,
) -> tuple[int, int]:
    """Map degrees of visual angle to zero-based image row/column."""
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError(f"Cannot grid-map non-finite coordinate ({x}, {y})")
    col = int(np.floor((x - x_range[0]) / (x_range[1] - x_range[0]) * grid_size))
    # Image rows grow downward while visual-angle y grows upward.
    row = int(np.floor((y_range[1] - y) / (y_range[1] - y_range[0]) * grid_size))
    return min(max(row, 0), grid_size - 1), min(max(col, 0), grid_size - 1)


def clean_fixations(
    raw: np.ndarray,
    *,
    minimum_duration: float = 0.080,
    grid_size: int = 10,
    drop_initial_center: bool = True,
) -> list[Fixation]:
    """Remove invalid/short fixations and pool consecutive visits to one cell."""
    values = np.asarray(raw, dtype=float)
    if values.size == 0:
        return []
    if values.ndim != 2 or values.shape[1] < 8:
        raise ValueError(f"Unexpected SearchEye trial shape {values.shape}")

    start = 1 if drop_initial_center else 0
    cleaned: list[Fixation] = []
    for source_index, row in enumerate(values[start:], start=start):
        onset = float(row[FIXATION["onset"]])
        offset = float(row[FIXATION["offset"]])
        duration = offset - onset
        x = float(row[FIXATION["x"]])
        y = float(row[FIXATION["y"]])
        if not all(math.isfinite(v) for v in (onset, offset, duration, x, y)):
            continue
        if duration < minimum_duration:
            continue
        grid_row, grid_col = coordinate_to_grid(x, y, grid_size=grid_size)
        fixation = Fixation(
            source_indices=(source_index,),
            onset=onset,
            offset=offset,
            duration=duration,
            location_index=_optional_int(row[FIXATION["location_index"]]),
            x_deg=x,
            y_deg=y,
            object_id=_optional_int(row[FIXATION["object_id"]]),
            role=_optional_int(row[FIXATION["role"]]),
            grid_row=grid_row,
            grid_col=grid_col,
        )
        if cleaned and (cleaned[-1].grid_row, cleaned[-1].grid_col) == (
            grid_row,
            grid_col,
        ):
            previous = cleaned[-1]
            cleaned[-1] = Fixation(
                source_indices=previous.source_indices + fixation.source_indices,
                onset=previous.onset,
                offset=fixation.offset,
                duration=fixation.offset - previous.onset,
                location_index=previous.location_index,
                x_deg=previous.x_deg,
                y_deg=previous.y_deg,
                object_id=previous.object_id,
                role=previous.role,
                grid_row=previous.grid_row,
                grid_col=previous.grid_col,
            )
        else:
            cleaned.append(fixation)
    return cleaned

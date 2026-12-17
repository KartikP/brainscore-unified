"""Stimulus frame, degree <-> pixel conversion and the 10x10 grids.

Conventions (all taken from the source projects):

* **Served frame.** Every stimulus is shown as the source code served it: the image aspect-fit
  and zero-padded to the dataset size (COCO-Search18 1680x1050, Natural Design 1280x1024,
  Waldo 1280x1028) or, for VQA, to a per-trial square of side max(w, h). Human fixations are
  mapped into the same frame (``map_xy_aspect_fit_pad``).
* **Degrees.** Pixels per degree use the longer side: ``ppd = max(w, h) / max(W_deg, H_deg)``
  (``_compute_px_per_dva`` / ``_compute_fovea_radius_px`` in the source code).
* **Action frame.** Fixations are exchanged in degrees of visual angle relative to the centre
  of the served frame, x rightward and y downward (screen convention).
* **Image grid** (source): 10x10 cells over the served image, cell index by floor division
  (``snap_to_grid``). Used by HSP maps, Sequence-Score-free analyses and answer-protocol curves.
* **Square grid** (square frame): 10x10 cells over the square of side max(w, h) centred on the image
  (the 640x640 aspect-fit-padded frame, scaled). Used by the fixate protocol and the
  saccade statistics ("common 10 x 10 grid" of both).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Tuple

import numpy as np

from brainscore.benchmarks.active_vision._vendor.vlm.human_scanpath_loaders import map_xy_aspect_fit_pad, snap_to_grid  # noqa: F401
from brainscore.benchmarks.active_vision._vendor.vlm.vs_eval import _compute_fovea_radius_px

GRID_N = 10


@dataclass(frozen=True)
class StimulusFrame:
    """The served stimulus: its size in pixels and the visual angle of the dataset display."""
    width: int
    height: int
    display_deg: Tuple[float, float]  # (W, H) degrees of the dataset display (source img_size_dva)

    @property
    def size(self) -> Tuple[int, int]:
        return (int(self.width), int(self.height))

    @property
    def ppd(self) -> float:
        """Pixels per degree, longer-side convention."""
        return float(max(self.width, self.height)) / float(max(self.display_deg))

    @property
    def size_deg(self) -> Tuple[float, float]:
        return (self.width / self.ppd, self.height / self.ppd)

    @property
    def center_px(self) -> Tuple[float, float]:
        return (self.width / 2.0, self.height / 2.0)

    @property
    def start_px(self) -> Tuple[int, int]:
        """Initial gaze: the image centre as the source code sets it, ``(w // 2, h // 2)``."""
        return (self.width // 2, self.height // 2)

    def px_to_deg(self, xy) -> np.ndarray:
        a = np.asarray(xy, dtype=float)
        c = np.asarray(self.center_px)
        return (a - c) / self.ppd

    def deg_to_px(self, xy) -> np.ndarray:
        a = np.asarray(xy, dtype=float)
        c = np.asarray(self.center_px)
        return a * self.ppd + c

    def fovea_radius_px(self, radius_deg: float) -> float:
        """Identical to the source code's ``_compute_fovea_radius_px`` (longer-side reference)."""
        return float(_compute_fovea_radius_px(float(radius_deg), float(max(self.display_deg)),
                                              int(max(self.width, self.height))))

    def contains_px(self, xy) -> bool:
        x, y = float(xy[0]), float(xy[1])
        return 0 <= x < self.width and 0 <= y < self.height

    def clip_px(self, xy) -> Tuple[int, int]:
        """Clip to the image as the source code does (``_resolve_look_coord``)."""
        x = min(max(int(round(float(xy[0]))), 0), self.width - 1)
        y = min(max(int(round(float(xy[1]))), 0), self.height - 1)
        return (x, y)

    # --- square (square frame) frame ---------------------------------------------------------
    @property
    def square_side(self) -> int:
        return int(max(self.width, self.height))

    @property
    def square_offset(self) -> Tuple[float, float]:
        """Top-left corner of the centred square, in served-frame pixels (<= 0)."""
        s = self.square_side
        return ((self.width - s) / 2.0, (self.height - s) / 2.0)

    def clip_px_square(self, xy) -> Tuple[float, float]:
        ox, oy = self.square_offset
        s = self.square_side
        return (float(min(max(float(xy[0]), ox), ox + s - 1e-6)),
                float(min(max(float(xy[1]), oy), oy + s - 1e-6)))


# --------------------------------------------------------------------------------------
# Grids
# --------------------------------------------------------------------------------------

def image_grid_cell(xy, frame: StimulusFrame, n: int = GRID_N) -> Tuple[int, int]:
    """(col, row) of the image-grid cell, floor division as ``snap_to_grid``."""
    cw, ch = frame.width / n, frame.height / n
    col = int(np.clip(np.floor(float(xy[0]) / cw), 0, n - 1))
    row = int(np.clip(np.floor(float(xy[1]) / ch), 0, n - 1))
    return col, row


def image_grid_center(col: int, row: int, frame: StimulusFrame, n: int = GRID_N) -> Tuple[float, float]:
    return ((col + 0.5) * frame.width / n, (row + 0.5) * frame.height / n)


def square_grid_cell(xy, frame: StimulusFrame, n: int = GRID_N) -> Tuple[int, int]:
    """(col, row) of the square-grid (square frame) cell containing ``xy`` (served-frame pixels)."""
    ox, oy = frame.square_offset
    c = frame.square_side / n
    col = int(np.clip(np.floor((float(xy[0]) - ox) / c), 0, n - 1))
    row = int(np.clip(np.floor((float(xy[1]) - oy) / c), 0, n - 1))
    return col, row


def square_grid_center(col: int, row: int, frame: StimulusFrame, n: int = GRID_N) -> Tuple[float, float]:
    ox, oy = frame.square_offset
    c = frame.square_side / n
    return (ox + (col + 0.5) * c, oy + (row + 0.5) * c)


def square_cell_box(col: int, row: int, frame: StimulusFrame, n: int = GRID_N) -> Tuple[float, float, float, float]:
    ox, oy = frame.square_offset
    c = frame.square_side / n
    return (ox + col * c, oy + row * c, ox + (col + 1) * c, oy + (row + 1) * c)


def pool_consecutive(cells: Sequence[Tuple[int, int]]) -> list:
    """Merge consecutive fixations that fall in the same cell (both projects do this)."""
    out: list = []
    for c in cells:
        c = (int(c[0]), int(c[1]))
        if not out or out[-1] != c:
            out.append(c)
    return out


def lenient_target_cells_square(mask: np.ndarray, frame: StimulusFrame, n: int = GRID_N) -> np.ndarray:
    """(n, n) bool array [row, col]: square-grid cells containing >= 1 target pixel (mask >= 0.5).

    the "lenient" ground truth (``get_lenient_gt_target_locs``): a cell is a target cell if any
    target pixel lies inside it. ``mask`` is in the served frame (H x W).
    """
    out = np.zeros((n, n), dtype=bool)
    ys, xs = np.nonzero(np.asarray(mask) >= 0.5)
    if ys.size == 0:
        return out
    ox, oy = frame.square_offset
    c = frame.square_side / n
    cols = np.clip(np.floor((xs + 0.5 - ox) / c).astype(int), 0, n - 1)
    rows = np.clip(np.floor((ys + 0.5 - oy) / c).astype(int), 0, n - 1)
    out[rows, cols] = True
    return out


def regrid_probabilities(prob: np.ndarray, src: str, dst: str, frame: StimulusFrame,
                         n: int = GRID_N, supersample: int = 8) -> np.ndarray:
    """Move a (n, n) probability map between the 'image' and 'square' grids by area overlap.

    Mass in square cells that lie outside the image is dropped and the result renormalised
    (a fixation map is over the image). Used by model wrappers whose native grid differs.
    """
    p = np.asarray(prob, dtype=float).reshape(n, n)
    if src == dst:
        return p / p.sum() if p.sum() > 0 else p
    # sample points on a fine lattice over the destination cells; look up the source density
    out = np.zeros((n, n))
    for row in range(n):
        for col in range(n):
            if dst == "image":
                x0, y0 = col * frame.width / n, row * frame.height / n
                x1, y1 = (col + 1) * frame.width / n, (row + 1) * frame.height / n
            else:
                x0, y0, x1, y1 = square_cell_box(col, row, frame, n)
                x0, y0 = max(x0, 0.0), max(y0, 0.0)
                x1, y1 = min(x1, float(frame.width)), min(y1, float(frame.height))
                if x1 <= x0 or y1 <= y0:
                    continue
            xs = np.linspace(x0, x1, supersample, endpoint=False) + (x1 - x0) / (2 * supersample)
            ys = np.linspace(y0, y1, supersample, endpoint=False) + (y1 - y0) / (2 * supersample)
            acc = 0.0
            for yy in ys:
                for xx in xs:
                    if src == "image":
                        sc, sr = image_grid_cell((xx, yy), frame, n)
                        cell_area = (frame.width / n) * (frame.height / n)
                    else:
                        sc, sr = square_grid_cell((xx, yy), frame, n)
                        cell_area = (frame.square_side / n) ** 2
                    acc += p[sr, sc] / cell_area
            out[row, col] = acc * (x1 - x0) * (y1 - y0) / (supersample * supersample)
    s = out.sum()
    return out / s if s > 0 else out

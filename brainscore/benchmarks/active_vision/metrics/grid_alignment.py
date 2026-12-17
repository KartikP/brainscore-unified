"""The common 10x10 grid (used by the fixate protocol and the saccade statistics).

Verbatim logic of ``revisions/code/analyses/e1e2_bias_metrics.py`` (``align``, ``_pool``,
``lenient_maps``), itself checked bit-exactly against ``scripts/05_alignment/align_fixations.py``.
Scanpaths live in a 640x640 frame: the stimulus aspect-fit
into the square and centred (for any served frame, the square of side
max(w, h) scaled to 640). Fixations move to the nearest of the 100 cell centres (31, 95, ...,
607), the centre (320, 320) is prepended, consecutive repeats are pooled (the first two entries
always kept), and the sequence is truncated at the first fixation on a lenient target cell.

Difference from the source figures (README.md): the forced initial central fixation of
human recordings is dropped before alignment for humans and models alike (the source loaders'
convention), so fixation 1 is the first saccade target for everyone.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from brainscore.benchmarks.active_vision.geometry import StimulusFrame

IMG = 640
GS = IMG // 10
_C = np.arange(GS // 2 - 1, IMG - GS // 2, GS)                      # 31, 95, ..., 607
GRID_LOCS = np.array([[x, y] for y in _C for x in _C], float)       # index = row * 10 + col
CENTRE = np.array([IMG // 2, IMG // 2], float)


def to_grid_frame(xy_px, frame: StimulusFrame) -> np.ndarray:
    """Served-frame pixels -> 640x640 frame."""
    a = np.asarray(xy_px, dtype=float).reshape(-1, 2)
    ox, oy = frame.square_offset
    s = IMG / frame.square_side
    return np.column_stack([(a[:, 0] - ox) * s, (a[:, 1] - oy) * s])


def from_grid_frame(xy640, frame: StimulusFrame) -> np.ndarray:
    a = np.asarray(xy640, dtype=float).reshape(-1, 2)
    ox, oy = frame.square_offset
    s = frame.square_side / IMG
    return np.column_stack([a[:, 0] * s + ox, a[:, 1] * s + oy])


def nearest_cell(xy640) -> np.ndarray:
    a = np.asarray(xy640, dtype=float).reshape(-1, 2)
    return np.linalg.norm(GRID_LOCS[None] - a[:, None], axis=2).argmin(1)


def _pool(arr):
    """pool_repetetive_truncate_first_see: keep the first two entries, then drop consecutive repeats."""
    out = [arr[0], arr[1]]
    for i in range(2, len(arr)):
        if arr[i] != arr[i - 1]:
            out.append(arr[i])
    return np.array(out)


def align(raw640, lenient: Optional[np.ndarray]) -> np.ndarray:
    """Raw fixations (n, 2) in the 640 frame (no centre) -> aligned [centre, cell centres...].

    ``lenient``: flattened (100,) target-cell map; None = no truncation (VQA, no target).
    """
    seq = np.vstack([CENTRE, np.asarray(raw640, float).reshape(-1, 2)])
    g = np.linalg.norm(GRID_LOCS[None] - seq[:, None], axis=2).argmin(1)
    if len(g) < 2:
        return CENTRE[None].copy()
    g = _pool(_pool(g))
    new = []
    for f in g[1:]:
        new.append(int(f))
        if lenient is not None and lenient[int(f)] == 1:
            break
    return np.vstack([CENTRE, GRID_LOCS[np.array(new, int)]]) if new else CENTRE[None].copy()


def lenient_map(mask_served: np.ndarray, frame: StimulusFrame) -> np.ndarray:
    """(100,) lenient target cells: mask aspect-fit into 640x640, 64x64 block max == 1.

    ``lenient_maps`` resizes the original mask file; here the served-frame mask (already
    aspect-fit) is resized, which is the same image for datasets served at the mask's own size.
    """
    import cv2
    import skimage.measure
    m = np.asarray(mask_served, dtype=float)
    if m.max() > 1:
        m = m / 255.0
    h, w = m.shape
    sc = IMG / h if h > w else IMG / w
    r = cv2.resize(m, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_LINEAR)
    pad = np.zeros([IMG, IMG])
    y0, x0 = int(IMG // 2 - r.shape[0] // 2), int(IMG // 2 - r.shape[1] // 2)
    pad[y0:y0 + r.shape[0], x0:x0 + r.shape[1]] = r
    return skimage.measure.block_reduce(pad, (GS, GS), np.max)[:10, :10].reshape(-1)


def lenient_map_square(mask_path: str) -> np.ndarray:
    """(100,) lenient target cells from a mask file stored in the 640x640 frame, read with
    ``cv2.imread`` as the source reads it (a different JPEG decoder can turn a 255 into a 254)."""
    import cv2
    m = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    if m is None:
        raise FileNotFoundError(mask_path)
    if m.ndim == 3:
        m = m[:, :, 0]
    return lenient_map(m, None)


def cell_hits(cell: int, lenient: np.ndarray) -> bool:
    return bool(lenient[int(cell)] == 1)

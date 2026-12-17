# Written by Aziz Ktari. Edits are marked `# avbench:`.
"""Fixation-aligned neural spike-count extraction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.io import loadmat

from .contracts import Fixation, Unit


def load_spike_times(unit: Unit) -> np.ndarray:
    data = loadmat(Path(unit.mat_path), variable_names=("neuron",))
    if "neuron" not in data:
        raise ValueError(f"{unit.mat_path} does not contain a neuron variable")
    spikes = np.asarray(data["neuron"], dtype=float).ravel()
    spikes = spikes[np.isfinite(spikes)]
    return np.sort(spikes)


def count_pre_fixation_spikes(
    spike_times: np.ndarray,
    fixations: list[Fixation],
    *,
    window_seconds: float = 0.200,
) -> np.ndarray:
    """Count spikes strictly inside (onset-window, onset), matching prototype."""
    onsets = np.asarray([fixation.onset for fixation in fixations], dtype=float)
    lower = np.searchsorted(spike_times, onsets - window_seconds, side="right")
    upper = np.searchsorted(spike_times, onsets, side="left")
    return (upper - lower).astype(np.int32)


def session_activity(
    units: list[Unit],
    fixations: list[Fixation],
    *,
    window_seconds: float = 0.200,
    loaded_spikes: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return fixation x unit counts and ordered unit identifiers."""
    cache = loaded_spikes if loaded_spikes is not None else {}
    columns: list[np.ndarray] = []
    for unit in units:
        spikes = cache.get(unit.unit_id)
        if spikes is None:
            spikes = load_spike_times(unit)
            cache[unit.unit_id] = spikes
        columns.append(
            count_pre_fixation_spikes(
                spikes, fixations, window_seconds=window_seconds
            )
        )
    if columns:
        matrix = np.stack(columns, axis=1)
    else:
        matrix = np.empty((len(fixations), 0), dtype=np.int32)
    identifiers = np.asarray([unit.unit_id for unit in units], dtype=str)
    return matrix, identifiers

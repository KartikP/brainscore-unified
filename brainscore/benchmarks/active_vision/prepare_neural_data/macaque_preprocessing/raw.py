# Written by Aziz Ktari. Edits are marked `# avbench:`.
"""Load and validate raw MATLAB visual-search recordings."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from .constants import CATEGORY_TASK, CORRECT_ERROR_TYPE, TRIAL


@dataclass(frozen=True)
class RawSession:
    trial_info: np.ndarray
    search_stimuli: np.ndarray
    search_eye: np.ndarray


def load_raw_session(path: Path) -> RawSession:
    data = loadmat(path)
    required = ("TrlInfoMatrix", "SearchSti", "SearchEye")
    missing = [name for name in required if name not in data]
    if missing:
        raise ValueError(f"{path} is missing MATLAB variables: {missing}")
    trial_info = np.asarray(data["TrlInfoMatrix"])
    search_stimuli = np.asarray(data["SearchSti"], dtype=object).ravel()
    search_eye = np.asarray(data["SearchEye"], dtype=object).ravel()
    if trial_info.ndim != 2 or trial_info.shape[1] < 30:
        raise ValueError(f"{path}: unexpected TrlInfoMatrix shape {trial_info.shape}")
    if len(search_stimuli) != len(trial_info) or len(search_eye) != len(trial_info):
        raise ValueError(
            f"{path}: inconsistent trial counts: info={len(trial_info)}, "
            f"stimuli={len(search_stimuli)}, eye={len(search_eye)}"
        )
    return RawSession(trial_info, search_stimuli, search_eye)


def selected_trial_indices(
    session: RawSession,
    *,
    task: int = CATEGORY_TASK,
    error_type: int = CORRECT_ERROR_TYPE,
) -> np.ndarray:
    """Indices of correct trials for the requested task."""
    info = session.trial_info
    return np.flatnonzero(
        (info[:, TRIAL["task"]] == task)
        & (info[:, TRIAL["error_type"]] == error_type)
    )


def trial_metadata(session: RawSession, index: int) -> dict[str, int | float]:
    row = session.trial_info[index]
    result: dict[str, int | float] = {}
    integer_fields = {
        "trial_number",
        "task",
        "cue_object_id",
        "chosen_target_id",
        "chosen_target_location",
        "correct",
        "error_type",
    }
    for name, column in TRIAL.items():
        value = float(row[column])
        result[name] = int(value) if name in integer_fields and np.isfinite(value) else value
    return result

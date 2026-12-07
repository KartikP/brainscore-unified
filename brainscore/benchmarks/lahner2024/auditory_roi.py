"""Auditory-ROI mask for Lahner2024 fsaverage5 voxels.

Built from the Destrieux 2009 surface atlas (10242 vertices per hemi,
matching the Lahner assembly). Selects early auditory cortex, lateral STG and the planum:

    33: G_temp_sup-G_T_transv     (Heschl's gyrus — primary auditory)
    34: G_temp_sup-Lateral        (lateral STG — auditory association)
    35: G_temp_sup-Plan_polar     (planum polare)
    36: G_temp_sup-Plan_tempo     (planum temporale — Wernicke)
    75: S_temporal_transverse     (transverse temporal sulcus)

Excludes label 74 (S_temporal_sup, full superior temporal sulcus) —
that's a broader region that includes multimodal social-perception
voxels and would dilute a clean audio-cortex mask.

Total: 715 voxels on fsaverage5 (377 left, 338 right).

The Lahner assembly is concatenated as (left || right) → 20484 voxels.
The mask has that length; a Lahner2024 benchmark takes it as
``voxel_mask_fn=build_auditory_mask``.
"""
import hashlib
from pathlib import Path
from typing import Iterable

import numpy as np


# Destrieux label indices for early auditory + planum cortex
DEFAULT_AUDITORY_LABELS = (33, 34, 35, 36, 75)

# The sha256 of each atlas file that nilearn fetches (NITRC downloads 9343, left, and 9342, right): the files the
# stored scores of the auditory variant read (read on the reference machine on 2026-12-07, 85260 bytes each; equal
# to a copy fetched by nilearn 0.14.0). A changed file is an error, not a new mask.
DESTRIEUX_SHA256 = {
    'left.aparc.a2009s.annot': 'c2401d6137949f33788283a4926cb61cb3b0bfe5bda1b368c22aa921ea06d38d',
    'right.aparc.a2009s.annot': '99c028f9f9d8dce617e9f29a5ebdc2f1b187d83650b68128fae53c3669588da7',
}


def build_auditory_mask(label_indices: Iterable[int] = None) -> np.ndarray:
    """Return a boolean mask over fsaverage5 cortical voxels (20484-length)
    for the given Destrieux label indices. Concatenation order matches
    the Lahner assembly: left hemisphere (0..10241) then right (10242..20483).
    """
    from nilearn.datasets import fetch_atlas_surf_destrieux

    label_indices = tuple(label_indices) if label_indices is not None \
        else DEFAULT_AUDITORY_LABELS

    from brainscore.data.local import data_home
    # One named place in the data home, as every local data set; nilearn fetches it there once.
    folder = data_home() / 'destrieux-atlas'
    dataset = folder / 'destrieux_surface'                  # nilearn's folder of the data set
    if dataset.exists():            # files on disk: checked before nilearn parses them
        _check_atlas_files(dataset)
    atlas = fetch_atlas_surf_destrieux(data_dir=str(folder))
    _check_atlas_files(dataset)     # and the files of a new fetch
    left = atlas['map_left']
    right = atlas['map_right']
    if left.shape[0] != 10242 or right.shape[0] != 10242:
        raise ValueError(
            f"Expected fsaverage5 (10242 vertices per hemi); got "
            f"left={left.shape}, right={right.shape}.")

    mask = np.zeros(20484, dtype=bool)
    label_set = set(label_indices)
    mask[:10242] = np.isin(left, list(label_set))
    mask[10242:] = np.isin(right, list(label_set))
    return mask


def _check_atlas_files(folder: Path) -> None:
    """Refuse an atlas file whose sha256 is not the stated one (``DESTRIEUX_SHA256``). The files are only read."""
    for name, expected in DESTRIEUX_SHA256.items():
        path = folder / name
        found = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else 'no file'
        if found != expected:
            raise ValueError(
                f'The Destrieux atlas file {path} has sha256 {found}, not {expected}: the auditory mask would differ '
                f'from the one the stored scores used. Delete the folder {folder} so that the next run fetches the '
                'atlas again.')

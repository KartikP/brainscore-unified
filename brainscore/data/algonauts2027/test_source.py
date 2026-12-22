"""The made-up source of each game of this plugin: fMRI and event files in the layout of the release (no download)."""
from pathlib import Path

import numpy as np
import pandas as pd

from brainscore.data.algonauts2027.data_packaging.package import N_PARCELS

FMRI = 'sub-{p}_task-{task}_space-MNI152NLin2009cAsym_atlas-cneuromod2026_desc-1134Parcels_timeseries.h5'
EVENTS = 'sub-{p}_{session}_task-{task}_run-{run:02d}_desc-annotated_events.tsv'


def make_source(root: Path, runs: dict, task: str, parcels: int = N_PARCELS) -> Path:
    """``runs``: ``{(participant, session, run): (scans, [event rows])}``. Every value is distinct: the value of
    scan ``i``, column ``j`` of the ``k``-th run written is ``(k * 1000 + i) * parcels + j``, exact in float32."""
    import h5py
    (root / task / 'fmri').mkdir(parents=True, exist_ok=True)
    for k, ((p, session, run), (scans, events)) in enumerate(sorted(runs.items())):
        with h5py.File(root / task / 'fmri' / FMRI.format(p=p, task=task), 'a') as h5:
            h5[f'{session}_run-{run:02d}'] = ((k * 1000 + np.arange(scans)[:, None]) * parcels
                                              + np.arange(parcels)[None, :]).astype(np.float32)
        folder = root / task / 'gamelogs' / f'sub-{p}' / session / 'game_events'
        folder.mkdir(parents=True, exist_ok=True)
        rows = [{'trial_type': 'gym-retro_game', 'onset': '0.0', 'duration': '1.0', 'stim_file': 'n/a'}, *events]
        pd.DataFrame(rows, columns=['trial_type', 'onset', 'duration', 'stim_file']).to_csv(
            folder / EVENTS.format(p=p, session=session, task=task, run=run), sep='\t', index=False)
    return root


def one_video(task: str, level: str, *markers):
    """A source function: one run of 60 scans with one video, and one event row for each of ``markers``."""
    def source(tmp_path, monkeypatch, offline):
        video = f'sub-01_ses-001_task-{task}_run-01_level-{level}_rep-000_recording.mp4'
        events = [{'trial_type': 'Repetition', 'onset': '0.013', 'duration': '80.517', 'stim_file': video}]
        events += [{'trial_type': marker, 'onset': '0.013', 'duration': '0.0', 'stim_file': 'n/a'}
                   for marker in markers]
        return make_source(tmp_path / 'algonauts2027', {('01', 'ses-001', 1): (60, events)}, task)
    return source


SOURCES = {'Algonauts2027-mario': one_video('mario', 'w1l1'),
           'Algonauts2027-mario3': one_video('mario3', 'w1l1', 'LevelStarted'),
           'Algonauts2027-shinobi': one_video('shinobi', '1')}

"""Tiny made-up sources of the three builds, one for each game: synthetic fMRI and event files in the layout of the
challenge data. No real data, video or network."""
from pathlib import Path

import numpy as np
import pandas as pd

from brainscore.data.algonauts2027.data_packaging.package import N_PARCELS

FMRI = 'sub-{p}_task-{task}_space-MNI152NLin2009cAsym_atlas-cneuromod2026_desc-1134Parcels_timeseries.h5'
EVENTS = 'sub-{p}_{session}_task-{task}_run-{run:02d}_desc-annotated_events.tsv'


def video(p, session, run, level=None, rep=0, task='mario'):
    level = level or {'shinobi': '1'}.get(task, 'w1l1')
    return f'sub-{p}_{session}_task-{task}_run-{run:02d}_level-{level}_rep-{rep:03d}_recording.mp4'


def play(onset, duration, stim_file, *events):
    """One ``Repetition`` row and the rows of its game events, in file order."""
    return [{'trial_type': 'Repetition', 'onset': onset, 'duration': duration, 'stim_file': stim_file}] + [
        {'trial_type': kind, 'onset': onset, 'duration': '0.0', 'stim_file': 'n/a'} for kind in events]


def make_source(root: Path, runs: dict, task: str = 'mario', parcels: int = N_PARCELS) -> Path:
    """The files of the game ``task``. ``runs``: ``{(participant, session, run): (scans, [event rows])}``. The value of scan ``i``, column ``j`` of
    the ``k``-th run written is ``(k * 1000 + i) * parcels + j``: every value is distinct and exact in float32."""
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


def _one_play(tmp_path, task, *events):
    return make_source(tmp_path / f'algonauts2027-{task}', {
        ('01', 'ses-001', 1): (60, play('0.013', '80.517', video('01', 'ses-001', 1, task=task), *events))}, task)


SOURCES = {'Algonauts2027-mario': lambda tmp_path, monkeypatch, offline: _one_play(tmp_path, 'mario'),
           'Algonauts2027-mario3': lambda tmp_path, monkeypatch, offline: _one_play(tmp_path, 'mario3', 'LevelStarted'),
           'Algonauts2027-shinobi': lambda tmp_path, monkeypatch, offline: _one_play(tmp_path, 'shinobi')}

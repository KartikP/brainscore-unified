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

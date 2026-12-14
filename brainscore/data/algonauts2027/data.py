"""Read the packaged Algonauts 2027 Mario files of one participant (``'sub-01'``)."""
from pathlib import Path


def _folder(root=None) -> Path:
    from brainscore.data import local
    return Path(root).expanduser() if root is not None else local.path('algonauts2027-mario')


def load_timeseries(participant: str, root=None):
    """Every scan of ``participant``, sessions and runs in order: a ``presentation`` (scan) x ``neuroid``
    (parcel, in source column order) assembly with ``participant``, ``session``, ``run``, ``scan`` (the index in
    the run), ``scan_id`` and ``time`` (the scan start in run seconds)."""
    import xarray as xr
    from brainscore_core.supported_data_standards.brainio.assemblies import NeuroidAssembly
    folder = _folder(root) / participant
    paths = sorted(folder.glob('ses-*.nc'))
    if not paths:
        raise FileNotFoundError(f'no ses-*.nc under {folder}: package the data first '
                                '(`python -m brainscore.data package Algonauts2027-mario`).')
    sessions = []
    for path in paths:
        with xr.open_dataarray(path) as session:
            sessions.append(session.load())
    return NeuroidAssembly(xr.concat(sessions, dim='presentation'))


def load_intervals(participant: str, root=None):
    """The whole scans inside each play video of ``participant``: one row for each (video, scan), with
    ``stimulus_id`` (``<video>_<index>``), ``session``, ``run``, ``scan`` and ``scan_id`` (the row of
    :func:`load_timeseries`), ``trial`` (the row of the event file), ``video`` (the file stem, ``..._recording``),
    ``video_scan`` (the index inside the video, from 0) and ``offset`` (the scan start in video seconds).
    The table names the video files; it holds no media."""
    import pandas as pd
    from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet
    path = _folder(root) / 'intervals.csv'
    if not path.is_file():
        raise FileNotFoundError(f'{path} does not exist: package the data first '
                                '(`python -m brainscore.data package Algonauts2027-mario`).')
    table = pd.read_csv(path, keep_default_na=False, dtype={name: str for name in (
        'stimulus_id', 'participant', 'session', 'scan_id', 'video')})   # a video stem 'NA' is a name
    table = table[table['participant'] == participant].reset_index(drop=True)
    if table.empty:
        raise ValueError(f'{path} has no interval of {participant}')
    stimuli = StimulusSet(table)
    stimuli.identifier = f'Algonauts2027-mario-{participant}'
    return stimuli

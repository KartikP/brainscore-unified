"""Read the packaged Algonauts 2027 files of one game (``name``: ``'Algonauts2027-mario'``,
``'Algonauts2027-mario3'`` or ``'Algonauts2027-shinobi'``) and one participant (``'sub-01'``)."""
from pathlib import Path


def _folder(root=None, name='Algonauts2027-mario') -> Path:
    from brainscore.data import local
    return Path(root).expanduser() if root is not None else local.path(name.lower())


def load_timeseries(participant: str, root=None, name='Algonauts2027-mario'):
    """Every scan of ``participant``, sessions and runs in order: a ``presentation`` (scan) x ``neuroid``
    (parcel, in source column order) assembly with ``participant``, ``session``, ``run``, ``scan`` (the index in
    the run), ``scan_id`` and ``time`` (the scan start in run seconds)."""
    import xarray as xr
    from brainscore_core.supported_data_standards.brainio.assemblies import NeuroidAssembly
    folder = _folder(root, name) / participant
    paths = sorted(folder.glob('ses-*.nc'))
    if not paths:
        from brainscore.data.local import LocalDataMissing
        raise LocalDataMissing(f'no ses-*.nc under {folder}: package the data first '
                               f'(`python -m brainscore.data package {name}`).')
    sessions = []
    for path in paths:
        with xr.open_dataarray(path) as session:
            sessions.append(session.load())
    return NeuroidAssembly(xr.concat(sessions, dim='presentation', coords='different', compat='equals', join='outer'))


def load_intervals(participant: str, root=None, name='Algonauts2027-mario'):
    """The whole scans inside each play video of ``participant``: one row for each (video, scan), with
    ``stimulus_id`` (``<video>_<index>``), ``session``, ``run``, ``scan`` and ``scan_id`` (the row of
    :func:`load_timeseries`), ``trial`` (the row of the event file), ``video`` (the file stem, ``..._recording``),
    ``video_scan`` (the index inside the video, from 0) and ``offset`` (the scan start in video seconds).
    The table names the video files; it holds no media. Mario 3 adds the life of each video: ``level``, ``marker``,
    ``link`` and ``start_video`` (see ``lives.csv``); Shinobi III adds the ``level`` and the source ``stim_file``
    of each play (see ``plays.csv``)."""
    import pandas as pd
    from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet
    path = _folder(root, name) / 'intervals.csv'
    if not path.is_file():
        from brainscore.data.local import LocalDataMissing
        raise LocalDataMissing(f'{path} does not exist: package the data first '
                               f'(`python -m brainscore.data package {name}`).')
    table = pd.read_csv(path, keep_default_na=False, dtype={name: str for name in (
        'stimulus_id', 'participant', 'session', 'scan_id', 'video', 'level', 'marker', 'link', 'start_video',
        'stim_file')})
    # a video stem 'NA' is a name; columns that a game does not write are not read
    table = table[table['participant'] == participant].reset_index(drop=True)
    if table.empty:
        raise ValueError(f'{path} has no interval of {participant}')
    stimuli = StimulusSet(table)
    stimuli.identifier = f'{name}-{participant}'
    return stimuli

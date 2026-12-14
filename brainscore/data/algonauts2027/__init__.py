"""Data plugin for the Algonauts 2027 game fMRI: one data set per game. Only Super Mario Bros. is packaged now.

``data_packaging/package.py`` builds the files from the challenge release; ``data.py`` reads them
(``load_dataset('Algonauts2027-mario', 'sub-01')``: every scan; ``load_stimulus_set('Algonauts2027-mario',
'sub-01')``: the whole scans inside each play video). Brain-Score hosts none of these files. See ``README.md``.
"""
from brainscore import data_builder_registry, data_registry, stimulus_set_registry
from brainscore.data import DataBuilder, local

_PAGE = 'https://algonautsproject.com/2027/data.html'

MARIO = local.register(local.LocalAsset(
    name='algonauts2027-mario',
    kind='neural data',
    why_local='Brain-Score does not host the Algonauts 2027 data; the challenge page states how to get it.',
    source=_PAGE,
    obtain='The Mario folder of the challenge release (`mario/fmri/` and `mario/gamelogs/`), put at '
           '$BRAINSCORE_DATA_HOME/sources/algonauts2027/mario; the command below then writes the files that '
           'the loaders read (see brainscore/data/algonauts2027/README.md).',
    prepare='python -m brainscore.data package Algonauts2027-mario',
))

data_builder_registry['Algonauts2027-mario'] = lambda: DataBuilder(
    folder='algonauts2027',
    source=f'the Algonauts 2027 challenge data (Courtois NeuroMod), {_PAGE}; the page states the terms of use.',
    access=f'as the challenge page states ({_PAGE}); follow its access directions.',
    layout='the release root with `mario/fmri/sub-XX_task-mario_space-MNI152NLin2009cAsym_atlas-cneuromod2026_'
           'desc-1134Parcels_timeseries.h5` (one array of scans x 1134 parcels for each `ses-NNN_run-NN`) and '
           '`mario/gamelogs/sub-XX/ses-NNN/game_events/sub-XX_ses-NNN_task-mario_run-NN_desc-annotated_events.tsv`; '
           'the play videos (`game_replays/`) are not read.',
    needs='h5py, pandas and xarray; one run in memory at a time and one session of output. One full build on a '
          'standard CPU, as an example: 36 s, 399 MiB peak memory, 1.02 GB of output (source size excluded).',
    writes='`sub-XX/ses-NNN.nc` (every scan of each run, the 1134 parcels in source column order, `neuroid_id` the '
           'source column), `intervals.csv` (one row for each whole 1.49 s scan inside a play video: participant, '
           'session, run, scan, trial, video, the scan index inside the video and its start in the video), '
           '`exclusions.csv` (each repetition with no video file or no whole scan, with the reason), '
           '`partial_coverage.csv` (each video past the scanner limit: its measured intervals and the whole scans '
           'after the last scan) and `runs.csv` (the scan count of each run). No scan is dropped, no video is cut, '
           'and no split is made. Participants 01, 02, 03, 05 and 06; the build packages those that the source holds.',
    reads=MARIO.name,
    build='python -m brainscore.data.algonauts2027.data_packaging.package --source {source} --out {output}',
    requires=('mario/fmri/sub-*_task-mario_*_timeseries.h5', 'mario/gamelogs/sub-*'),
)


def _timeseries(participant, root=None):
    from .data import load_timeseries
    return load_timeseries(participant, root)


def _intervals(participant, root=None):
    from .data import load_intervals
    return load_intervals(participant, root)


data_registry['Algonauts2027-mario'] = _timeseries
stimulus_set_registry['Algonauts2027-mario'] = _intervals

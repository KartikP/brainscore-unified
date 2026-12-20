"""The Algonauts 2027 within-game fMRI benchmark of one game (``README.md``): a ``VoxelBenchmark`` with the parts of
this data set.

Each participant of the game is read, recorded, fitted and freed before the next. For one participant and one
evaluation role (``test`` for the registered score, ``validation`` for :meth:`Algonauts2027Game.validate`):

1. The packaged intervals (``load_stimulus_set``) and only the scans of the ``fit`` visits and of the evaluation
   visits (``<package>/<participant>/<session>.nc``) are read. The other role is never read.
2. The media of each role come from ``media.audit``: the prepared files of exactly the intervals of the role, in
   role order; the participant's stimuli are the fit intervals and then the evaluation intervals, one table for
   each session (row index from 0, the paths of its own rows only). The
   subject gets one row for each interval with only the inputs it takes natively: the clip (``vision:video``), else
   the frame nearest the middle of the interval (``vision:image``; the score records the adaptation), and the sound
   (``audio``) when it takes sound. No label, role, scan or event goes to the subject.
3. One passive session (no task, trial memory ``none``) for each batch of at most ``rows_per_session`` rows of one
   table asks ``neural:cortex`` in one time bin of one scan (0 to 1490 ms); a response with several bins inside that
   scan is averaged over them and the count is stated. Rows are matched by ``stimulus_id``; the units must have the
   same identity and order in each session. All units are kept: no projection, no reduction.
4. ``scoring.assemble`` and ``scoring.score_participant`` give the score of a participant, the mean Pearson r over
   the 1134 parcels; the benchmark value is the mean over the participants, each with equal weight. No ceiling.
   The r of each parcel of each participant is in ``unit_scores``; ``region_score(score)`` gives the value from it.
"""
import hashlib
from pathlib import Path

import numpy as np

from brainscore_core.metrics import Score
from brainscore.benchmarks import VoxelBenchmark, not_estimated
from . import media, scoring, splits

DATASETS = {'mario': 'Algonauts2027-mario', 'mario3': 'Algonauts2027-mario3', 'shinobi': 'Algonauts2027-shinobi'}
CHANNEL = 'neural:cortex'
TR_MS = 1490
ROWS_PER_SESSION = 2000
VISITS_VERSION = 'v1'
METRIC = 'mean_per_parcel_pearson_r'
REFERENCE = ('The fMRI of each participant on the test visits of the game. Measure: the mean over the participants, '
             'each with equal weight, of the mean Pearson r over the 1134 parcels. No ceiling: none is measured.')
PROTOCOL = {
    'window': f'response t of a video from the feature rows t - {scoring.FIRST_RESPONSE} to t - {scoring.HRF_DELAY} '
              f'of the same video, oldest first; the first response of each video is video_scan '
              f'{scoring.FIRST_RESPONSE}; no padding and no row across a video boundary',
    'fit': 'scikit-learn RidgeCV, float64, intercept, one penalty for all 1134 parcels, refitted on all fit rows',
    'alpha_grid': list(scoring.ALPHAS),
    'alpha_selection': f'mean R2 over {scoring.CV_FOLDS} consecutive unshuffled row folds of the fit rows',
    'score': 'Pearson r per parcel (NaN where undefined, counted); mean per participant; equal participant weight',
    'ceiling': 'none'}
INPUTS = {'video_path': 'vision:video', 'image_path': 'vision:image', 'audio_path': 'audio'}
BIBTEX = """@article{algonauts2027,
  title={The Algonauts Project 2027 Challenge},
  journal={arXiv preprint arXiv:2612.12155},
  year={2026},
}"""


class Algonauts2027Game(VoxelBenchmark):
    """Predict the 1134 parcels of each participant of ``game`` from the subject's ``neural:cortex`` response to
    the participant's own play (module docstring). ``root``: the packaged folder of the game, for a test."""

    trial_memory = 'none'

    def __init__(self, game: str, *, identifier: str, root=None, rows_per_session: int = ROWS_PER_SESSION):
        if game not in DATASETS or identifier != f'Algonauts2027-fMRI-{game}-cortex':
            raise ValueError(f'game {game!r} with identifier {identifier!r}: give one of {list(DATASETS)} and '
                             f'Algonauts2027-fMRI-<game>-cortex')
        self._game, self._dataset, self._root, self._role = game, DATASETS[game], root, 'test'
        participants = splits.participants(game)

        def counts():
            return [self._counts(participant) for participant in participants]
        super().__init__(
            identifier, region='cortex', participants=participants, bibtex=BIBTEX, metric=METRIC, raw_name='mean_r',
            inputs=tuple(INPUTS.values()), form=self._form, time_bins=[(0, TR_MS)],
            rows_per_session=int(rows_per_session), participant_stimuli=self._stimuli, data=self._data,
            consume=_features, fit=self._fit, value=lambda benchmark, r, part: (None, part['mean_r'], None, {}),
            stated=self._stated, units=_units, unit_rule=UNIT_RULE,
            # The largest single participant of the registered score (fit and test intervals held, their responses
            # fitted), the 1134 parcels and a RidgeCV on four times the raw width; no ceiling run. Reads the
            # interval tables only.
            execution_plan={'n_extraction_presentations': lambda: max(count[0] for count in counts()),
                            'metric_observations': lambda: max(count[1] for count in counts()),
                            'metric_category': 'ridgecv', 'n_targets': scoring.N_PARCELS,
                            'metric_width_factor': scoring.WINDOW})
        self._ceiling = not_estimated(      # the same text as REFERENCE (the plugin test compares them)
            'The fMRI of each participant on the test visits of the game. Measure: the mean over the participants, '
            'each with equal weight, of the mean Pearson r over the 1134 parcels. No ceiling: none is measured.')

    def __call__(self, subject) -> Score:
        """The registered score: fit on the fit visits, score the test visits."""
        return self._run(subject, 'test')

    def validate(self, subject) -> Score:
        """The same steps on the validation visits: no test file is read, and the result is not the registered
        score (``evaluation``, ``leaderboard_eligible`` False)."""
        return self._run(subject, 'validation')

    def _run(self, subject, role: str) -> Score:
        self._role = role
        if role != 'test':
            self.leaderboard_eligible = False       # what benchmark_score reads: never a leaderboard score
        try:
            return super().__call__(subject)
        finally:
            self._role = 'test'
            self.__dict__.pop('leaderboard_eligible', None)

    def _folder(self) -> Path:
        if self._root is not None:
            return Path(self._root).expanduser()
        from brainscore.data import local
        return local.path(self._dataset.lower())

    def _intervals(self, participant: str):
        from brainscore import load_stimulus_set
        return load_stimulus_set(self._dataset, participant, root=self._folder())

    def _form(self, subject) -> tuple:
        """``(show, scored inputs, adaptation)``: the table of the native input columns of ``subject``, the inputs
        and the record of the adaptation."""
        from brainscore.presentation import frames_from_clip, takes_images, takes_video
        from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet
        visual = 'video_path' if takes_video(subject) else 'image_path' if takes_images(subject) else None
        columns = [column for column in (visual, 'audio_path' if 'audio' in subject.in_channels else None) if column]
        if not columns:
            raise ValueError(f'{self.identifier} shows vision:video, vision:image or audio; the subject takes none')

        def show(table):
            shown = StimulusSet(table[['stimulus_id', *columns]])
            shown.identifier = f'{table.identifier}-{"-".join(columns)}'
            shown.stimulus_paths = dict(zip(shown['stimulus_id'], shown[columns[0]]))
            return shown
        return show, [INPUTS[column] for column in columns], (
            frames_from_clip([TR_MS / 2], aggregate='frame nearest the middle') if visual == 'image_path' else None)

    def _stimuli(self, participant: str) -> list:
        """The audited media of the fit intervals, then of the evaluation intervals, of ``participant``, in tables
        of at most ``rows_per_session`` rows: one for each session, with its own row index from 0. Each table is
        named by the data set, participant, role, a hash of its media manifest, the rows of a session and its
        batch."""
        from brainscore.data.local import LocalDataMissing
        from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet
        intervals, tables = self._intervals(participant), []
        for role in ('fit', self._role):
            table = scoring.role_intervals(intervals, self._game, participant, role)
            try:
                paths = media.audit(self._folder(), self._game, participant, role)
            except FileNotFoundError as missing:    # the audit raises it only for an absent prepared file
                raise LocalDataMissing(
                    f'{missing}. Prepare the media of {participant} {role} from the play videos of the release: '
                    f'`python -m brainscore.benchmarks.algonauts2027.media prepare --source <folder with '
                    f'{self._game}/gamelogs> --package {self._folder()} --game {self._game} --participant '
                    f'{participant} --role {role}` (README.md).') from missing
            if list(paths['stimulus_id']) != list(table['stimulus_id']):
                raise ValueError(f'{self._dataset} {participant} {role}: the media do not cover the intervals in order')
            manifest = self._folder() / 'media' / participant / role / 'manifest.csv'
            digest, rows = hashlib.sha1(manifest.read_bytes()).hexdigest()[:12], self._rows_per_session
            count = -(-len(paths) // rows)
            for batch, start in enumerate(range(0, len(paths), rows)):
                tables.append(StimulusSet(paths.iloc[start:start + rows].reset_index(drop=True)))
                tables[-1].identifier = (f'{self._dataset}-{participant}-{role}-{digest}-{rows}-'
                                         f'batch{batch + 1:04d}of{count:04d}')
        return tables

    def _scans(self, participant: str, roles: tuple):
        """The packaged scans of the visits of ``roles`` only, in session order."""
        import xarray as xr
        parts = []
        for session in sorted(session for role in roles for session in splits.visits(self._game, participant, role)):
            path = self._folder() / participant / f'{session}.nc'
            if not path.is_file():
                from brainscore.data.local import LocalDataMissing
                raise LocalDataMissing(f'{path} does not exist: the visit is not packaged '
                                       f'(`python -m brainscore.data package {self._dataset}`).')
            with xr.open_dataarray(path) as scans:
                parts.append(scans.load())
        return xr.concat(parts, dim='presentation', coords='different', compat='equals', join='outer')

    def _data(self, participant: str, tables: list) -> dict:
        """The packaged intervals and the scans of the fit and evaluation visits of ``participant``; ``ids``: the
        fit and the evaluation intervals, the rows of ``tables`` in order."""
        intervals = self._intervals(participant)
        ids = [list(scoring.role_intervals(intervals, self._game, participant, role)['stimulus_id'])
               for role in ('fit', self._role)]
        if [i for table in tables for i in table['stimulus_id']] != ids[0] + ids[1]:
            raise ValueError(f'{self._dataset} {participant}: the sessions do not hold the intervals in role order')
        return {'participant': participant, 'role': self._role, 'intervals': intervals,
                'scans': self._scans(participant, ('fit', self._role)), 'ids': ids,
                'facts': {'fit_sessions': list(splits.visits(self._game, participant, 'fit')),
                          'evaluation_sessions': list(splits.visits(self._game, participant, self._role)),
                          'n_fit_intervals': len(ids[0]), 'n_evaluation_intervals': len(ids[1]),
                          'coverage': 'every packaged interval of each visit of both roles'}}

    def _fit(self, features, layers, part) -> tuple:
        """The r of each parcel of one participant, and its facts (``scoring.score_participant``)."""
        fit, evaluation = (scoring.assemble(part['intervals'], part['scans'], block, ids, self._game,
                                            part['participant'], role)
                           for block, ids, role in zip(np.split(features, [len(part['ids'][0])]), part['ids'],
                                                       ('fit', part['role'])))
        result = scoring.score_participant(fit, evaluation)
        part['mean_r'] = result.mean_r
        return result.r, {'alpha': result.alpha, 'undefined': result.undefined,
                          'n_fit_responses': len(fit.y), 'n_evaluation_responses': len(evaluation.y)}

    def _stated(self, layers, fitted) -> dict:
        import scipy
        import sklearn
        width, names = next(iter(self._units.values()))     # the same in each session (VoxelBenchmark)
        return {'game': self._game, 'dataset': self._dataset, 'role': self._role,
                'evaluation': 'registered test' if self._role == 'test' else 'validation: not the registered score',
                'n_undefined_parcels': sum(int(np.isnan(r).sum()) for _, r in fitted.values()),
                'feature_width': width, 'units_named': names is not None, 'rows_per_session': self._rows_per_session,
                'protocol': PROTOCOL, 'versions': {'benchmark': self.version, 'visits': VISITS_VERSION,
                                                   'numpy': np.__version__, 'scipy': scipy.__version__,
                                                   'scikit-learn': sklearn.__version__}}

    def _counts(self, participant: str) -> tuple:
        """``(intervals, responses)`` of the fit and test visits of ``participant``, from the interval table."""
        intervals, counts = self._intervals(participant), np.zeros(2, int)
        for role in ('fit', 'test'):
            table = scoring.role_intervals(intervals, self._game, participant, role)
            counts += (len(table), int((table['video_scan'] >= scoring.FIRST_RESPONSE).sum()))
        return tuple(int(count) for count in counts)

    @property
    def _similarity_metric(self):
        """A new, unfitted ridge of the fit (``scoring._ridge``): the memory plan reads its penalty grid."""
        return scoring._ridge()


# unit_scores: the mean r over every parcel (a parcel with an undefined r counts, so the mean is NaN), then the mean
# over the participants.
UNIT_RULE = {'unit_value': 'mean'}


def _units(r, part) -> dict:
    """The rows of a participant in ``unit_scores``: the r of each of the 1134 parcels of the cneuromod2026 atlas, in
    the column order of the data (``neuroid_id`` 0 to 1133); every parcel counts."""
    return dict(r=r, counted=np.ones(len(r), dtype=bool), space='cneuromod2026', index=np.arange(len(r)))


def _features(part):
    """``(add, finish)`` of one participant: the float32 features of each row of its fit and evaluation tables, in
    table order."""
    held = {}

    def add(values, layers, positions):
        if 'values' not in held:
            held['values'] = np.empty((sum(len(ids) for ids in part['ids']), values.shape[1]), np.float32)
        held['values'][positions] = values
        held['layers'] = layers
    return add, lambda: (held['values'], held['layers'])

"""The Algonauts 2027 within-game fMRI benchmark of one game (``README.md``).

Each participant of the game is read, recorded, fitted and freed before the next. For one participant and one
evaluation role (``test`` for the registered score, ``validation`` for :meth:`Algonauts2027Game.validate`):

1. The packaged intervals (``load_stimulus_set``) and only the scans of the ``fit`` visits and of the evaluation
   visits (``<package>/<participant>/<session>.nc``) are read. The other role is never read.
2. The media of each role come from ``media.audit``: the prepared files of exactly the intervals of the role, in
   role order. The subject gets one row for each interval with only the inputs it takes natively: the clip
   (``vision:video``), else the frame nearest the middle of the interval (``vision:image``; the score records the
   adaptation), and the sound (``audio``) when it takes sound. No label, role, scan or event goes to the subject.
3. One passive session (``stimulus_session``, no task, trial memory ``none``) for each batch of at most
   ``rows_per_session`` rows asks ``neural:cortex`` in one time bin of one scan (0 to 1490 ms); a response with
   several bins inside that scan is averaged over them without skipping a value and the count is stated. Rows are
   matched by ``stimulus_id``; the units must have the same identity and order in each batch and role. All units are
   kept: no projection, no reduction.
4. ``scoring.assemble``, ``scoring.score_participant`` and ``scoring.aggregate`` give the score: the mean over the
   participants, each with equal weight, of the mean Pearson r over the 1134 parcels. No ceiling.
"""
import hashlib
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional

import numpy as np

from brainscore_core.benchmarks import BenchmarkBase
from brainscore_core.execution_plan import ExecutionPlan
from brainscore_core.metrics import Score
from brainscore.benchmarks import benchmark_score, not_estimated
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
BIBTEX = """@article{algonauts2027,
  title={The Algonauts Project 2027 Challenge},
  journal={arXiv preprint arXiv:2612.12155},
  year={2026},
}"""


@dataclass(frozen=True)
class WindowPlan(ExecutionPlan):
    """The plan of a fit on ``scoring.WINDOW`` feature rows side by side: the metric sees that many times the raw
    width."""

    def resolved_metric_feature_width(self, raw_feature_width: int) -> int:
        return scoring.WINDOW * super().resolved_metric_feature_width(raw_feature_width)


class _Validation:
    """What ``benchmark_score`` reads of the benchmark, for a validation result: never a leaderboard score."""
    leaderboard_eligible = False

    def __init__(self, benchmark):
        self.ceiling, self.version = benchmark.ceiling, benchmark.version


class Algonauts2027Game(BenchmarkBase):
    """Predict the 1134 parcels of each participant of ``game`` from the subject's ``neural:cortex`` response to
    the participant's own play (module docstring). ``root``: the packaged folder of the game, for a test."""

    required_input_channels = frozenset({'vision:video', 'vision:image', 'audio'})
    requested_output_channels = frozenset({CHANNEL})
    trial_memory = 'none'
    timebins = [(0, TR_MS)]

    def __init__(self, game: str, *, identifier: str, root=None, rows_per_session: int = ROWS_PER_SESSION):
        if game not in DATASETS or identifier != f'Algonauts2027-fMRI-{game}-cortex':
            raise ValueError(f'game {game!r} with identifier {identifier!r}: give one of {list(DATASETS)} and '
                             f'Algonauts2027-fMRI-<game>-cortex')
        self._game, self._dataset, self._root, self._rows = game, DATASETS[game], root, int(rows_per_session)
        super().__init__(identifier=identifier, version=1, parent='neural', ceiling=not_estimated(
            'The fMRI of each participant on the test visits of the game. Measure: the mean over the participants, '
            'each with equal weight, of the mean Pearson r over the 1134 parcels. No ceiling: none is measured.'),
            bibtex=BIBTEX)

    def __call__(self, subject) -> Score:
        """The registered score: fit on the fit visits, score the test visits."""
        return self._score(subject, 'test')

    def validate(self, subject) -> Score:
        """The same steps on the validation visits: no test file is read, and the result is not the registered
        score (``evaluation``, ``leaderboard_eligible`` False)."""
        return self._score(subject, 'validation')

    def _folder(self) -> Path:
        if self._root is not None:
            return Path(self._root).expanduser()
        from brainscore.data import local
        return local.path(self._dataset.lower())

    def _intervals(self, participant: str):
        from brainscore import load_stimulus_set
        return load_stimulus_set(self._dataset, participant, root=self._folder())

    def _form(self, subject) -> tuple:
        """``(columns, adaptation)``: the native input columns of ``subject``, and the record of the adaptation."""
        from brainscore.presentation import frames_from_clip, takes_images, takes_video
        visual = 'video_path' if takes_video(subject) else 'image_path' if takes_images(subject) else None
        columns = tuple(column for column in (visual, 'audio_path' if 'audio' in subject.in_channels else None)
                        if column)
        if not columns:
            raise ValueError(f'{self.identifier} shows vision:video, vision:image or audio; the subject takes none')
        return columns, (frames_from_clip([TR_MS / 2], aggregate='frame nearest the middle')
                         if visual == 'image_path' else None)

    def _shown(self, participant: str, role: str, columns: tuple, table):
        """The audited media of ``role`` with only ``columns``, after a check that they cover ``table`` in order."""
        from brainscore.data.local import LocalDataMissing
        try:
            paths = media.audit(self._folder(), self._game, participant, role)
        except FileNotFoundError as missing:    # the audit raises it only for an absent prepared file
            raise LocalDataMissing(
                f'{missing}. Prepare the media of {participant} {role} from the play videos of the release: '
                f'`python -m brainscore.benchmarks.algonauts2027.media prepare --source <folder with {self._game}/'
                f'gamelogs> --package {self._folder()} --game {self._game} --participant {participant} '
                f'--role {role}` (README.md).') from missing
        if list(paths['stimulus_id']) != list(table['stimulus_id']):
            raise ValueError(f'{self._dataset} {participant} {role}: the media do not cover the intervals in order')
        manifest = self._folder() / 'media' / participant / role / 'manifest.csv'
        digest = hashlib.sha1(manifest.read_bytes() + '|'.join(columns).encode()).hexdigest()[:12]
        return paths[['stimulus_id', *columns]], digest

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
        return xr.concat(parts, dim='presentation')

    def _record(self, subject, participant: str, role: str, columns: tuple, table, units: dict) -> np.ndarray:
        """The float32 features of each row of ``table``, in its order, in sessions of ``rows_per_session``."""
        from brainscore_core.streaming_helpers import stimulus_session
        from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet
        shown, digest = self._shown(participant, role, columns, table)
        count, blocks = -(-len(shown) // self._rows), []
        for batch, start in enumerate(range(0, len(shown), self._rows)):
            chunk = StimulusSet(shown.iloc[start:start + self._rows].reset_index(drop=True))
            chunk.identifier = (f'{self._dataset}-{participant}-{role}-{"-".join(columns)}-{digest}-'
                                f'{self._rows}-batch{batch + 1:04d}of{count:04d}')
            chunk.stimulus_paths = dict(zip(chunk['stimulus_id'], chunk[columns[0]]))
            session = stimulus_session(chunk, [CHANNEL], time_bins=self.timebins)
            subject.participate(session)
            values, names, bins = _in_order(session.collect(CHANNEL), list(chunk['stimulus_id']))
            units.setdefault('names', names)
            units.setdefault('width', values.shape[1])
            if units['width'] != values.shape[1] or units['names'] != names:
                raise ValueError(f'{CHANNEL}: the units of {participant} {role} batch {batch + 1} differ in identity, '
                                 'order or count from the first batch')
            units.setdefault('bins', set()).add(bins)
            blocks.append(values)
        return np.concatenate(blocks)

    def _participant(self, subject, participant: str, role: str, columns: tuple, units: dict) -> tuple:
        """``(ParticipantScore without predictions or targets, facts)`` of one participant."""
        intervals = self._intervals(participant)
        scans, rows = self._scans(participant, ('fit', role)), {}
        for name in ('fit', role):
            table = scoring.role_intervals(intervals, self._game, participant, name)
            features = self._record(subject, participant, name, columns, table, units)
            rows[name] = scoring.assemble(intervals, scans, features, list(table['stimulus_id']), self._game,
                                          participant, name)
            rows[name + '_intervals'] = len(table)
            del features
        result = scoring.score_participant(rows['fit'], rows[role])
        facts = {'alpha': result.alpha, 'r': result.r, 'mean_r': result.mean_r, 'undefined': result.undefined,
                 'fit_sessions': list(splits.visits(self._game, participant, 'fit')),
                 'evaluation_sessions': list(splits.visits(self._game, participant, role)),
                 'n_fit_intervals': rows['fit_intervals'], 'n_fit_responses': len(rows['fit'].y),
                 'n_evaluation_intervals': rows[role + '_intervals'], 'n_evaluation_responses': len(rows[role].y),
                 'coverage': 'every packaged interval of each visit of both roles'}
        del rows, scans
        return replace(result, prediction=None, targets=None), facts

    def _score(self, subject, role: str) -> Score:
        import scipy
        import sklearn
        columns, adaptation = self._form(subject)
        units, scores, facts = {}, [], {}
        for participant in splits.participants(self._game):
            score, facts[participant] = self._participant(subject, participant, role, columns, units)
            scores.append(score)
        averaged = sorted(units['bins'] - {None})
        return benchmark_score(
            self if role == 'test' else _Validation(self), raw=scoring.aggregate(scores), metric=METRIC,
            game=self._game, dataset=self._dataset, role=role,
            evaluation='registered test' if role == 'test' else 'validation: not the registered score',
            participants=list(facts), per_participant=facts, n_undefined_parcels=sum(s.undefined for s in scores),
            scored_inputs=[{'video_path': 'vision:video', 'image_path': 'vision:image', 'audio_path': 'audio'}[c]
                           for c in columns], input_adaptation=adaptation,
            **({'time_bins_averaged': max(averaged)} if averaged else {}),
            feature_width=units['width'], units_named=units['names'] is not None, rows_per_session=self._rows,
            protocol=PROTOCOL, versions={'benchmark': self.version, 'visits': VISITS_VERSION, 'numpy': np.__version__,
                                         'scipy': scipy.__version__, 'scikit-learn': sklearn.__version__})

    def _counts(self, participant: str) -> tuple:
        """``(intervals, responses)`` of the fit and test visits of ``participant``, from the interval table."""
        intervals, counts = self._intervals(participant), np.zeros(2, int)
        for role in ('fit', 'test'):
            table = scoring.role_intervals(intervals, self._game, participant, role)
            counts += (len(table), int((table['video_scan'] >= scoring.FIRST_RESPONSE).sum()))
        return tuple(int(count) for count in counts)

    def _probe(self, subject):
        """The first fit interval of the first participant, in the subject's own form."""
        from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet
        participant, (columns, _) = splits.participants(self._game)[0], self._form(subject)
        table = scoring.role_intervals(self._intervals(participant), self._game, participant, 'fit')
        shown, digest = self._shown(participant, 'fit', columns, table)
        probe = StimulusSet(shown.iloc[:1].reset_index(drop=True))
        probe.identifier = f'{self._dataset}-{participant}-fit-{"-".join(columns)}-{digest}-probe'
        return probe

    @property
    def _similarity_metric(self):
        """A new, unfitted ridge of the fit (``scoring._ridge``): the memory plan reads its penalty grid."""
        return scoring._ridge()

    @property
    def execution_plan(self) -> WindowPlan:
        """The largest single participant of the registered score (fit and test intervals held, their responses
        fitted), the 1134 parcels and a ``RidgeCV`` on four times the raw width; no ceiling run. Reads the interval
        tables only."""
        counts = [self._counts(participant) for participant in splits.participants(self._game)]
        return WindowPlan(n_extraction_presentations=max(c[0] for c in counts),
                          metric_observations=max(c[1] for c in counts), metric_category='ridgecv',
                          runs_ceiling_metric=False, n_targets=scoring.N_PARCELS, probe_stimuli=self._probe)


def _in_order(response, wanted: list) -> tuple:
    """``(float32 rows in the order of wanted, unit names or None, time bins or None)``, every value finite."""
    import pandas as pd
    from brainscore.presentation import response_stimulus_ids
    ids = [str(i) for i in response_stimulus_ids(response, wanted)]
    bins: Optional[int] = None
    if 'time_bin' in response.dims:
        bins = int(response.sizes['time_bin'])
        for edge in ('time_bin_start', 'time_bin_end'):     # a coordinate or a level of the time_bin index
            try:
                times = np.asarray(response[edge].values, dtype=float)
            except KeyError:
                continue
            if not ((times >= 0) & (times <= TR_MS)).all():
                raise ValueError(f'{CHANNEL}: a time bin lies outside the scan of 0 to {TR_MS} ms')
        response = response.mean('time_bin', skipna=False)
    response = response.transpose('presentation', 'neuroid')
    values = np.asarray(response.values, dtype=np.float32)[pd.Index(ids).get_indexer(wanted)]
    if not np.isfinite(values).all():
        raise ValueError(f'{CHANNEL}: the response has values that are not finite')
    try:            # a coordinate, a level of the neuroid index, or the plain index when it is the only coordinate
        names = response['neuroid_id'].values
    except KeyError:
        index = response.indexes.get('neuroid')
        names = None if index is None or isinstance(index, pd.MultiIndex) else index.values
    return values, None if names is None else tuple(str(name) for name in names), bins

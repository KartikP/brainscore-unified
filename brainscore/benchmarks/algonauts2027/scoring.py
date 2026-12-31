"""The score of the three Algonauts 2027 within-game benchmarks, for one game and one participant at a time.

This module needs only numpy, pandas, scipy and scikit-learn, and no model and no files: the benchmark gives it the
packaged intervals, the packaged scans and the feature rows of a subject. To build the rows outside Brain-Score, put
this file and ``splits.py`` in one folder ``algonauts2027/`` and import ``algonauts2027.scoring``. The fit takes its
ridge from ``brainscore.metrics.encoding``, the one encoding fit of the library, so ``fit_ridge`` and
``score_participant`` need Brain-Score.

1. ``assemble`` builds the rows of one role (``fit``, ``validation`` or ``test``, see ``splits.py``): the
   packaged intervals of that role's visits, in the order session, run, trial and ``video_scan``. Response ``t`` of
   a video (``video_scan`` from 0) is predicted from the feature rows ``t - 6`` to ``t - 3`` of the same video,
   oldest first, so each video starts again at ``t = 6`` and a video with 6 or fewer intervals gives no response.
   Only measured intervals exist: the package leaves out the scans after the end of a run, and no scan is padded.
   Each row is matched by ``stimulus_id`` (features) and ``scan_id`` (scans), never by position.
2. ``score_participant`` fits a ridge on the ``fit`` rows and predicts the rows of one evaluation role:
   scikit-learn ``RidgeCV`` in float64 with an intercept and one penalty for all 1134 parcels, chosen from
   ``ALPHAS`` by the mean R2 over five consecutive, unshuffled row folds of the fit rows, then refitted on all
   fit rows. It keeps the Pearson r of each parcel; an undefined r (a constant parcel) stays NaN and is counted.
3. ``aggregate`` weights each participant of the game equally. There is no ceiling.
"""
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from .splits import EVALUATION_ROLES, ROLES, participants, visits

HRF_DELAY, WINDOW = 3, 4                    # response t uses the feature rows t - 6 .. t - 3
FIRST_RESPONSE = HRF_DELAY + WINDOW - 1     # 6: the first video_scan with a whole window
ALPHAS = [0.1, 1, 10, 100, 1000, 10000]
CV_FOLDS = 5
N_PARCELS = 1134
INTERVAL_COLUMNS = ('stimulus_id', 'participant', 'session', 'run', 'scan', 'scan_id', 'trial', 'video',
                    'video_scan')
_ORDER = ['session', 'run', 'trial', 'video_scan']


@dataclass(frozen=True)
class RoleData:
    """The rows of one role of one participant: ``x`` (float32, responses x ``WINDOW`` * features, the four
    feature rows of each response side by side, oldest first), ``y`` (float32, responses x 1134 parcels in
    ``neuroid_id`` order) and ``targets`` (the interval of each response, in row order, for audit)."""
    game: str
    participant: str
    role: str
    x: np.ndarray
    y: np.ndarray
    targets: pd.DataFrame


@dataclass(frozen=True)
class ParticipantScore:
    """The score of one participant on one evaluation role: the chosen ``alpha``, the ``prediction`` of each
    evaluation row, the Pearson ``r`` of each parcel (float32, NaN where undefined), their mean ``mean_r`` (NaN when
    any r is undefined) and the number of ``undefined`` parcels."""
    game: str
    participant: str
    role: str
    alpha: float
    prediction: np.ndarray
    r: np.ndarray
    mean_r: float
    undefined: int
    targets: pd.DataFrame


def scan_id(participant: str, session: str, run: int, scan: int) -> str:
    """The packaged identifier of one scan."""
    return f'{participant}_{session}_run-{run:02d}_scan-{scan:04d}'


def role_intervals(intervals: pd.DataFrame, game: str, participant: str, role: str) -> pd.DataFrame:
    """The packaged intervals (``load_stimulus_set``) of the visits of ``role``, in the order session, run, trial
    and ``video_scan``, after checks of their identity, order and completeness."""
    roles = {session: name for name in ROLES for session in visits(game, participant, name)}
    absent = [column for column in INTERVAL_COLUMNS if column not in intervals.columns]
    if absent:
        raise ValueError(f'the intervals have no column {", ".join(absent)}')
    table = pd.DataFrame({column: intervals[column].to_numpy() for column in INTERVAL_COLUMNS})
    for column in ('run', 'scan', 'trial', 'video_scan'):
        table[column] = table[column].astype('int64')
    others = sorted(set(table['participant']) - {participant})
    if others:
        raise ValueError(f'the intervals of {participant} also hold {others}: give one participant at a time')
    unknown = sorted(set(table['session']) - set(roles))
    if unknown:
        raise ValueError(f'{game} {participant}: the sessions {unknown} have no role; the data differ from the '
                         f'fixed visits of splits.py')
    for column in ('stimulus_id', 'scan_id'):
        if table[column].duplicated().any():
            raise ValueError(f'{game} {participant}: duplicate {column} '
                             f'{table.loc[table[column].duplicated(), column].iloc[0]}')
    table = table[table['session'].map(roles) == role].sort_values(_ORDER, kind='stable').reset_index(drop=True)
    missing = sorted(set(visits(game, participant, role)) - set(table['session']))
    if missing:
        raise ValueError(f'{game} {participant} {role}: no interval of the visits {missing}')
    for row in table.itertuples(index=False):
        if (row.scan_id != scan_id(participant, row.session, row.run, row.scan)
                or row.stimulus_id != f'{row.video}_{row.video_scan:04d}'
                or not row.video.startswith(f'{participant}_{row.session}_task-{game}_run-{row.run:02d}_')):
            raise ValueError(f'{row.stimulus_id}: its scan_id, video or identifiers do not name {participant} '
                             f'{row.session} run {row.run} scan {row.scan} of {game}')
    video = table.groupby('video', sort=False)
    if (video[['session', 'run', 'trial']].nunique() > 1).to_numpy().any():
        raise ValueError(f'{game} {participant}: a video is in two runs or trials')
    position = video.cumcount()
    if not ((table['video_scan'] == position).all()
            and (table['scan'] - table['video_scan'] == video['scan'].transform('first')).all()):
        raise ValueError(f'{game} {participant} {role}: the intervals of a video have a gap or a repeat; '
                         f'video_scan must count 0, 1, 2, ... on consecutive scans')
    later = table.groupby(['session', 'run'], sort=False)['scan'].diff().dropna()
    if (later <= 0).any():
        raise ValueError(f'{game} {participant} {role}: the scans of a run are not in time order of the trials')
    return table


def _scan_rows(scans, table: pd.DataFrame) -> np.ndarray:
    """The float32 responses of the scans of ``table`` from ``scans`` (``load_dataset``: presentation x neuroid),
    matched by ``scan_id``, after checks of the coordinates."""
    if set(scans.dims) != {'presentation', 'neuroid'}:
        raise ValueError(f'the scans have the dimensions {scans.dims}, not presentation and neuroid')
    if not np.array_equal(np.asarray(scans['neuroid_id'].values), np.arange(N_PARCELS)):
        raise ValueError(f'the scans must have the {N_PARCELS} parcels with neuroid_id 0 to {N_PARCELS - 1} in order')
    ids = pd.Index(np.asarray(scans['scan_id'].values))
    if ids.has_duplicates:
        raise ValueError(f'the scans have duplicate scan_id {ids[ids.duplicated()][0]}')
    rows = ids.get_indexer(table['scan_id'])
    if (rows < 0).any():
        raise ValueError(f'the scans have no scan {table["scan_id"][rows < 0].iloc[0]}')
    for column in ('participant', 'session', 'run', 'scan'):
        found, expected = np.asarray(scans[column].values)[rows], table[column].to_numpy()
        if not np.array_equal(found.astype(expected.dtype), expected):      # a pandas dtype is no numpy dtype
            raise ValueError(f'the scans differ from the intervals in {column}')
    values = np.asarray(scans.values)
    values = values[rows] if scans.dims[0] == 'presentation' else values[:, rows].T
    values = values.astype(np.float32)
    if not np.isfinite(values).all():
        raise ValueError('the scans of the intervals have values that are not finite')
    return values


def assemble(intervals: pd.DataFrame, scans, features: np.ndarray, feature_ids: Sequence[str], game: str,
             participant: str, role: str) -> RoleData:
    """The rows of one role: ``intervals`` from ``load_stimulus_set`` and ``scans`` from ``load_dataset`` of the
    game and participant, ``features`` (one row for each interval of the role, any order) and ``feature_ids`` (the
    ``stimulus_id`` of each feature row). Feature preparation happens before this call."""
    table = role_intervals(intervals, game, participant, role)
    features = np.asarray(features)
    ids = pd.Index(list(feature_ids))
    if features.ndim != 2 or len(ids) != len(features) or not len(features) or not features.shape[1]:
        raise ValueError(f'features of shape {features.shape} with {len(ids)} identifiers: give one row for each '
                         f'identifier')
    if ids.has_duplicates:
        raise ValueError(f'duplicate feature identifier {ids[ids.duplicated()][0]}')
    if set(ids) != set(table['stimulus_id']):
        raise ValueError(f'{game} {participant} {role}: the feature rows must be those of the role, by stimulus_id: '
                         f'{len(set(table["stimulus_id"]) - set(ids))} absent, {len(set(ids) - set(table["stimulus_id"]))}'
                         ' of other intervals')
    ordered = features[ids.get_indexer(table['stimulus_id'])].astype(np.float32)
    if not np.isfinite(ordered).all():
        raise ValueError(f'{game} {participant} {role}: feature values that are not finite')
    responses = np.flatnonzero(table['video_scan'].to_numpy() >= FIRST_RESPONSE)
    if not len(responses):
        raise ValueError(f'{game} {participant} {role}: no video has more than {FIRST_RESPONSE} intervals')
    window = responses[:, None] + np.arange(-FIRST_RESPONSE, -HRF_DELAY + 1)    # t-6 .. t-3, same video
    x = ordered[window].reshape(len(responses), WINDOW * ordered.shape[1])
    targets = table.iloc[responses].reset_index(drop=True)
    y = _scan_rows(scans, targets)
    return RoleData(game, participant, role, x, y, targets)


def _ridge():
    """A new, unfitted ridge of the authors' kit: one penalty for all parcels from ``ALPHAS`` by mean R2 over
    ``CV_FOLDS`` consecutive unshuffled row folds, with an intercept. The fit and the memory plan use it."""
    from brainscore.metrics.encoding import consecutive_fold_ridgecv
    return consecutive_fold_ridgecv(ALPHAS, CV_FOLDS)


def fit_ridge(x: np.ndarray, y: np.ndarray):
    """The ridge of the authors' kit (``_ridge``) fitted in float64 on all rows, refitted with ``alpha_``."""
    return _ridge().fit(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))


def pearson_per_parcel(y: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    """The Pearson r of each parcel (float32), NaN where it is undefined."""
    r = np.zeros(y.shape[1], dtype=np.float32)
    for parcel in range(y.shape[1]):
        r[parcel] = pearsonr(y[:, parcel], prediction[:, parcel])[0]
    return r


def score_participant(fit: RoleData, evaluation: RoleData) -> ParticipantScore:
    """Fit on the ``fit`` rows and score one evaluation role of the same game and participant."""
    if fit.role != 'fit' or evaluation.role not in EVALUATION_ROLES:
        raise ValueError(f'fit on the fit role and evaluate validation or test, not {fit.role} and {evaluation.role}')
    if (fit.game, fit.participant) != (evaluation.game, evaluation.participant):
        raise ValueError(f'{fit.game} {fit.participant} cannot score {evaluation.game} {evaluation.participant}')
    for data in (fit, evaluation):
        sessions = set(data.targets['session'])
        if not sessions <= set(visits(data.game, data.participant, data.role)) or set(
                data.targets['participant']) != {data.participant}:
            raise ValueError(f'the {data.role} rows hold visits of another role or participant')
        if data.x.ndim != 2 or data.y.shape != (len(data.targets), N_PARCELS) or len(data.x) != len(data.y):
            raise ValueError(f'the {data.role} rows have the shapes {data.x.shape} and {data.y.shape}')
    if fit.x.shape[1] != evaluation.x.shape[1]:
        raise ValueError(f'{fit.x.shape[1]} fit features and {evaluation.x.shape[1]} evaluation features')
    if set(fit.targets['scan_id']) & set(evaluation.targets['scan_id']):
        raise ValueError('a scan is in the fit rows and in the evaluation rows')
    model = fit_ridge(fit.x, fit.y)
    prediction = model.predict(evaluation.x)
    r = pearson_per_parcel(evaluation.y, prediction)
    return ParticipantScore(fit.game, fit.participant, evaluation.role, float(model.alpha_), prediction, r,
                            float(np.mean(r)), int(np.isnan(r).sum()), evaluation.targets)


def aggregate(scores: Sequence[ParticipantScore]) -> float:
    """The mean of the participant means, each participant of the game once with equal weight; NaN when a
    participant mean is NaN."""
    games, roles = {score.game for score in scores}, {score.role for score in scores}
    if len(games) != 1 or len(roles) != 1:
        raise ValueError(f'aggregate one game and one role, not {sorted(games)} and {sorted(roles)}')
    names = [score.participant for score in scores]
    if sorted(names) != list(participants(games.pop())):
        raise ValueError(f'the participants {sorted(names)} are not each participant of the game once')
    return float(np.mean([score.mean_r for score in scores]))

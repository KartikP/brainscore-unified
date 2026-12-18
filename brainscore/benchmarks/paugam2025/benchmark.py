"""CNeuroMod mario fMRI benchmark (data: Paugam et al. 2025, bioRxiv 10.1101/2025.11.28.691119).

Five participants played Super Mario Bros. (NES; 22 levels) in the scanner and heard its sound, about
15 hours each (TR 1.49 s). The data are the ``cneuromod2026`` time series (1134 parcels of the
participant's own atlas, MNI space), made locally from the public fMRIPrep outputs
(``package_data('cneuromod-mario')``), and the media of each TR, made locally from the
participant's own play videos (``python -m brainscore.data.cneuromod.data_packaging.mario``).

``Paugam2025-fMRI-mario-cortex`` asks ``neural:cortex``. Passive form: the subject sees the
participant's own play, it does not play. For each participant:

1. Input: one row per TR that shows a repetition (a play of a level): the clip of the TR's frames on
   ``vision:video`` (60 frames per second, up to 1.49 s), its middle frame on ``vision:image`` and its
   sound on ``audio`` (16 kHz, mono). A subject gets the channels it declares (``audio`` is optional). A
   TR without a repetition (between plays, the questionnaire) gets no row; its features are 0.
2. Features: the response to ``neural:cortex``, one band per layer the model names; each layer is first
   reduced to at most 1000 units by one fixed Gaussian projection (seed 0, no fit, no data), then to at
   most 100 components on the training TRs (``prepare_bands``); each band is convolved per run with the
   canonical SPM double-gamma HRF (``brainscore.temporal.hrf_convolve``, at the TR rate). The response is
   asked in parts of layers (``layers_per_pass='memory'``: as many layers per pass as the host memory holds);
   each layer is projected as it comes, so a session holds one part of the response, with the same values.
3. Split by run, one fixed list (``test_runs.txt``: 88 of 483 runs, about 20 percent of each
   participant's runs, drawn once with seed 2026 within groups of the run's main level). The paper
   used an 80/10/10 split of the plays, balanced by level.
4. Target: each parcel z-scored within each run.
5. Fit: the banded ridge of the whole-brain benchmarks (``brainscore.metrics.encoding.banded_ridge``, the himalaya
   package, random search, its feature form: the TRs are too many for a kernel of them; owner, 2026-12-08) on the
   training runs: each band scaled to the same total variance on the training TRs, the band weights and the penalty
   chosen per parcel on 5 inner folds of training runs (100 draws of band weights, the first one equal weights;
   seed 0); no scale is applied to the units. Pearson r per parcel on the TRs of the test runs.
6. Score: the median r over parcels, raw (no ceiling: no play is repeated frame for frame); the
   benchmark value is the mean over the participants. Each participant's median r is on the score
   (``per_participant``); the r and the name of each parcel are in ``unit_scores``.
7. References on the score of the full participant set (``REFERENCES``; a run on fewer participants has none), each
   with the fit of this score: the task alone (seconds of play and presses per button, one band; no model), mean
   0.137, and the floors random-vit-b-32, 0.175 (pictures), and random-wav2vec2-base, 0.179 (sound). Much of a
   model's score here can come from the timing of play and presses; a model must be above this reference to show
   more than that.

``Paugam2025-behavior-mario-buttons`` asks ``behavior:choice``: which buttons the participant held in
each TR, on the same input rows. The answer is one label per TR: the buttons held for at least half
of the TR, joined by ``+`` in the order A, B, LEFT, RIGHT, UP, DOWN (``none``: no button); a label
seen in fewer than 1 percent of the training TRs of all participants is ``other``. The choices are in the
order of their training frequency, the most frequent first. Per participant,
one session over the TRs of the test runs (the same ``test_runs.txt``), with every 8th training TR as
the fitting stimuli. Score: the accuracy on the test TRs, raw, mean over the participants; chance is
stated (the rate on the test TRs of the most frequent training label, which chance-baseline gets; the rate of
the most frequent label of the test TRs; the expected accuracy of a guess drawn from the training label rates;
and of a uniform guess).
"""
from functools import lru_cache, partial
from pathlib import Path

import numpy as np

from brainscore_core.benchmarks import BenchmarkBase
from brainscore_core.contract import TaskContext
from brainscore_core.responses import Choice
from brainscore_core.execution_plan import ExecutionPlan
from brainscore_core.metrics import Score
from brainscore import load_dataset, load_stimulus_set
from brainscore.benchmarks import VoxelBenchmark, benchmark_score, chosen_labels, not_estimated
from brainscore.benchmarks._score import unit_rule
from brainscore.metrics.encoding import (
    banded_ridge, banded_ridge_bytes, banded_ridge_stated, held_out_r, prepare_bands, summarize)
from brainscore.temporal import hrf_convolve

BIBTEX = """@article{paugam2025brittle,
  title={Training neural networks from scratch in a videogame leads to brittle brain encoding},
  author={Paugam, Fran{\\c{c}}ois and Pinsard, Basile and St-Laurent, Marie and Lajoie, Guillaume and Bellec, Lune},
  journal={bioRxiv},
  doi={10.1101/2025.11.28.691119},
  year={2025},
}"""

DATA = 'cneuromod-mario'
PARTICIPANTS = ('sub-01', 'sub-02', 'sub-03', 'sub-05', 'sub-06')
TEST_RUNS = frozenset((Path(__file__).parent / 'test_runs.txt').read_text().split())
TR_SECONDS = 1.49
# The penalties of the fit, for bands of total variance 1 and z-scored targets: the grid of the release (10^-2 to
# 10^8 on bands of 100 components of variance 1 each, summed over the layers) is 10^-5 to 10^5 on this scale;
# 10^-4 to 10^6 in half decades covers it and the larger penalties of many TRs.
ALPHA_GRID = tuple(float(10.0 ** (e / 2)) for e in range(-8, 13))
LAYER_UNITS = 1000          # the fixed projection of each layer before the fit
BAND_COMPONENTS = 100
CHUNK_ROWS = 2000           # TRs per session: a layer of a chunk is reduced before the next chunk runs
STATED = {
    'responses': 'cneuromod2026 time series (1134 parcels, own atlas, MNI space), made from the public '
                 'fMRIPrep outputs with cneuromod_extract_tseries',
    'input': 'per TR with a play: its clip (vision:video, 60 fps), its middle frame (vision:image), its sound '
             '(audio, 16 kHz mono); the participant\'s own play; a TR without a play has features 0',
    'features': f'one band per layer; each layer projected to at most {LAYER_UNITS} units by '
                f'a fixed Gaussian matrix (seed 0), then at most {BAND_COMPONENTS} components on the training '
                'TRs; SPM double-gamma HRF per run',
    'target': 'each parcel z-scored within each run',
    'split': f'by run: {len(TEST_RUNS)} test runs (test_runs.txt, about 20 percent, by main level, seed 2026); '
             'band weights and penalties on 5 inner folds of training runs. The paper used 80/10/10 of the plays by '
             'level',
    'fit': 'a banded ridge (himalaya, random search, feature form): one band per layer, each band scaled to the same '
           'total variance on the training TRs; the band weights and the penalty chosen per parcel on 5 inner folds '
           'of the training runs',
    'ceiling_method': 'none: the score is the raw median per-parcel Pearson r',
}
# Stated references of the cortex form, measured on the packaged data with this split and the fit of this score
# (2026-12-10, unified 17b18fa5). The task regressors: the seconds of play and the presses of each button per TR as one
# band of _fit, so they get what a layer gets (centred on the training TRs with play, 0 at a TR without play, the SPM
# HRF per run, banded_ridge); no model. Much of a model's score here can come from the timing of play and presses; a
# model must be above this reference to show more than that.
REFERENCES = {
    'task_regressors': {'mean': 0.1370, 'per_participant': {'sub-01': 0.1816, 'sub-02': 0.1221, 'sub-03': 0.1229,
                                                            'sub-05': 0.1342, 'sub-06': 0.1244},
                        'what': 'play seconds and presses per button per TR as one band of this fit; no model'},
    'random-vit-b-32': {'mean': 0.1754, 'per_participant': {'sub-01': 0.2147, 'sub-02': 0.1602, 'sub-03': 0.1962,
                                                            'sub-05': 0.1374, 'sub-06': 0.1688},
                        'what': 'CLIP ViT-B/32 architecture with random weights'},
    'random-wav2vec2-base': {'mean': 0.1788, 'per_participant': {'sub-01': 0.2379, 'sub-02': 0.1585,
                                                                 'sub-03': 0.1888, 'sub-05': 0.1634, 'sub-06': 0.1456},
                             'what': 'wav2vec2-base architecture with random weights, sound only'},
}
REFERENCES_FIT = ('each reference was measured with the himalaya fit of this score (2026-12-10); the task regressors are '
                  'one band of it')


BUTTONS = ('A', 'B', 'LEFT', 'RIGHT', 'UP', 'DOWN')
HELD_SECONDS = TR_SECONDS / 2
RARE_LABEL = 0.01
FIT_EVERY = 8
ANSWER_POLICY = 'invalid: wrong, counted; missing: wrong, counted'
INSTRUCTION = ('This is one moment (1.49 s) of a person playing Super Mario Bros. Which buttons does the player '
               'hold for most of this moment?')


def run_label(participant: str, session: int, run: int) -> str:
    return f'{participant}_ses-{int(session):03d}_run-{int(run)}'


def project(values: np.ndarray) -> np.ndarray:
    """``values`` (rows x units of one layer) times a fixed Gaussian matrix to ``LAYER_UNITS`` columns; a layer
    with ``LAYER_UNITS`` units or fewer is kept. The matrix depends only on the width and the seed."""
    if values.shape[1] <= LAYER_UNITS:
        return values.astype(np.float32)
    return values.astype(np.float32) @ _matrix(values.shape[1])


@lru_cache(maxsize=12)      # the matrices of 12 widths; a matrix of another width is drawn again, the same
def _matrix(width: int) -> np.ndarray:
    matrix = np.random.default_rng(0).standard_normal((width, LAYER_UNITS), dtype=np.float32)
    return matrix / np.float32(np.sqrt(LAYER_UNITS))


def Paugam2025Mario(participants=PARTICIPANTS, *, identifier: str, root=None) -> VoxelBenchmark:
    """Predict the parcel time series from the subject's response to the participant's play (module docstring):
    the general voxel class with the parts of this data set. One participant at a time is read, recorded in
    sessions of ``CHUNK_ROWS`` TRs (each layer projected into one buffer of its TRs) and fitted."""
    participants = tuple(participants)
    banded_ridge_stated(ALPHA_GRID)  # the fit needs himalaya: refused before any model pass
    shape = lru_cache(maxsize=1)(partial(_series_shape, participants, root))     # read once
    return VoxelBenchmark(
        identifier, region='cortex', participants=participants, bibtex=BIBTEX,
        inputs=('vision:video', 'vision:image', 'audio'), metric='median_per_parcel_pearson_r',
        participant_stimuli=lambda participant: load_stimulus_set(DATA, participant, root=root),
        data=partial(_participant, root=root), rows_per_session=CHUNK_ROWS, consume=_bands, fit=_fit,
        layers_per_pass='memory',
        # Per value of one layer of a session: its columns and their float32 copy, and the matrix drawn for its
        # width (twice width x 1000 float32, 4 bytes per value of a session of 2000 TRs): 12 bytes (measured on a
        # test). The kept matrices of other widths are not counted. The fit sees 100 columns per layer, counted for
        # 40 layers (the most of a reference plugin).
        # Limit: the memory plan counts the fit for 40 layers (4000 columns); the fit of a model with more layers is
        # larger than the plan counts.
        # Limit: the memory plan does not count the projected bands of every layer (TRs x 1000 float32 each, held
        # until the fit) and the projection matrices kept for up to 12 layer widths (width x 1000 float32 each).
        # The fit sees every TR of a participant and every parcel (_series_shape).
        # Limit: the memory check judges host memory; the GPU memory of the fit (float32, with a CUDA device) is not
        # checked.
        # The arrays himalaya allocates itself on the host (feature form, 40 layers of 100 columns; about a fifth of
        # the TRs are in the test runs).
        execution_plan={'metric_feature_width': 40 * BAND_COMPONENTS, 'part_copy_bytes': 12,
                        'metric_observations': lambda: shape()[0], 'n_targets': lambda: shape()[1],
                        'data_bytes': lambda: banded_ridge_bytes(
                            shape()[0] - shape()[0] // 5, shape()[0] // 5 + 1, 40, len(ALPHA_GRID), shape()[1],
                            columns=40 * BAND_COMPONENTS)},
        value=lambda benchmark, r, part: (None, summarize(r)[1], None, {}),
        # unit_scores: each parcel of the participant's own cneuromod2026 atlas, in the column order of the data, with
        # its name as its region; the median r over the parcels with a finite r, then the mean over the participants.
        units=lambda r, part: dict(r=r, counted=np.isfinite(r), space='cneuromod2026', index=np.arange(len(r)),
                                   region=part['parcel_names']),
        unit_rule=unit_rule('median'),
        stated=lambda layers, fitted: {
            'bands': layers, **STATED, **banded_ridge_stated(ALPHA_GRID),
            **({'references': REFERENCES, 'references_fit': REFERENCES_FIT}
               if set(participants) == set(PARTICIPANTS) else {})})


def _series_shape(participants, root) -> tuple:
    """``(TRs, parcels)``: the most of one participant, for the memory plan (each time series is read once and only
    its size is kept; the run reads it again)."""
    shapes = [load_dataset(DATA, participant, root=root).shape for participant in participants]
    return max(trs for trs, _ in shapes), max(parcels for _, parcels in shapes)


def _participant(participant, media, root=None) -> dict:
    """The target of one participant (each parcel z-scored within each run), its runs, its split by run and the
    target row (TR) of each media row."""
    series = load_dataset(DATA, participant, root=root)
    session, run = series['session'].values.astype(int), series['run'].values.astype(int)
    labels = np.array([run_label(participant, s, r) for s, r in zip(session, run)])
    tr_row = {(s, r, t): i for i, (s, r, t) in enumerate(zip(session, run, series['tr'].values.astype(int)))}
    rows = np.array([tr_row[(s, r, t)] for s, r, t in zip(media['session'], media['run'], media['tr'])])
    test = np.isin(labels, list(TEST_RUNS))
    train = ~test
    if not test.any() or not train.any():
        raise ValueError(f'{participant}: {int(test.sum())} test TRs and {int(train.sum())} training TRs; '
                         'the packaged runs do not match test_runs.txt.')
    Y = np.asarray(series.values, dtype=np.float64)
    for label in np.unique(labels):                       # z-score each parcel within each run
        inside = labels == label
        Y[inside] = (Y[inside] - Y[inside].mean(0)) / (Y[inside].std(0) + 1e-8)
    return {'facts': {}, 'rows': rows, 'n_rows': len(labels), 'labels': labels, 'test': test, 'train': train,
            'target': Y, 'parcel_names': series['parcel_name'].values.astype(str).tolist()}


def _bands(part):
    """``(add, finish)``: each session's response, each layer projected (``project``), written at its TRs into
    one ``{layer: (TRs x units)}`` buffer (0 at a TR without a row). A layer must come once for each session: a
    layer given twice for a session, or not for every session, is an error."""
    bands, rows, given = {}, part['rows'], {}      # given: the media rows written, per layer

    def add(values, layers, positions):
        for layer in dict.fromkeys(layers):
            written = given.setdefault(layer, np.zeros(len(rows), bool))
            if written[positions].any():    # two parts with one layer name, or two parts without a layer coordinate
                raise ValueError(f'the response gave layer {layer!r} twice for one session (a response without a '
                                 'layer coordinate is one layer, named response).')
            written[positions] = True
            reduced = project(values[:, layers == layer])
            band = bands.setdefault(layer, np.zeros((part['n_rows'], reduced.shape[1]), np.float32))
            band[rows[positions]] = reduced

    def finish():
        missing = [layer for layer, written in given.items() if not written.all()]
        if missing:
            raise ValueError(f'the response gave layer {missing[0]!r} for some sessions only: each session must '
                             'give every layer.')
        return bands, np.array(sorted(bands))
    return add, finish


def _fit(bands, layers, part) -> tuple:
    """Bands of at most ``BAND_COMPONENTS`` components on the training TRs with play, 0 at a TR without play,
    the SPM HRF per run (``brainscore.temporal.hrf_convolve``), ``banded_ridge`` (feature form, inner folds by run);
    the held-out r per parcel."""
    labels, train, test = part['labels'], part['train'], part['test']
    shown = np.zeros(part['n_rows'], bool)
    shown[part['rows']] = True
    # The bands in the order of the layer names: the random search draws the band weights by the place of a band, so
    # the order in which the parts of a response come does not change the value.
    prepared, _ = prepare_bands({layer: (bands[layer], None) for layer in sorted(bands)}, train & shown,
                                BAND_COMPONENTS)
    fitted = []
    # Limit: a TR without play gets the training mean of a band over the TRs with play, not a level of its own; the
    # step between play and no play is not in a band.
    for band in prepared.values():
        band = np.where(shown[:, None], band, 0.0)            # no play, no input
        for label in np.unique(labels):
            inside = labels == label
            band[inside] = hrf_convolve(band[inside], 1 / TR_SECONDS)
        fitted.append(band)
    held, chosen = banded_ridge(fitted, part['target'][train], train, test, alphas=ALPHA_GRID, groups=labels[train])
    weights = dict(zip(prepared, chosen['band_weights']))
    r = held_out_r(part['target'][test], held)
    finite, median_r, mean_r = summarize(r)
    return r, {'median_r': median_r, 'mean_r': mean_r, 'n_trs_fitted': int(train.sum()),
               'n_trs_scored': int(test.sum()), 'n_trs_with_play': int(shown.sum()),
               'n_test_runs': int(len(np.unique(labels[test]))), 'n_runs': int(len(np.unique(labels))),
               # the facts per layer in the order of the model's layers (the fit has them in the order of their names)
               'components_per_band': {layer: int(prepared[layer].shape[1]) for layer in part['response_layers']},
               **chosen, 'band_weights': {layer: weights[layer] for layer in part['response_layers']}}


def button_labels(series) -> np.ndarray:
    """Per TR: the buttons held for at least half of the TR, joined by ``+`` (``none``: no button)."""
    held = np.stack([series[f'button_{button}'].values >= HELD_SECONDS for button in BUTTONS], axis=1)
    return np.array(['+'.join(b for b, on in zip(BUTTONS, row) if on) or 'none' for row in held])


class Paugam2025MarioButtons(BenchmarkBase):
    """Name the buttons the participant held in each TR of the play (module docstring)."""

    required_input_channels = frozenset({'vision:video', 'vision:image', 'audio'})
    requested_output_channels = frozenset({'behavior:choice'})

    def __init__(self, participants=PARTICIPANTS, *, identifier: str, root=None):
        self._participants = tuple(participants)
        self._root = root
        super().__init__(identifier=identifier, version=1, parent='behavior', ceiling=not_estimated(
            'The buttons that each participant held in each TR. Measure: the raw accuracy on the test TRs. '
            'No ceiling: no play is repeated; the chance rates are stated on the score.'), bibtex=BIBTEX)

    @property
    def execution_plan(self) -> ExecutionPlan:
        media = load_stimulus_set(DATA, self._participants[0], root=self._root)
        return ExecutionPlan(n_extraction_presentations=len(media), metric_category='behavioral',
                             runs_ceiling_metric=False, probe_stimuli=media.iloc[:1])

    def _rows(self, participant):
        """``(media rows with label and test columns)``: the label of each media row's TR."""
        series = load_dataset(DATA, participant, root=self._root)
        media = load_stimulus_set(DATA, participant, root=self._root)
        tr_row = {(s, r, t): i for i, (s, r, t) in enumerate(zip(
            series['session'].values.astype(int), series['run'].values.astype(int), series['tr'].values.astype(int)))}
        rows = [tr_row[(s, r, t)] for s, r, t in zip(media['session'], media['run'], media['tr'])]
        media['label'] = button_labels(series)[rows]
        media['test'] = [run_label(participant, s, r) in TEST_RUNS for s, r in zip(media['session'], media['run'])]
        return media

    def __call__(self, subject) -> Score:
        tables = {participant: self._rows(participant) for participant in self._participants}
        training = np.concatenate([table.loc[~table['test'], 'label'].values for table in tables.values()])
        labels, counts = np.unique(training, return_counts=True)
        # most frequent first: an answer that ties every label (chance-baseline, core's argmax) is the most
        # frequent label, the stated floor chance_most_frequent; chance_uniform is a uniform guess
        order = np.argsort(-counts, kind='stable')
        kept = [str(label) for label, count in zip(labels[order], counts[order]) if count >= RARE_LABEL * len(training)]
        choices = kept + ['other']
        rates = {label: float(np.mean(training == label)) for label in kept}
        rates['other'] = 1.0 - sum(rates.values())
        by_participant, accuracies, answers = {}, [], {}
        for participant, table in tables.items():
            table['label'] = np.where(np.isin(table['label'], kept), table['label'], 'other')
            fitting = table[~table['test']].iloc[::FIT_EVERY].reset_index(drop=True)
            test = table[table['test']].reset_index(drop=True)
            fitting = type(table)(fitting)
            fitting.identifier = f'{table.identifier}-fit{FIT_EVERY}'
            fitting.stimulus_paths = dict(zip(fitting['stimulus_id'], fitting['image_path']))
            stimuli = type(table)(test.drop(columns=['label']))
            stimuli.identifier = f'{table.identifier}-test'
            stimuli.stimulus_paths = dict(zip(stimuli['stimulus_id'], stimuli['image_path']))
            from brainscore_core.streaming_helpers import stimulus_session
            session = stimulus_session(stimuli, sorted(self.requested_output_channels), TaskContext(
                fitting_stimuli=fitting, instruction=INSTRUCTION, response=Choice(choices)))
            subject.participate(session)
            predictions = answers[participant] = session.collect()
            valid = predictions['response_state'].values == 'valid'
            truth = dict(zip(test['stimulus_id'], test['label']))
            answered = chosen_labels(predictions)
            correct = np.array([a == truth[s] for a, s in zip(answered, predictions['stimulus_id'].values)])
            test_labels = test['label'].values
            accuracies.append(float(correct.mean()))
            by_participant[participant] = {
                'accuracy': accuracies[-1], 'n_test_trs': int(len(test)), 'n_fitting_trs': int(len(fitting)),
                'chance_most_frequent': float(max(np.mean(test_labels == label) for label in choices)),
                'chance_training_majority': float(np.mean(test_labels == choices[0])),
                'chance_by_rates': float(sum(rates[label] * np.mean(test_labels == label) for label in choices)),
                'n_invalid': int((~valid).sum())}
        return benchmark_score(
            self, raw=float(np.mean(accuracies)), metric='accuracy', answers=answers, answer_policy=ANSWER_POLICY,
            invalid_limit=0.1,
            participants=list(by_participant),
            per_participant=by_participant, choices=choices, label_rates_training=rates,
            chance_most_frequent=float(np.mean([p['chance_most_frequent'] for p in by_participant.values()])),
            chance_training_majority=float(np.mean([p['chance_training_majority'] for p in by_participant.values()])),
            chance_by_rates=float(np.mean([p['chance_by_rates'] for p in by_participant.values()])),
            chance_uniform=1 / len(choices),
            label=f'buttons held for at least {HELD_SECONDS:g} s of the TR, in the order {"+".join(BUTTONS)}; '
                  f'a label under {RARE_LABEL:.0%} of the training TRs is other',
            fitting=f'every {FIT_EVERY}th TR of the training runs', split=STATED['split'])

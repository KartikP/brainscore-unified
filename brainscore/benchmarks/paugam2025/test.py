"""The mario benchmark on a small made-up packaged folder (no download, no real model)."""
import zlib

import numpy as np
import pandas as pd
import pytest

import brainscore
from brainscore import BrainScoreModel
from brainscore.benchmarks import region_score
from brainscore.benchmarks.paugam2025 import benchmark as mario_benchmark
from brainscore.benchmarks.paugam2025.benchmark import TEST_RUNS, Paugam2025Mario, Paugam2025MarioButtons
from brainscore.data.cneuromod.data_packaging import mario, shared
from brainscore.temporal import hrf_convolve
from brainscore_core.supported_data_standards.brainio.assemblies import NeuroidAssembly

pytestmark = pytest.mark.unit

N_LATENT, N_TRS, N_PARCELS = 6, 60, 30
RUNS = [(1, run) for run in range(1, 9)]                      # session 1, runs 1-8
MADE_UP_TEST = frozenset({'sub-01_ses-001_run-7', 'sub-01_ses-001_run-8',
                          'sub-02_ses-001_run-7', 'sub-02_ses-001_run-8'})
LATENT = {}


class _Extractor:
    """The made-up model: each layer answers a fixed linear map of the TR's latent features."""

    identifier = 'made-up-mario-extractor'
    independent_layers = True       # a layer's values do not depend on the other layers asked (the parts tests)

    def __call__(self, stimuli, layers):
        latent = np.array([LATENT[i] for i in stimuli['stimulus_id']])
        blocks = [latent @ np.random.default_rng(zlib.crc32(layer.encode())).standard_normal((N_LATENT, 12))
                  for layer in layers]
        return NeuroidAssembly(np.concatenate(blocks, axis=1), dims=['presentation', 'neuroid'], coords={
            **{column: ('presentation', list(stimuli[column])) for column in stimuli.columns},
            'layer': ('neuroid', [layer for layer in layers for _ in range(12)]),
            'neuroid_id': ('neuroid', [f'{layer}.{unit}' for layer in layers for unit in range(12)])})


def _package(root, participant, seed):
    """One session of 8 runs, 60 TRs each; TRs 5-54 show a play (media rows), the others none."""
    rng = np.random.default_rng(seed)
    weights = rng.standard_normal((N_LATENT, N_PARCELS))
    presentations, values, media = [], [], []
    for session, run in RUNS:
        latent = np.zeros((N_TRS, N_LATENT))
        for tr in range(5, 55):
            name = mario.tr_identifier(participant, session, run, tr)
            LATENT[name] = latent[tr] = rng.standard_normal(N_LATENT)
            folder = root / participant / 'media' / 'ses-001'
            folder.mkdir(parents=True, exist_ok=True)
            for suffix in ('mp4', 'png', 'wav'):
                (folder / f'{name}.{suffix}').write_bytes(b'')
            media.append({'stimulus_id': name, 'session': session, 'run': run, 'tr': tr,
                          'repetition_id': f'rep-{run}', 'frames': 89, 'video_path': f'{participant}/media/ses-001/{name}.mp4',
                          'image_path': f'{participant}/media/ses-001/{name}.png',
                          'audio_path': f'{participant}/media/ses-001/{name}.wav'})
        values.append(hrf_convolve(latent @ weights, 1 / 1.49) + 0.3 * rng.standard_normal((N_TRS, N_PARCELS)))
        presentations.append(pd.DataFrame({'participant': participant, 'session': session, 'run': run,
                                           'tr': np.arange(N_TRS), 'stimulus_id': '',
                                           # the player holds RIGHT when latent 0 is high, A when latent 1 is
                                           'button_RIGHT': 1.2 * (latent[:, 0] > 0), 'button_A': 1.0 * (latent[:, 1] > 0.5),
                                           **{f'button_{b}': 0.0 for b in ('B', 'LEFT', 'UP', 'DOWN')}}))
    neuroid = pd.DataFrame({'parcel': np.arange(1, N_PARCELS + 1), 'parcel_name': [f'P{i}' for i in range(N_PARCELS)]})
    shared.write_assembly(np.concatenate(values), pd.concat(presentations, ignore_index=True), neuroid,
                          root / participant / 'ses-01' / 'timeseries_cneuromod2026.nc')
    shared.write_csv(pd.DataFrame(media), root / participant / 'media' / 'media.csv')


@pytest.fixture
def packaged(tmp_path, monkeypatch):
    monkeypatch.setenv('BRAINSCORE_DATA_HOME', str(tmp_path / 'home'))
    monkeypatch.setattr(mario_benchmark, 'TEST_RUNS', MADE_UP_TEST)
    root = tmp_path / 'packaged'
    _package(root, 'sub-01', seed=3)
    _package(root, 'sub-02', seed=4)
    return root


def _model(key='vision', cortex=('early', 'late')):
    from brainscore.selection import CompositeSelector
    layers = {'cortex': CompositeSelector(tuple((layer, None) for layer in cortex))}
    return BrainScoreModel('made-up-mario', region_layer_map=layers, extractor={key: _Extractor()},
                           behavioral_readout_layer='early', behavior_map={'behavior:choice': ('readout', 'argmax')})


def _benchmark(root):
    return Paugam2025Mario(('sub-01', 'sub-02'), identifier='Paugam2025-fMRI-mario-cortex', root=root)


@pytest.mark.parametrize('key', ['vision', 'video'])
def test_a_model_whose_layers_carry_the_signal_of_the_play_predicts_the_held_out_runs(packaged, key):
    score = brainscore.score(_model(key), _benchmark(packaged), check_mem=False)
    assert score.attrs['participants'] == ['sub-01', 'sub-02']
    assert float(score) > 0.6 and not score.attrs['normalized']
    facts = score.attrs['per_participant']['sub-01']
    assert facts['n_test_runs'] == 2 and facts['n_trs_scored'] == 2 * N_TRS
    assert facts['n_trs_with_play'] == 8 * 50 and facts['components_per_band'] == {'early': 12, 'late': 12}
    table = score.attrs['unit_scores']
    assert table.sizes == {'fold': 1, 'unit': 2 * N_PARCELS} and set(table['space'].values) == {'cneuromod2026'}
    assert list(table['index'].values[:N_PARCELS]) == list(range(N_PARCELS))
    assert region_score(score) == float(score)                       # the number from the table, to the bit
    assert 'references' not in score.attrs          # the references are of the full participant set


def test_each_reference_states_every_participant_and_their_mean():
    for name, reference in mario_benchmark.REFERENCES.items():
        values = reference['per_participant']
        assert set(values) == set(mario_benchmark.PARTICIPANTS), name
        assert reference['mean'] == pytest.approx(np.mean(list(values.values())), abs=1e-4), name


def test_no_test_run_reaches_the_fit_or_its_inner_folds(packaged, monkeypatch):
    seen = []
    real = mario_benchmark.banded_ridge

    def spy(bands, Y_train, train, test, *, alphas, groups=None):
        seen.append((np.asarray(train), np.asarray(test), groups, bands))
        return real(bands, Y_train, train, test, alphas=alphas, groups=groups)
    monkeypatch.setattr(mario_benchmark, 'banded_ridge', spy)
    score = brainscore.score(_model(), _benchmark(packaged), check_mem=False)
    assert len(seen) == 2
    for (train, test, groups, bands), name in zip(seen, ('sub-01', 'sub-02')):
        assert isinstance(bands, list)              # the bands as arrays of TRs (banded_ridge chooses the form)
        assert len(groups) == train.sum() and not set(groups) & MADE_UP_TEST
        assert test.sum() == score.attrs['per_participant'][name]['n_trs_scored']
    assert 'banded ridge' in score.attrs['fit'] and 'not stable at 100 draws' in score.attrs['fit_limits']
    facts = score.attrs['per_participant']['sub-01']
    assert list(facts['band_weights']) == ['early', 'late'] and 0 <= facts['penalty_at_lowest'] <= 1


def test_the_fit_keeps_the_value_of_this_case(packaged):
    # The value of this synthetic case with the banded ridge of himalaya (numpy backend, on the Mac, 2026-12-08; the
    # feature form gave it, and the kernel form that these few TRs now take gives it to 1e-9). The fit of release b8d3f43a (one penalty tuple for all parcels) gave 0.9363384965131638. The tolerance only
    # allows the rounding of another machine.
    score = brainscore.score(_model(), _benchmark(packaged), check_mem=False)
    assert float(score) == pytest.approx(0.9360804917523476, rel=1e-9)


def test_a_model_without_a_cortex_layer_is_not_applicable_before_any_data_is_read(tmp_path):
    model = BrainScoreModel('made-up-mario', region_layer_map={'V1': 'early'}, extractor={'vision': _Extractor()})
    score = brainscore.score(model, _benchmark(tmp_path / 'nothing-packaged-here'), check_mem=False)
    assert np.isnan(float(score))
    assert 'neural:cortex' in str(score.attrs)


THIRTEEN = tuple(f'layer{i}' for i in range(13))


def test_every_layer_the_model_names_is_one_band(packaged):
    score = brainscore.score(_model(cortex=THIRTEEN), _benchmark(packaged), check_mem=False)
    assert score.attrs['bands'] == list(THIRTEEN) and np.isfinite(float(score))     # the model's order
    assert score.attrs['per_participant']['sub-01']['components_per_band'] == {layer: 12 for layer in THIRTEEN}


def test_missing_media_name_the_command_that_makes_them(packaged):
    (packaged / 'sub-02' / 'media' / 'media.csv').unlink()
    with pytest.raises(Exception, match='data_packaging.mario'):
        brainscore.score(_model(), _benchmark(packaged), check_mem=False)


def test_the_registered_benchmark_asks_cortex_on_the_play_and_holds_out_about_a_fifth_of_the_runs():
    benchmark = brainscore.load_benchmark('Paugam2025-fMRI-mario-cortex')
    assert benchmark.requested_output_channels == {'neural:cortex'}
    assert {'vision:video', 'audio'} <= benchmark.required_input_channels
    by_participant = pd.Series([label.split('_')[0] for label in TEST_RUNS]).value_counts()
    assert set(by_participant.index) == {'sub-01', 'sub-02', 'sub-03', 'sub-05', 'sub-06'}
    assert (by_participant >= 10).all()


def _buttons(root):
    return Paugam2025MarioButtons(('sub-01', 'sub-02'), identifier='Paugam2025-behavior-mario-buttons', root=root)


def test_a_readout_on_layers_that_carry_the_play_names_the_held_buttons_above_chance(packaged, monkeypatch):
    monkeypatch.setattr(mario_benchmark, 'FIT_EVERY', 1)    # 300 fitting TRs here; the real runs give thousands
    score = brainscore.score(_model(), _buttons(packaged), check_mem=False)
    assert 'RIGHT' in score.attrs['choices'] and score.attrs['choices'][-1] == 'other'
    assert float(score) > score.attrs['chance_most_frequent'] + 0.1
    facts = score.attrs['per_participant']['sub-01']
    assert facts['n_test_trs'] == 2 * 50 and facts['n_fitting_trs'] == 6 * 50
    assert score.attrs['n_trials'] == 200 and score.attrs['answer_policy'] and score.attrs['result_validity'] == 'valid'


def test_the_chance_floor_lands_at_the_most_frequent_label(packaged):
    assert _buttons(packaged).execution_plan.metric_category == 'behavioral'
    score = brainscore.score(brainscore.load_model('chance-baseline'), _buttons(packaged), check_mem=False)
    assert float(score) == pytest.approx(score.attrs['chance_training_majority'])     # the first choice, every TR
    assert score.attrs['chance_training_majority'] <= score.attrs['chance_most_frequent']
    assert score.attrs['chance_uniform'] == 1 / len(score.attrs['choices'])


def test_the_registered_buttons_benchmark_asks_a_choice_on_the_play():
    benchmark = brainscore.load_benchmark('Paugam2025-behavior-mario-buttons')
    assert benchmark.requested_output_channels == {'behavior:choice'}
    assert 'vision:video' in benchmark.required_input_channels


def test_sessions_of_fewer_rows_give_the_same_score_and_one_participant_is_read_at_a_time(packaged, monkeypatch):
    whole = float(brainscore.score(_model(), _benchmark(packaged), check_mem=False))
    monkeypatch.setattr(mario_benchmark, 'CHUNK_ROWS', 150)          # 400 rows per participant: 3 sessions
    reads = []
    monkeypatch.setattr(mario_benchmark, '_series_shape', lambda participants, root: (len(RUNS) * N_TRS, N_PARCELS))
    real = mario_benchmark.load_dataset
    monkeypatch.setattr(mario_benchmark, 'load_dataset', lambda *a, **k: reads.append(a[1]) or real(*a, **k))
    benchmark = _benchmark(packaged)
    for _ in range(2):
        assert float(brainscore.score(_model(), benchmark, check_mem=False)) == pytest.approx(whole, abs=1e-6)
    assert reads == ['sub-01', 'sub-02'] * 2                        # read when scored, not kept on the benchmark


def test_sessions_in_parts_of_one_layer_give_the_values_of_one_pass(packaged, monkeypatch):
    import brainscore_core.memory as memory
    monkeypatch.setattr(mario_benchmark, 'CHUNK_ROWS', 150)          # 400 rows per participant: 3 sessions
    benchmark = _benchmark(packaged)
    assert benchmark.execution_plan.layers_per_pass == 1        # the plan score() judges before the run
    whole = brainscore.score(_model(cortex=THIRTEEN), benchmark, check_mem=True)        # the check passes the plan
    monkeypatch.setattr(memory, 'get_host_available_memory', lambda: 1)       # the host holds one layer at most
    parts = brainscore.score(_model(cortex=THIRTEEN), benchmark, check_mem=False)
    assert whole.attrs['neuroid_parts'] == 1 and (parts.attrs['layers_per_pass'], parts.attrs['neuroid_parts']) == (1, 13)
    assert float(parts).hex() == float(whole).hex()
    assert parts.attrs['unit_scores'].identical(whole.attrs['unit_scores'])


# The outside review of pull request 210.

class _WideExtractor(_Extractor):
    """Layer ``i`` has 1001 + i units: each layer is projected, with a matrix of its own width."""

    def __call__(self, stimuli, layers):
        latent = np.array([LATENT[i] for i in stimuli['stimulus_id']])
        widths = [1001 + int(layer[5:]) for layer in layers]
        blocks = [latent @ np.random.default_rng(zlib.crc32(layer.encode())).standard_normal((N_LATENT, width))
                  for layer, width in zip(layers, widths)]
        return NeuroidAssembly(np.concatenate(blocks, axis=1), dims=['presentation', 'neuroid'], coords={
            **{column: ('presentation', list(stimuli[column])) for column in stimuli.columns},
            'layer': ('neuroid', [layer for layer, width in zip(layers, widths) for _ in range(width)]),
            'neuroid_id': ('neuroid', [f'{layer}.{unit}' for layer, width in zip(layers, widths) for unit in range(width)])})


def test_projected_layers_of_more_widths_than_the_kept_matrices_in_parts_give_the_values_of_one_pass(
        packaged, monkeypatch):
    import brainscore_core.memory as memory
    from brainscore.selection import CompositeSelector
    model = lambda: BrainScoreModel('made-up-mario', extractor={'vision': _WideExtractor()},
                                    region_layer_map={'cortex': CompositeSelector(tuple((l, None) for l in THIRTEEN))})
    monkeypatch.setattr(memory, 'get_host_available_memory', lambda: 10 ** 12)
    whole = brainscore.score(model(), _benchmark(packaged), check_mem=False)
    monkeypatch.setattr(memory, 'get_host_available_memory', lambda: 1)       # the host holds one layer at most
    parts = brainscore.score(model(), _benchmark(packaged), check_mem=False)
    assert whole.attrs['neuroid_parts'] == 1 and parts.attrs['neuroid_parts'] == 13
    assert float(parts).hex() == float(whole).hex()
    assert whole.attrs['per_participant']['sub-01']['components_per_band'] == {layer: 100 for layer in THIRTEEN}


def _parts_subject(parts_of_session):
    """A subject that answers ``neural:cortex`` in parts after it read every row: ``parts_of_session(rows)`` gives
    the ``(part, layer)`` pairs of a session (``layer`` None: no layer coordinate)."""
    from brainscore_core import Subject
    from brainscore_core.streaming import StreamEvent

    class Parts(Subject):
        identifier = 'parts'
        in_channels, out_channels, required_channels = {'vision:image'}, {'neural:cortex'}, set()

        def participate(self, session):
            rows = [event.meta['stimulus_id'] for event in iter(session.next_input, None)
                    if event.channel == 'vision:image']
            values = _Extractor()(pd.DataFrame({'stimulus_id': rows}), ['early']).values
            for part, layer in parts_of_session(rows):
                answer = NeuroidAssembly(values, dims=['presentation', 'neuroid'], coords={
                    'stimulus_id': ('presentation', rows),
                    'neuroid_id': ('neuroid', [f'{part}.{unit}' for unit in range(values.shape[1])]),
                    **({'layer': ('neuroid', [layer] * values.shape[1])} if layer else {})})
                session.respond(StreamEvent('neural:cortex', answer, None, {'neuroid_part': part}))

        def reset(self):
            pass
    return Parts()


@pytest.mark.parametrize('layers', [('early', 'early'), (None, None)])
def test_a_layer_given_twice_in_a_session_is_an_error_not_an_overwrite(packaged, layers):
    subject = _parts_subject(lambda rows: [(f'part{i}', layer) for i, layer in enumerate(layers)])
    with pytest.raises(ValueError, match='already gave|names no layer'):     # core refuses at respond
        brainscore.score(subject, _benchmark(packaged), check_mem=False)


def test_a_layer_given_for_some_sessions_only_is_an_error(packaged, monkeypatch):
    monkeypatch.setattr(mario_benchmark, 'CHUNK_ROWS', 150)          # 400 rows per participant: 3 sessions
    sessions = []           # the recorded sessions (the width probe shows one row)

    def parts_of(rows):
        sessions.extend([rows] if len(rows) > 1 else [])
        return [('part0', 'early')] + ([('part1', 'late')] if len(sessions) == 1 and len(rows) > 1 else [])
    subject = _parts_subject(parts_of)
    with pytest.raises(ValueError, match="gave layer 'late' for some sessions only"):
        brainscore.score(subject, _benchmark(packaged), check_mem=False)


def test_the_memory_plan_counts_the_arrays_of_himalaya_on_the_host(packaged, monkeypatch):
    from brainscore.metrics import encoding
    plan = lambda: _benchmark(packaged).execution_plan.data_bytes
    rows = len(RUNS) * N_TRS
    of_himalaya = lambda: encoding.banded_ridge_bytes(rows - rows // 5, rows // 5 + 1, 40, len(mario_benchmark.ALPHA_GRID),
                                                      N_PARCELS, columns=4000)
    monkeypatch.setattr(encoding, '_himalaya_backend', lambda: 'torch_cuda')
    on_the_gpu = plan()
    assert on_the_gpu == of_himalaya() > 0          # with CUDA, the arrays himalaya keeps on the host
    monkeypatch.setattr(encoding, '_himalaya_backend', lambda: 'numpy')
    assert plan() == of_himalaya() > on_the_gpu


def test_the_memory_plan_counts_every_tr_and_parcel_of_a_participant(packaged):
    benchmark = _benchmark(packaged)
    assert benchmark.execution_plan.metric_observations == len(RUNS) * N_TRS and benchmark.execution_plan.n_targets == N_PARCELS

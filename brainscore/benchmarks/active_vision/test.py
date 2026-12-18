"""Tests of the active vision benchmark. The synthetic ones need no data; the ``slow`` ones need the datasets
(README.md) and are skipped without them."""
import json
import re
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from pybtex.database import parse_string

import brainscore
from brainscore import BrainScoreModel
from brainscore.benchmarks.active_vision import evaluation, paths, protocol
from brainscore.benchmarks.active_vision.baselines import CenterBiasPolicy, NeverAnswerPolicy, UniformPolicy
from brainscore.benchmarks.active_vision.benchmark import BIBTEX, FreeRunBenchmark, HSPBenchmark, run_sessions
from brainscore.benchmarks.active_vision.data import load_trials
from brainscore.benchmarks.active_vision.environments.replay import HumanReplayEnvironment
from brainscore.benchmarks.active_vision.environments.search import ActiveVisionEnvironment
from brainscore.benchmarks.active_vision.geometry import StimulusFrame
from brainscore.benchmarks.active_vision.metrics import curves

HERE = Path(__file__).parent


def has_data(dataset='COCO-Search18'):
    folder = {'COCO-Search18': 'VS/coco18_test_dataset', 'Waldo': 'VS/waldo'}[dataset]
    return (paths.vlm_datasets_root() / folder).is_dir()


def test_bibtex_has_our_papers_first_and_the_paper_of_every_dataset():
    entries = parse_string(BIBTEX, 'bibtex').entries
    assert list(entries) == ['pourrahimi2027closing', 'pourrahimi2025neural', 'chen2021cocosearch18', 'zhang2018finding',
                             'chen2020air', 'hudson2019gqa', 'sood2021vqamhug', 'goyal2017making']
    for entry in entries.values():
        assert entry.persons['author'] and {'title', 'year', 'url'} <= set(entry.fields)


needs_data = pytest.mark.skipif(not has_data(), reason='the datasets are not present; see README.md')


@pytest.fixture
def trials(tmp_path):
    """A search trial and a question on 200 x 100 images, 10 pixels per degree; the target is at the top right."""
    Image.new('RGB', (200, 100), (127, 127, 127)).save(tmp_path / 'image.png')
    mask = np.zeros((100, 200), np.uint8)
    mask[10:20, 170:190] = 255
    Image.fromarray(mask).save(tmp_path / 'mask.png')
    common = dict(image_path=str(tmp_path / 'image.png'), frame=StimulusFrame(200, 100, (20.0, 10.0)))
    search = protocol.Trial(dataset='COCO-Search18', trial_id='t', trial_key='k', task=protocol.TASK_VS,
                            instruction='cup', cue_category='cup', target_mask_path=str(tmp_path / 'mask.png'), **common)
    question = protocol.Trial(dataset='AiR-D', trial_id='q', trial_key='q', task=protocol.TASK_VQA,
                              instruction='What colour is it?', gt_answers=['grey'], **common)
    return search, question


def model(act, channels=('motor',)):
    return BrainScoreModel(identifier='test-model', policy=act, policy_out_channels=channels,
                           policy_in_channels=('observation', 'vision:image', 'instruction'))


@pytest.mark.parametrize('policy', [UniformPolicy, CenterBiasPolicy])
def test_a_chance_subject_is_seeded(policy, trials):
    first, second = (run_sessions(model(policy(), ('motor', 'behavior:probabilities')), [ActiveVisionEnvironment(trials[1])],
                                  ['motor', 'behavior:probabilities'])[0] for _ in range(2))
    assert first.n_fixations == protocol.MAX_STEPS_ANSWER and not first.answered
    assert np.isclose(first.steps[0].prob_map.sum(), 1.0)
    np.testing.assert_array_equal(first.fixations_px, second.fixations_px)


def test_every_registered_identifier_is_the_benchmarks_own():
    identifiers = re.findall(r"^benchmark_registry\['([^']+)'\]", (HERE / '__init__.py').read_text(), flags=re.M)
    assert len(identifiers) == 39
    for identifier in identifiers:
        assert brainscore.load_benchmark(identifier).identifier == identifier      # builds without the data


def test_an_answer_on_the_target_ends_the_trial(trials):
    run, = run_sessions(model(lambda row: {'motor': {'act': 'answer', 'x': 8.0, 'y': -3.5}}),
                        [ActiveVisionEnvironment(trials[0])], ['motor'])
    assert run.correct and run.end_reason == 'terminal' and len(run.steps) == 1


def test_a_question_is_answered_in_words(trials):
    run, = run_sessions(model(lambda row: {'motor': {'act': 'answer', 'text': 'Grey.'}}),
                        [ActiveVisionEnvironment(trials[1])], ['motor'])
    assert run.correct


def test_an_unusable_act_spends_the_step(trials):
    run, = run_sessions(model(lambda row: {'motor': {'act': 'jump'}}), [ActiveVisionEnvironment(trials[0])], ['motor'])
    assert len(run.steps) == protocol.MAX_STEPS_ANSWER and run.n_invalid == len(run.steps) and not run.answered


def test_the_fixate_protocol_ends_on_the_target(trials):
    run, = run_sessions(model(lambda row: {'motor': {'act': 'look', 'x': 8.0, 'y': -3.5}}),
                        [ActiveVisionEnvironment(trials[0], protocol.PROTOCOL_FIXATE)], ['motor'])
    assert run.found_at == 1


def test_a_replay_follows_the_participant(trials):
    gaze = []

    def act(row):
        gaze.append(row['observation']['gaze_px'])
        return {'motor': {'act': 'look', 'x': 0.0, 'y': 0.0}, 'behavior:probabilities': np.full(100, 0.01)}
    fixations = np.array([[100, 50], [30, 20], [170, 80], [50, 50]], float)
    run, = run_sessions(model(act, ('motor', 'behavior:probabilities')),
                        [HumanReplayEnvironment(trials[0], fixations, 'participant')], ['motor', 'behavior:probabilities'])
    assert gaze == [(100.0, 50.0), (30.0, 20.0), (170.0, 80.0)]
    assert all(step.prob_map is not None for step in run.steps)


def test_a_model_starts_each_trial_fresh(trials):
    class Counts:
        def __init__(self):
            self.n, self.first = 0, []

        def reset(self):
            self.n = 0

        def __call__(self, row):
            self.first += [self.n] if row['observation']['step'] == 0 else []
            self.n += 1
            return {'motor': {'act': 'look', 'x': 0.0, 'y': 0.0}}
    policy = Counts()
    run_sessions(model(policy), [ActiveVisionEnvironment(trials[0]), ActiveVisionEnvironment(trials[0])], ['motor'])
    assert policy.first == [0, 0]


def test_a_score_lies_between_chance_and_humans():
    assert evaluation.normalized_value(0.5, 0.0, 1.0) == 0.5
    assert evaluation.normalized_value(-1.0, 0.0, 1.0) == 0.0
    assert evaluation.normalized_value(3.0, 13.0, 1.0, lower_is_better=True) == pytest.approx(10 / 12)
    assert np.isnan(evaluation.normalized_value(0.1, 0.05, -0.21))       # humans below chance: nothing to rank


MAP = ('motor', 'behavior:probabilities')


@needs_data
@pytest.mark.slow
@pytest.mark.parametrize('cls, family, policy, channels', [
    (FreeRunBenchmark, 'correct_mismatch', NeverAnswerPolicy, ('motor',)), (FreeRunBenchmark, 'multimatch', UniformPolicy, MAP),
    (HSPBenchmark, 'hsp_nss', UniformPolicy, MAP), (HSPBenchmark, 'hsp_ig', CenterBiasPolicy, MAP)])
def test_chance_scores_zero(cls, family, policy, channels):
    score = brainscore.score(model(policy(), channels), cls('COCO-Search18', family))
    assert float(score) == pytest.approx(0.0, abs=1e-9)
    assert score.attrs['result_validity'] == 'valid' and score.attrs['n_trials_run'] == 612


@needs_data
@pytest.mark.slow
@pytest.mark.parametrize('family, protocol_name, expected', [
    ('multimatch', 'answer', 0.4757640), ('saccade_jsd', 'answer', 0.5943211),
    ('correct_mismatch', 'fixate', 0.3198839), ('saccade_jsd', 'fixate', 0.5875952)])
def test_a_model_that_looks_near_the_centre_keeps_its_score(family, protocol_name, expected):
    score = brainscore.score(model(CenterBiasPolicy(), MAP), FreeRunBenchmark('COCO-Search18', family, protocol_name))
    assert float(score) == pytest.approx(expected, abs=1e-6)


@needs_data
@pytest.mark.slow
@pytest.mark.parametrize('dataset', ['COCO-Search18', 'NaturalDesign', 'Waldo', 'AiR-D', 'VQA-MHUG'])
def test_human_curves_are_those_of_the_paper(dataset):
    """The participants' cumulative correct and completed curves (percent, 15 steps) of the paper's Figure 2."""
    expected = json.loads((HERE / 'test_figure2_human_curves.json').read_text())[dataset]
    trials = load_trials(dataset)
    pairs = curves._human_pairs(dataset, [t.trial_key for t in trials], trials[0].task, {})
    human = curves.human_curves(pairs, trials[0].task, 15)
    for name in ('correct', 'completed'):
        np.testing.assert_allclose(np.asarray(human[name]) * 100, expected[name], atol=1e-3)

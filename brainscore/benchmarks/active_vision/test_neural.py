"""Tests of the macaque preprocessing, the replay of the monkey's fixations and the neural metric, on synthetic
recordings in the published format (no data needed)."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from brainscore.benchmarks.active_vision.neural import monkey, predictivity
from brainscore.benchmarks.active_vision.neural.benchmark import MacaqueSearchPredictivity
from brainscore_core import Subject
from brainscore_core.streaming import StreamEvent

STEPS = Path(__file__).parent / 'prepare_neural_data'


@pytest.fixture
def raw_macaque(tmp_path):
    """Synthetic recordings in the published format of Zhang et al. (2025): (osf folder, neuron folder).

    One session per monkey, 40 correct trials and 5 error trials, 2 OFC and 3 VPA units, whose rates
    depend on the cell of the current fixation."""
    from scipy.io import savemat
    rng = np.random.default_rng(11)
    osf, neurons = tmp_path / "osf", tmp_path / "neurons"
    (osf / "imageset").mkdir(parents=True)
    objects = [c * 1000 + i for c in (1, 2, 3, 4) for i in (1, 2, 3)]
    for o in objects:
        Image.new("RGB", (64, 64), tuple(int(v) for v in rng.integers(0, 255, 3))).save(osf / "imageset" / f"{o}.bmp")
    xs, ys = np.array([-14.0, -2.0, 10.0]), np.array([10.0, 1.0, -8.0])
    for folder, session in (("RM006", "m06cat246"), ("RM008", "m08cat198")):
        (osf / folder / "cell list").mkdir(parents=True)
        (neurons / folder).mkdir(parents=True)
        n = 45
        info, sti, eye, onsets = np.zeros((n, 30)), np.empty((n, 1), object), np.empty((n, 1), object), []
        for k in range(n):
            s = np.zeros((12, 5))
            s[:, 0] = rng.choice(objects, 12)
            s[:, 1], s[:, 4] = np.arange(12), 1
            s[:, 2], s[:, 3] = rng.choice(xs, 12), rng.choice(ys, 12)
            m = int(rng.integers(5, 9))
            e = np.zeros((m, 8))
            e[:, 0] = np.arange(m)
            e[:, 1] = 10.0 * k + 0.3 * np.arange(m)
            e[:, 2] = e[:, 1] + 0.25
            e[0, 4:6] = 0.0                                   # the initial central fixation (dropped)
            e[1:, 4], e[1:, 5] = rng.choice(xs, m - 1), rng.choice(ys, m - 1)
            sti[k, 0], eye[k, 0] = s, e
            info[k, [0, 3, 4, 13, 15, 16, 28, 29]] = [k + 1, 5, rng.choice(objects), s[0, 0], s[0, 2], s[0, 3], 1, 36]
            if k >= 40:
                info[k, 28:30] = 0, 35                        # an error trial: not used
            onsets.append(e)
        for region, units in (("ofc", ("001a", "002a")), ("vpa", ("065a", "066a", "067b"))):
            lines = []
            for u in units:
                gain, spikes = rng.uniform(2, 60, (3, 3)), []
                for e in onsets:
                    for row in e[1:]:
                        rate = gain[int(np.argmin(abs(ys - row[5]))), int(np.argmin(abs(xs - row[4])))]
                        spikes.append(row[1] + 0.3 * rng.random(rng.poisson(rate * 0.3)))
                name = f"{session}spk{u}"
                savemat(neurons / folder / f"{name}.mat", {"TrlInfoMatrix": info, "SearchSti": sti, "SearchEye": eye,
                                                           "neuron": np.sort(np.concatenate(spikes))[None]})
                lines.append(f"start:{len(lines) + 1}:search:{name}:mapRF:{name.replace('cat', 'det')}:site:-3+5:0495:"
                             f"{region.upper()}:sample:0:array:0:prefer:NaN:end")
            (osf / folder / "cell list" / f"cell list {region}.txt").write_text("\n".join(lines) + "\n")
    return osf, neurons


@pytest.fixture
def prepared(raw_macaque, tmp_path):
    osf, neurons = raw_macaque
    selection, dataset = tmp_path / 'selection', tmp_path / 'dataset'
    common = ['--raw-root', osf, '--neurons-root', neurons]
    for step, arguments in (('step1_select_trials.py', [*common, '--output-root', selection, '--sessions-per-monkey', 1, 1,
                                                        '--minimum-trials', 10]),
                            ('step2_build_dataset.py', [*common, '--selection-root', selection, '--output-root', dataset])):
        subprocess.run([sys.executable, str(STEPS / step), *map(str, arguments)], check=True, capture_output=True)
    return dataset


class Cells(Subject):
    """Reports which of the 10 x 10 cells it looks at: one unit per cell."""
    identifier = 'cells'
    in_channels = {'vision:image', 'observation', 'control'}
    out_channels = {'motor', 'neural:OFC', 'neural:VPA'}

    def __init__(self, region):
        self.region, self.gaze = region, []

    def participate(self, session):
        while (event := session.next_input()) is not None:
            if event.channel == 'observation':
                x, y = event.payload['gaze_px']
                activity = np.zeros(100, np.float32)
                activity[int(min(y // 60, 9)) * 10 + int(min(x // 80, 9))] = 1
            elif event.channel == 'control' and event.payload == 'respond':
                self.gaze.append((x, y))
                session.respond(StreamEvent(f'neural:{self.region}', activity, None))
                session.respond(StreamEvent('motor', {'act': 'look', 'x': 0.0, 'y': 0.0}, None))


@pytest.mark.parametrize('region, neurons', [('OFC', 4), ('VPA', 6)])
def test_a_model_with_the_neurons_code_predicts_them(prepared, region, neurons):
    score = MacaqueSearchPredictivity(region, root=prepared, n_pcs=20, alpha=1.0)(Cells(region))
    assert score.attrs['n_neurons'] == neurons and score.attrs['n_sessions'] == 2
    assert float(score) > 0.5 and score.attrs['normalized'] is False


def test_the_replay_shows_every_fixation_but_the_last(prepared):
    subject, records = Cells('VPA'), monkey.load_records(prepared)
    MacaqueSearchPredictivity('VPA', root=prepared, n_pcs=20, alpha=1.0)(subject)
    expected = [tuple(f) for r in records for f in monkey.trial_and_fixations(r, prepared)[1][:-1]]
    np.testing.assert_allclose(subject.gaze, expected)


def test_only_correct_trials_are_used(prepared):
    assert all(record['trial']['correct'] == 1 for record in monkey.load_records(prepared))


def test_the_check_reports_a_dataset_that_is_not_the_papers(prepared):
    check = subprocess.run([sys.executable, str(STEPS / 'step3_check_dataset.py'), '--output-root', str(prepared)],
                           capture_output=True, text=True)
    assert check.returncode == 1 and 'DIFFERENT' in check.stdout


def test_activity_is_paired_with_the_rate_before_the_next_fixation():
    x, y, conditions = predictivity.pairs_from_trial(np.arange(6.0).reshape(3, 2), np.arange(8.0).reshape(4, 2),
                                                     [(0, 1), (2, 3), (4, 5), (6, 7)], cue_category=9)
    np.testing.assert_array_equal(y, np.arange(2.0, 8.0).reshape(3, 2))
    assert conditions.tolist() == [[9, 0, 1, 2, 3], [9, 2, 3, 4, 5], [9, 4, 5, 6, 7]]

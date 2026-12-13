"""Release check G4: the memory estimate of core against the peak a run measures, on small made-up data.

The estimate is the work above the process that ``check_memory`` refuses: the smallest available memory it
accepts, found by halving. The peak is measured by ``tracemalloc`` over one run (after a first run, so the
imports are done). ``tracemalloc`` sees the arrays of numpy and the objects of Python; it does not see the
work memory of BLAS and LAPACK, memory a library allocates in C without telling Python, mapped files, or
the process before the run. The gate is a coarse safety bound; every ratio is printed (run with ``-s``).
A benchmark whose estimate misses the bound by a measured fact states it in a ``Limit:`` sentence (``LIMITS``);
its case checks that the fact still holds.
"""
import tracemalloc

import numpy as np
import pandas as pd
import pytest

import brainscore
from brainscore_core import memory
from brainscore_core.contract import Subject
from brainscore_core.streaming import StreamEvent
from brainscore_core.streaming_helpers import drain_session_inputs
from brainscore_core.supported_data_standards.brainio.assemblies import NeuroidAssembly
from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet
from tests.test_benchmarks.test_benchmark_conformance import BUILDERS, _StandIn

pytestmark = pytest.mark.integration
LAYERS = tuple(f'l{i}' for i in range(12))       # 12 layers of 17 units: width 204, answered in one event
LIMITS = {      # benchmark -> (where its Limit: sentence is, what the bound check measures on made-up data)
    'Algonauts2025-video': ('algonauts2025/benchmark.py, execution_plan', 'under'),      # peak about 5 times
}

# The fit is a peak of its own (the plan's data_peak_bytes, when no part of the response is held); on the made-up data
# it is above the peak of the response, so a response a little wider does not move the estimate.
FIT_PEAK_ABOVE_RESPONSE = {'Gifford2022-EEG'}


def _estimate(subject, benchmark, monkeypatch):
    low, high = 1.0, 2.0 ** 40
    for _ in range(16):          # 2**(40 / 2**16): the estimate to within 0.05 percent
        middle = (low * high) ** 0.5
        with monkeypatch.context() as patch:
            patch.setattr(memory, 'get_host_available_memory', lambda: int(middle))
            try:
                assert memory.check_memory(subject, benchmark) == 'estimated', 'the check made no estimate'
                high = middle
            except memory.MemoryError:
                low = middle
    return high


def _peak(subject, benchmark):
    tracemalloc.start()
    try:
        brainscore.score(subject, benchmark, check_mem=False)
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def _subject(benchmark, width=17, **arguments):
    return _StandIn(benchmark, layers=LAYERS, width=width, **arguments)


def _cases(*checks, names=tuple(BUILDERS)):
    return [pytest.param(name, check, id=f'{name}-{check}') for name in names for check in checks]


@pytest.mark.parametrize('name, check', _cases('bound', names=tuple(name for name in BUILDERS if name not in LIMITS)))
def test_the_measured_peak_and_the_estimate_are_within_a_coarse_bound(name, check, tmp_path, monkeypatch):
    benchmark = BUILDERS[name](tmp_path, monkeypatch)
    _peak(_subject(benchmark), benchmark)
    estimate, peak = _estimate(_subject(benchmark), benchmark, monkeypatch), _peak(_subject(benchmark), benchmark)
    print(f'G4 {name}: peak {peak / 1e6:.2f} MB, estimate {estimate / 1e6:.2f} MB, ratio {peak / estimate:.2f}')
    assert peak <= 2.5 * estimate and estimate <= 10 * peak


@pytest.mark.parametrize('name', sorted(LIMITS))
def test_limit_the_estimate_of_a_benchmark_with_a_stated_limit_is_outside_the_bound_as_stated(
        name, tmp_path, monkeypatch):
    """Each benchmark of ``LIMITS`` states in a ``Limit:`` sentence that its estimate misses the coarse bound, and
    in which direction. A repair that brings it inside the bound fails this case: delete the sentence and the
    entry, and the benchmark joins the bound check."""
    benchmark = BUILDERS[name](tmp_path, monkeypatch)
    place, direction = LIMITS[name]
    if direction == 'no estimate':
        assert memory.check_memory(_subject(benchmark), benchmark).startswith('not run'), place
        return
    _peak(_subject(benchmark), benchmark)
    estimate, peak = _estimate(_subject(benchmark), benchmark, monkeypatch), _peak(_subject(benchmark), benchmark)
    print(f'G4 limit {name}: peak {peak / 1e6:.2f} MB, estimate {estimate / 1e6:.2f} MB, ratio {peak / estimate:.2f}')
    assert (estimate > 10 * peak) if direction == 'over' else (peak > 2.5 * estimate), place


def _with_targets(name, count, tmp_path, monkeypatch):
    from brainscore.benchmarks.allen2022 import test as allen
    from brainscore.benchmarks.paugam2025 import test as paugam
    from brainscore.benchmarks.stlaurent2026 import test as stlaurent
    if name == 'Allen2022-cortex':
        monkeypatch.setattr(allen, 'N_VERTICES', count)
        monkeypatch.setattr(allen, 'RELIABLE', np.ones(count, bool))
    monkeypatch.setattr(paugam, 'N_PARCELS', count)
    region = stlaurent._region
    with monkeypatch.context() as patch:        # undone after the packaging: the next count wraps the original
        patch.setattr(stlaurent, '_region', lambda rng, area, atlas, n, **options: region(
            rng, area, atlas, count if area == 'cortex' else n, **options))
        return BUILDERS[name](tmp_path, monkeypatch)


@pytest.mark.parametrize('name, check', _cases('targets', names=('StLaurent2026-cortex', 'Paugam2025-cortex',
                                                                  'Allen2022-cortex')))
def test_the_estimate_moves_with_the_target_count(name, check, tmp_path, monkeypatch):
    estimates = []
    for count in (100, 400):
        benchmark = _with_targets(name, count, tmp_path / str(count), monkeypatch)
        estimates.append(_estimate(_subject(benchmark), benchmark, monkeypatch))
    print(f'G4 {name}: estimate at 100 and 400 targets {estimates[0] / 1e6:.2f}, {estimates[1] / 1e6:.2f} MB')
    assert estimates[1] > estimates[0]


@pytest.mark.parametrize('name', ['StLaurent2026-cortex', 'Paugam2025-cortex'])
def test_a_subject_that_does_not_split_its_layers_is_estimated_as_one_that_splits(name, tmp_path, monkeypatch):
    # cortex-210 M3: the copy of a part (part_copy_bytes) is counted by the widest layer, not by the whole event of
    # a subject that answers all its layers at once. That subject still holds its other layers beside one part (the
    # held response is the whole event), which the estimate counts: at most 1.5 times (the extraction transient).
    benchmark = BUILDERS[name](tmp_path, monkeypatch)
    split, whole = (_estimate(_StandIn(benchmark, mode=mode, layers=LAYERS, width=2000), benchmark, monkeypatch)
                    for mode in ('parts', 'whole'))      # 12 layers of 2000 units
    held = benchmark.execution_plan.n_extraction_presentations * (len(LAYERS) - 1) * 2000 * 4
    print(f'G4 {name} M3: estimate split {split / 1e6:.2f} MB, whole {whole / 1e6:.2f} MB, '
          f'other layers held {held / 1e6:.2f} MB')
    assert whole <= 1.05 * split + 1.5 * held


@pytest.mark.parametrize('name, check', _cases('time-bins', 'float64', names=tuple(
    name for name in BUILDERS if LIMITS.get(name, (None, None))[1] != 'no estimate')))
def test_the_estimate_grows_by_what_more_time_bins_and_wider_values_hold(name, check, tmp_path, monkeypatch):
    # 12 layers of 400 units: the held response is above the benchmark's own floor (Allen2022 reads its data, 2 MB of
    # made-up data, before the run; an estimate held at that floor does not grow, and nor does the measured peak).
    benchmark, width = BUILDERS[name](tmp_path, monkeypatch), 400
    wider = {'time-bins': {'bins': 16}, 'float64': {'dtype': np.float64}}[check]
    one, more = (_estimate(_subject(benchmark, width=width, **arguments), benchmark, monkeypatch)
                 for arguments in ({'bins': None if check == 'float64' else 1}, wider))
    plan = getattr(benchmark, 'execution_plan', None)
    rows = plan.n_extraction_presentations if plan is not None else len(benchmark.stimulus_set)
    held = rows * len(LAYERS) * width * 4 * (15 if check == 'time-bins' else 1)    # the bytes the change adds
    print(f'G4 {name} {check}: estimate {one / 1e6:.2f} -> {more / 1e6:.2f} MB, held bytes added {held / 1e6:.2f} MB')
    if name in FIT_PEAK_ABOVE_RESPONSE and more - one < 0.9 * held:
        assert more >= one and held < benchmark.execution_plan.data_peak_bytes
        return
    assert more - one >= 0.9 * held


class _Answer(Subject):
    """Answers ``neural:IT`` with one response it holds before the run."""
    identifier, in_channels, out_channels = 'held-response', frozenset({'vision:image'}), frozenset({'neural:IT'})

    def __init__(self, response):
        self.response = response

    def participate(self, session):
        drain_session_inputs(session)
        session.respond(StreamEvent('neural:IT', self.response, None))


def test_a_run_on_a_64_mb_response_allocates_less_than_10_mb_beside_it():
    from brainscore.benchmarks import VoxelBenchmark
    ids = [f's{i}' for i in range(1024)]
    stimuli = StimulusSet(pd.DataFrame({'stimulus_id': ids, 'image_path': ids}))
    stimuli.identifier, stimuli.stimulus_paths = 'made-up-64-mb', dict(zip(ids, ids))
    response = NeuroidAssembly(np.ones((1024, 32768), np.float16), dims=['presentation', 'neuroid'], coords={
        'stimulus_id': ('presentation', ids), 'neuroid_id': ('neuroid', np.arange(32768))})
    benchmark = VoxelBenchmark(
        'made-up-64-mb', region='IT', participants=('p1',), stimuli=lambda: stimuli, bibtex='',
        data=lambda participant, shown: {'stimulus_id': ids, 'facts': {}},
        consume=lambda stimuli, parts: (lambda values, layers, positions: None,
                                        lambda: (np.zeros((1024, 1)), ['response'])),
        fit=lambda features, layers, part: (np.zeros(1), {}), value=lambda b, r, part: (None, 0.0, None, {}),
        stated=lambda layers, fitted: {})
    brainscore.score(_Answer(response), benchmark, check_mem=False)
    peak = _peak(_Answer(response), benchmark)
    print(f'G4 64 MB response: {peak / 1e6:.2f} MB allocated beside it')
    assert peak < 10e6


def test_the_small_eeg_form_is_within_the_bound_and_estimated_below_the_full_form(tmp_path, monkeypatch):
    """Gifford2022-EEG-things-3000 is the class of the Gifford2022-EEG case with fewer training concepts
    (``training_concepts``); here 5 of the 10 made-up concepts. Its estimate counts its own images."""
    from brainscore.benchmarks.gifford2022 import test as made_up
    root = made_up.packaged.__wrapped__(tmp_path, monkeypatch)
    small, full = made_up._benchmark(root, training_concepts=made_up.SMALL), made_up._benchmark(root)
    _peak(_subject(small), small)
    estimate, peak = _estimate(_subject(small), small, monkeypatch), _peak(_subject(small), small)
    print(f'G4 Gifford2022-EEG-things-3000 (made up): peak {peak / 1e6:.2f} MB, estimate {estimate / 1e6:.2f} MB')
    assert peak <= 2.5 * estimate and estimate <= 10 * peak
    assert estimate < _estimate(_subject(full), full, monkeypatch)

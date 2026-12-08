"""Release check G4: the memory estimate of core against the peak a run measures, on small made-up data.

The estimate is the work above the process that ``check_memory`` refuses: the smallest available memory it
accepts, found by halving. The peak is measured by ``tracemalloc`` over one run (after a first run, so the
imports are done). ``tracemalloc`` sees the arrays of numpy and the objects of Python; it does not see the
work memory of BLAS and LAPACK, memory a library allocates in C without telling Python, mapped files, or
the process before the run. The gate is a coarse safety bound; every ratio is printed (run with ``-s``).
A check that fails on the present code is on ``KNOWN`` with the fault it shows (release plan, phase 1).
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
_DATA = ('F6 (cortex-210 M1): the plan does not count the targets and data the run reads (20484 made-up voxels); '
         'the peak is about 130 times the estimate')
KNOWN = {      # (benchmark, check) -> the fault the failure shows
    ('StLaurent2026-cortex', 'bound'): ('F6: the plan states a band array of 4000 columns (40 x 100) for any subject; '
                                        'the estimate is about 15 times the peak'),
    ('Lahner2024-clips', 'bound'): _DATA, ('Lahner2024-frames', 'bound'): _DATA,
    ('Algonauts2025-video', 'bound'): 'F6: the peak is about 5 times the estimate (cause not traced in phase 1)',
    ('LeBel2023', 'bound'): 'the memory check makes no estimate: the benchmark states no plan and no stimulus set',
    ('Yeatman2021-readout', 'bound'): 'F6: the readout fit of a behavior category is not counted; peak 12 times',
    ('StLaurent2026-cortex', 'targets'): 'F6: the estimate does not move from 100 to 400 targets (cause not traced)',
    ('Allen2022-cortex', 'float64'): 'F6 (core#279 F7 point 1): a stated width skips the probe; 4 bytes a value',
    ('Allen2022-cortex', 'time-bins'): ('F6 (core#279 F7 point 1): a stated width skips the probe; the estimate grows '
                                        'by 64 percent of the bytes that 16 time bins add'),
    ('LeBel2023', 'float64'): 'the memory check makes no estimate (see bound)',
    ('LeBel2023', 'time-bins'): 'the memory check makes no estimate (see bound)',
}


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


def _subject(benchmark, **arguments):
    return _StandIn(benchmark, layers=LAYERS, width=17, **arguments)


def _cases(*checks, names=tuple(BUILDERS)):
    return [pytest.param(name, check, id=f'{name}-{check}', marks=[pytest.mark.xfail(
        strict=True, reason=KNOWN[name, check])] if (name, check) in KNOWN else [])
        for name in names for check in checks]


@pytest.mark.parametrize('name, check', _cases('bound'))
def test_the_measured_peak_and_the_estimate_are_within_a_coarse_bound(name, check, tmp_path, monkeypatch):
    benchmark = BUILDERS[name](tmp_path, monkeypatch)
    _peak(_subject(benchmark), benchmark)
    estimate, peak = _estimate(_subject(benchmark), benchmark, monkeypatch), _peak(_subject(benchmark), benchmark)
    print(f'G4 {name}: peak {peak / 1e6:.2f} MB, estimate {estimate / 1e6:.2f} MB, ratio {peak / estimate:.2f}')
    assert peak <= 2.5 * estimate and estimate <= 10 * peak


def _with_targets(name, count, tmp_path, monkeypatch):
    from brainscore.benchmarks.allen2022 import test as allen
    from brainscore.benchmarks.paugam2025 import test as paugam
    from brainscore.benchmarks.stlaurent2026 import test as stlaurent
    if name == 'Allen2022-cortex':
        monkeypatch.setattr(allen, 'N_VERTICES', count)
        monkeypatch.setattr(allen, 'RELIABLE', np.ones(count, bool))
    monkeypatch.setattr(paugam, 'N_PARCELS', count)
    region = stlaurent._region
    monkeypatch.setattr(stlaurent, '_region', lambda rng, area, atlas, n, **options: region(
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


@pytest.mark.parametrize('name, check', _cases('time-bins', 'float64'))
def test_the_estimate_grows_by_what_more_time_bins_and_wider_values_hold(name, check, tmp_path, monkeypatch):
    benchmark = BUILDERS[name](tmp_path, monkeypatch)
    wider = {'time-bins': {'bins': 16}, 'float64': {'dtype': np.float64}}[check]
    one, more = (_estimate(_subject(benchmark, **arguments), benchmark, monkeypatch)
                 for arguments in ({'bins': None if check == 'float64' else 1}, wider))
    plan = getattr(benchmark, 'execution_plan', None)
    rows = plan.n_extraction_presentations if plan is not None else len(benchmark.stimulus_set)
    held = rows * len(LAYERS) * 17 * 4 * (15 if check == 'time-bins' else 1)    # the bytes the change adds
    print(f'G4 {name} {check}: estimate {one / 1e6:.2f} -> {more / 1e6:.2f} MB, held bytes added {held / 1e6:.2f} MB')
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

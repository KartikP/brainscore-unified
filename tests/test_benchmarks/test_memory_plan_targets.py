"""The target count of the memory check: every neural benchmark of unified states it in its plan.

A plan with no ``n_targets`` makes the check assume 100 targets (``[assumed]`` in its message), or read the size of
an assembly that a run before it happened to load. On made-up data each covered form gets its count from its own
plan (``[ExecutionPlan]``) before any run; each registered neural benchmark is a class of a covered form, and a
voxel benchmark names the count among its plan fields.
"""
import re
import warnings

import pytest

import brainscore
from brainscore.benchmarks import VoxelBenchmark
from brainscore_core import memory
from tests.test_benchmarks.test_benchmark_conformance import BUILDERS, _StandIn

pytestmark = pytest.mark.integration
# A made-up form of the conformance check with no registered benchmark of its own: it states no plan.
NOT_REGISTERED = {'SensorTime-made-up'}


def _neural(benchmark) -> bool:
    return any(channel.startswith('neural:') for channel in benchmark.requested_output_channels)


@pytest.mark.parametrize('name', sorted(set(BUILDERS) - NOT_REGISTERED))
def test_the_check_reads_the_target_count_from_the_plan_before_any_run(name, tmp_path, monkeypatch, caplog):
    benchmark = BUILDERS[name](tmp_path, monkeypatch)
    assert _neural(benchmark)
    with caplog.at_level('INFO', logger='brainscore_core.memory'):
        assert memory.check_memory(_StandIn(benchmark), benchmark) == 'estimated'
    stated = re.findall(r'n_targets: (\d+) \[(\w+)\]', caplog.text)
    assert stated and all(source == 'ExecutionPlan' for _, source in stated), stated


def test_every_registered_neural_benchmark_is_a_class_with_a_made_up_case(tmp_path, monkeypatch):
    # the benchmark classes of the library that a made-up case is, or derives from (not the made-up classes)
    covered = tuple({cls for name in BUILDERS for cls in type(BUILDERS[name](tmp_path / name, monkeypatch)).__mro__
                     if cls.__module__.startswith('brainscore.benchmarks.') and '.test' not in cls.__module__})
    monkeypatch.setenv('BS_INSTALL_DEPENDENCIES', 'no')      # a build installs nothing (CogGym, NodeKit)
    checked = []
    for identifier in sorted(brainscore.benchmark_registry):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', DeprecationWarning)
                benchmark = brainscore.benchmark_registry[identifier]()
        except (FileNotFoundError, ImportError, brainscore.LoadError):   # local data or a library not here
            continue
        if not _neural(benchmark):
            continue
        checked.append(identifier)
        assert isinstance(benchmark, covered), f'{identifier}: {type(benchmark).__name__} has no made-up case'
        if isinstance(benchmark, VoxelBenchmark):      # the plan fields of the plugin, read without its data
            assert 'n_targets' in benchmark._plan, f'{identifier} states no target count in its plan'
    assert checked

"""Registers your benchmark in brainscore.benchmark_registry so
load_benchmark('your-benchmark') works.

``python -m brainscore.new benchmark <identifier>`` makes this folder in ``brainscore/benchmarks/``;
it registers by its presence there (no other file changes).

Write one literal line for each identifier, here and nowhere else: core's plugin
runner reads these lines. The folder is imported only when one of its identifiers is
asked for, so ``import brainscore`` stays light; ``benchmark.py`` loads data and metrics
when the benchmark is built, and imports a heavy package (torch and the like) inside the
function that needs it.
"""
from brainscore import benchmark_registry
from .benchmark import YourBenchmark

benchmark_registry['your-benchmark'] = YourBenchmark

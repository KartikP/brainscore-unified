"""Register the Sun 2025 motion benchmark; the data loads when the benchmark is built."""
from brainscore import benchmark_registry
from .benchmark import load_benchmark

benchmark_registry['Sun2025-motion-vector-error'] = load_benchmark

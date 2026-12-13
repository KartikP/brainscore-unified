"""Register explicitly named EWoK evaluation protocols."""
from brainscore import benchmark_registry
from .benchmark import EWoKBenchmark


benchmark_registry['EWoK-core-1.0-logprobs'] = lambda **configuration: EWoKBenchmark(mode='logprobs', **configuration)
benchmark_registry['EWoK-core-1.0-choice'] = lambda **configuration: EWoKBenchmark(mode='choice', **configuration)

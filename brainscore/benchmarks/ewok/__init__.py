"""Register explicitly named EWoK evaluation protocols."""
from functools import partial
from brainscore import benchmark_registry
from .benchmark import EWoKBenchmark


benchmark_registry['EWoK-core-1.0-logprobs'] = partial(EWoKBenchmark, mode='logprobs')
benchmark_registry['EWoK-core-1.0-choice'] = partial(EWoKBenchmark, mode='choice')

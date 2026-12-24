"""Unified Brain-Score benchmarks.

Benchmarks here reach a subject only through a session (a core helper such as
`neural_response`, which calls `participate`) and declare what they send
(`required_input_channels`), what they ask for (`requested_output_channels`)
and how their trials relate (`trial_memory`).

Each builds its score with `benchmark_score`, which writes the attributes every
unified score carries (`raw`, `ceiling`, `normalized`, `metric`,
`benchmark_version`); `not_estimated(reference)` is the ceiling of a benchmark that
measures none and states what its raw value is read against; `across_trial_variance(trials, trials_are=...)`
estimates a ceiling from repeated trials; `reference_ceiling(value, reference)` is a number that is not a
reliability, such as the accuracy of people; `restated(ceiling, value)` is a number that the benchmark derives from
a ceiling, such as the median over the units (`benchmark_score` refuses a ceiling whose number changed in another
way); `chosen_labels(answers)` gives
the label of each trial of a choice answer. The voxel benchmarks share `voxel_score`; a voxel
benchmark is a `VoxelBenchmark` built with the parts of its data set. A benchmark of many brain units states the
result of each unit in one table, `unit_scores`; `region_score(score, mask)` gives its number from the table, on
every unit or on the units of a mask.
"""
from ._ceilings import across_trial_variance, reference_ceiling, restated  # noqa: F401
from ._score import (benchmark_score, chosen_labels, not_estimated, region_score,  # noqa: F401
                     voxel_score)
from ._voxel_benchmark import VoxelBenchmark  # noqa: F401

__all__ = ['across_trial_variance', 'benchmark_score', 'chosen_labels', 'not_estimated', 'reference_ceiling',
           'region_score', 'restated', 'voxel_score', 'VoxelBenchmark']

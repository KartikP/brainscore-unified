"""Unified Brain-Score benchmarks.

Benchmarks here reach a subject only through a session (a core helper such as
`neural_response`, which calls `participate`) and declare what they send
(`required_input_channels`), what they ask for (`requested_output_channels`)
and how their trials relate (`trial_memory`).

Each builds its score with `benchmark_score`, which writes the attributes every
unified score carries (`raw`, `ceiling`, `normalized`, `metric`,
`benchmark_version`); `not_estimated(reference)` is the ceiling of a benchmark that
measures none and states what its raw value is read against; `chosen_labels(answers)` gives
the label of each trial of a choice answer. The voxel benchmarks share `noise_ceiling` and `voxel_score`; a voxel
benchmark is a `VoxelBenchmark` built with the parts of its data set.
"""
from ._score import benchmark_score, chosen_labels, noise_ceiling, not_estimated, voxel_score  # noqa: F401
from ._voxel_benchmark import VoxelBenchmark  # noqa: F401

__all__ = ['benchmark_score', 'chosen_labels', 'noise_ceiling', 'not_estimated', 'voxel_score', 'VoxelBenchmark']

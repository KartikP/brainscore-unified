"""NodeKit tasks as behavior benchmarks (``benchmark.py``); the task runs in ``brainscore.harnesses.nodekit``."""
from functools import partial

from brainscore import benchmark_registry
from .benchmark import NodeKitBenchmark


benchmark_registry['NodeKit.DriftingGabor'] = partial(NodeKitBenchmark, 'NodeKit.DriftingGabor', 'drifting-gabor')
benchmark_registry['NodeKit.TripletSimilarity'] = partial(
    NodeKitBenchmark, 'NodeKit.TripletSimilarity', 'triplet-similarity')
benchmark_registry['NodeKit.FaceArrangement'] = partial(NodeKitBenchmark, 'NodeKit.FaceArrangement', 'face-arrangement')

"""Topographic-alignment metrics: a model's spatial unit layout against cortical topography."""
from brainscore import metric_registry
from .metric import (
    TopographicMetric,
    SelectivityTopographicMetric,
    correlation_distance_profile,
    spatial_smoothness,
    topographic_alignment,
    selectivity_topographic_alignment,
    selectivity_maps,  # noqa: F401  (a re-export, importable from this path; not in __all__)
    selectivity_centroids,  # noqa: F401  (a re-export, as selectivity_maps)
)

__all__ = [
    'TopographicMetric', 'SelectivityTopographicMetric',
    'correlation_distance_profile', 'spatial_smoothness',
    'topographic_alignment', 'selectivity_topographic_alignment',
]

metric_registry['topographic-alignment'] = TopographicMetric
# Second axis (selectivity layout), for models the response-correlation axis cannot see.
metric_registry['selectivity-topographic-alignment'] = SelectivityTopographicMetric

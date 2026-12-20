"""Metrics for the unified interface.

Each registered metric is a plugin folder with its registry line, imported when its
identifier is asked for: ``topographic`` (the topographic-organization metrics, TDANN / TopoLM
fold-in). A model that predicts brain units itself is compared by a benchmark's direct step
(``brainscore.model_helpers.direct``), not by a metric.
Import a metric class from its plugin, for example
``from brainscore.metrics.topographic import TopographicMetric``. The tests of the metrics live under ``tests/``.
``encoding`` is the shared regression kit that benchmarks compose; it registers nothing.
``readout`` holds the fitted readouts that a ``BrainScoreModel`` and a benchmark both fit; it
registers nothing.
"""

__all__ = []

"""Registers your metric in brainscore.metric_registry so load_metric('your-metric') works.

``python -m brainscore.new metric <identifier>`` makes this folder in ``brainscore/metrics/``;
it registers by its presence there (no other file changes). Put the
test in ``test.py`` beside this file.
"""
from brainscore import metric_registry
from .metric import YourMetric

# The value is a factory; any args you pass to load_metric('your-metric', ...) are forwarded.
metric_registry['your-metric'] = YourMetric

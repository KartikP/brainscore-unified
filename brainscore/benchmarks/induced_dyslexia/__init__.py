"""Induced-dyslexia perturbation benchmark — registered variants.

A causal ablation benchmark: localize word-form units, switch them off, measure
the reading deficit against a matched random-ablation control. Built on the core
``UnitSelection`` family (``FunctionalSelection`` / ``RandomSelection`` /
``CompositeSelector``) + ``StateChange``. See ``benchmark.py``.

Two pinned variants by presentation; the reading test is the ``_answer`` variant of the ROAR
lexical decision (the subject states the label, no fitting stimuli):
- ``Yeatman2021-induced_dyslexia_answer-image`` — word images
- ``Yeatman2021-induced_dyslexia_answer-text``  — word strings
"""
from functools import partial

from brainscore import benchmark_registry


def _load(*arguments, **configuration):
    from .benchmark import InducedDyslexia
    return InducedDyslexia(*arguments, **configuration)


benchmark_registry['Yeatman2021-induced_dyslexia_answer-image'] = partial(
    _load, channels=('vision:image',), identifier='Yeatman2021-induced_dyslexia_answer-image')
benchmark_registry['Yeatman2021-induced_dyslexia_answer-text'] = partial(
    _load, channels=('text',), identifier='Yeatman2021-induced_dyslexia_answer-text')

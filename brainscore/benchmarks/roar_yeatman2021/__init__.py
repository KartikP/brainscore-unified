"""
ROAR (Yeatman 2021) lexical decision — registered variants.

Two variants of one choice task (ADR-0088), each for one input format:

- ``Yeatman2021-lexical_decision_answer-image``, ``-text``: the subject states the label
  of each word; there are no fitting stimuli.
- ``Yeatman2021-lexical_decision_readout-image``, ``-text``: the benchmark records the
  region it names (IT for word images, the language system for word strings) and fits the
  readout itself, the same way for every subject.

All share the same train/test split, ceiling, and metric.
"""

from functools import partial

from brainscore import benchmark_registry


def _load(*arguments, **configuration):
    from .benchmark import Yeatman2021LexicalDecision
    return Yeatman2021LexicalDecision(*arguments, **configuration)


benchmark_registry['Yeatman2021-lexical_decision_answer-image'] = partial(
    _load, channels=('vision:image',), identifier='Yeatman2021-lexical_decision_answer-image')
benchmark_registry['Yeatman2021-lexical_decision_answer-text'] = partial(
    _load, channels=('text',), identifier='Yeatman2021-lexical_decision_answer-text')
benchmark_registry['Yeatman2021-lexical_decision_readout-image'] = partial(
    _load, channels=('vision:image',), region='IT', identifier='Yeatman2021-lexical_decision_readout-image')
benchmark_registry['Yeatman2021-lexical_decision_readout-text'] = partial(
    _load, channels=('text',), region='language_system', identifier='Yeatman2021-lexical_decision_readout-text')

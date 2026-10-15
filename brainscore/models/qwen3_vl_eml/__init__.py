"""Lazy registrations for native EML interaction."""

from brainscore import model_registry


def _qwen():
    from .model import get_model
    return get_model()


def _null():
    from brainscore.model_helpers.eml_subject import RandomEMLSubject
    return RandomEMLSubject()


model_registry['qwen3-vl-8b-instruct-eml'] = _qwen
model_registry['eml-random'] = _null

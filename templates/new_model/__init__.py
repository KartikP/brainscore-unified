"""Registers your model in brainscore.model_registry so load_model('your-model') works.

``python -m brainscore.new model <identifier>`` makes this folder in ``brainscore/models/``;
it registers by its presence there (no other file changes).
"""
from brainscore import model_registry
from .model import get_model

model_registry['your-model'] = get_model

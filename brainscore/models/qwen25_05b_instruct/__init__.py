"""Small local instruction-following subject, loaded lazily."""
from brainscore import model_registry
from .model import get_model

model_registry['qwen2.5-0.5b-instruct'] = lambda: get_model()

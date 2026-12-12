from brainscore import model_registry
from .model import get_model

model_registry['paugam2025-untrained-cnn'] = lambda: get_model('paugam2025-untrained-cnn')

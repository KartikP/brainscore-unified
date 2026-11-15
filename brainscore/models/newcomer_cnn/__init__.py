from brainscore import model_registry
from .model import get_model

model_registry['newcomer-cnn'] = get_model
from .model import get_model_with_text

model_registry['newcomer-cnn-text'] = get_model_with_text

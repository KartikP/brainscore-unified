from brainscore import model_registry
from .model import get_model

model_registry['gpt2-small'] = lambda: get_model('gpt2-small')

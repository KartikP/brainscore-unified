from brainscore import model_registry
from .model import get_model

model_registry['mario-ppo'] = lambda: get_model('mario-ppo')
model_registry['mario-ppo-untrained'] = lambda: get_model('mario-ppo-untrained')

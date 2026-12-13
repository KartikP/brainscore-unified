from functools import partial

from brainscore import model_registry
from .model import get_model

model_registry['blip2-wav2vec2'] = partial(get_model, 'blip2-wav2vec2')

from brainscore import model_registry
from .model import WordRate

model_registry['word-rate'] = lambda: WordRate()

from brainscore import model_registry


def _load():  # defer imports to load time (keep `import brainscore` light)
    from .model import WordRate
    return WordRate()


model_registry['word-rate'] = _load

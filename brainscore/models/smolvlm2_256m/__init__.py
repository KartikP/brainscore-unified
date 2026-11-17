from brainscore import model_registry


def _loader(identifier):
    def load():  # defer heavy imports to load time (keep `import brainscore` light)
        from .model import get_model
        return get_model(identifier)
    return load


for _identifier in ('smolvlm2-256m', 'smolvlm2-2.2b'):
    model_registry[_identifier] = _loader(_identifier)

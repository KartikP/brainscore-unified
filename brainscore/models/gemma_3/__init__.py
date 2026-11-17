from brainscore import model_registry


def _loader(identifier):
    def load():  # defer heavy imports to load time (keep `import brainscore` light)
        from .model import get_model
        return get_model(identifier)
    return load


for _identifier in ('gemma-3-4b', 'gemma-3-12b', 'gemma-3-27b'):
    model_registry[_identifier] = _loader(_identifier)

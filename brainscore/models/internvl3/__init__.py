from brainscore import model_registry


def _loader(identifier):
    def load():  # defer heavy imports to load time (keep `import brainscore` light)
        from .model import get_model
        return get_model(identifier)
    return load


for _identifier in ('internvl3-1b', 'internvl3-8b', 'internvl3-14b'):
    model_registry[_identifier] = _loader(_identifier)

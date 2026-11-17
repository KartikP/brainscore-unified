from brainscore import model_registry


def _loader(identifier):
    def load():  # defer heavy imports to load time (keep `import brainscore` light)
        from .model import get_model
        return get_model(identifier)
    return load


for _identifier in ('qwen3-vl-2b', 'qwen3-vl-4b', 'qwen3-vl-8b', 'qwen3-vl-32b', 'qwen3-vl-30b-a3b'):
    model_registry[_identifier] = _loader(_identifier)

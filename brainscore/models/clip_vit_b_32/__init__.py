from brainscore import model_registry


def _loader(identifier):
    def load():  # heavy imports at load time, not at `import brainscore`
        from .model import get_model
        return get_model(identifier)
    return load


model_registry['clip-vit-b-32'] = _loader('clip-vit-b-32')
model_registry['clip-vit-b-32-zero-shot'] = _loader('clip-vit-b-32-zero-shot')

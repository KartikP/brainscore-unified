from brainscore import declares, model_registry


def _load():  # defer heavy imports to load time (keep `import brainscore` light)
    from .model import get_model
    return get_model('vjepa2-vitl-16f')


# The channels of the model, read before its weights load (checked against the loaded model).
model_registry['vjepa2-vitl-16f'] = declares(_load, inputs={'vision:video', 'control'},
                                             outputs={'neural:V1', 'neural:V2', 'neural:V4', 'neural:IT', 'neural:cortex'})

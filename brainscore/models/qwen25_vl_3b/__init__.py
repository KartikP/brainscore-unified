from brainscore import model_registry


def _loader(identifier, probabilities):
    def load():  # heavy imports at load time, not at `import brainscore`
        from .model import get_model
        return get_model(identifier, probabilities=probabilities)
    return load


model_registry['qwen2.5-vl-3b'] = _loader('qwen2.5-vl-3b', 'readout')
model_registry['qwen2.5-vl-3b-vwfa'] = _loader('qwen2.5-vl-3b-vwfa', 'likelihood')

# The 7B: the same vision tower and parts, a larger decoder.
model_registry['qwen2.5-vl-7b'] = _loader('qwen2.5-vl-7b', 'readout')
model_registry['qwen2.5-vl-7b-vwfa'] = _loader('qwen2.5-vl-7b-vwfa', 'likelihood')

# Explicit precision identity; historical float16 registrations stay unchanged.
model_registry['qwen2.5-vl-3b-bf16'] = _loader('qwen2.5-vl-3b-bf16', 'readout')

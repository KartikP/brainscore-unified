import pytest
from brainscore import load_model


def test_has_identifier():
    model = load_model('videomae-base')
    assert model.identifier == 'videomae-base'


def test_cortex_takes_every_encoder_block():
    from brainscore.models.videomae_base.model import CORTEX_LAYERS, region_layers
    assert region_layers()['cortex'].layer_paths == CORTEX_LAYERS


def test_each_cortex_layer_is_the_mlp_hidden_layer_of_a_block_with_no_weights():
    transformers = pytest.importorskip('transformers')
    import torch
    from brainscore.models.videomae_base.model import CORTEX_LAYERS
    with torch.device('meta'):
        network = transformers.VideoMAEModel(transformers.VideoMAEConfig())      # VideoMAE base
    modules = dict(network.named_modules())
    assert all(layer.endswith('.intermediate.intermediate_act_fn') and layer in modules for layer in CORTEX_LAYERS)


# The checkpoint's own processor settings (MCG-NJU/videomae-base, preprocessor_config.json).
_PROCESSOR_CONFIG = {'do_center_crop': True, 'do_normalize': True, 'do_resize': True,
                     'feature_extractor_type': 'VideoMAEFeatureExtractor', 'image_mean': [0.485, 0.456, 0.406],
                     'image_std': [0.229, 0.224, 0.225], 'resample': 2, 'size': 224}


def test_the_processor_is_the_pil_implementation_with_the_pixels_of_the_old_load(monkeypatch, tmp_path):
    """``get_model`` loads the PIL processor through the auto class; on transformers 4 that is the class the
    old load named, with the same pixels. The settings come from a local folder: nothing is downloaded."""
    import json
    import numpy as np
    import torch
    import transformers
    from brainscore.models.videomae_base import model as registration
    (tmp_path / 'preprocessor_config.json').write_text(json.dumps(_PROCESSOR_CONFIG))
    (tmp_path / 'config.json').write_text(json.dumps({'model_type': 'videomae'}))
    load = transformers.AutoImageProcessor.from_pretrained.__func__
    loaded = []

    def local(cls, name, **kwargs):
        assert name == 'MCG-NJU/videomae-base'
        loaded.append(load(cls, str(tmp_path), **kwargs))
        return loaded[-1]
    monkeypatch.setattr(transformers.AutoImageProcessor, 'from_pretrained', classmethod(local))
    monkeypatch.setattr(transformers.VideoMAEModel, 'from_pretrained',
                        classmethod(lambda cls, *args, **kwargs: cls(transformers.VideoMAEConfig(
                            hidden_size=8, num_hidden_layers=12, num_attention_heads=2, intermediate_size=16))))
    registration.get_model('videomae-base')
    processor, = loaded
    bases = [cls.__name__ for cls in type(processor).__mro__]
    assert not type(processor).__name__.endswith('Fast') and 'TorchvisionBackend' not in bases
    if int(transformers.__version__.split('.')[0]) < 5:
        old = transformers.VideoMAEImageProcessor.from_pretrained(str(tmp_path), use_fast=False)
        assert type(processor) is type(old)
        frames = list(np.random.RandomState(0).randint(0, 255, (16, 120, 160, 3), dtype=np.uint8))
        assert torch.equal(registration._make_preprocessing(processor)(frames),
                           registration._make_preprocessing(old)(frames))

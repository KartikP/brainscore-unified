import functools

from brainscore import CompositeSelector

BIBTEX = ''

# The output of each of the 12 FocalNet blocks of the four stages (depths 2, 2, 6, 2), first to last.
LAYERS = [f'layers.{stage}.blocks.{block}' for stage, depth in enumerate((2, 2, 6, 2)) for block in range(depth)]

# The four regions as the production database holds them (the result of the legacy layer search),
# and cortex: every layer above.
REGION_LAYER_MAP = {
    'V1': 'layers.1.blocks.0',
    'V2': 'layers.2.blocks.0',
    'V4': 'layers.2.downsample',
    'IT': 'layers.2.blocks.5',
    'cortex': CompositeSelector(tuple((layer, None) for layer in LAYERS)),
}
# Limit: the network's ImageNet classifier is not wired, so a choice without fitting stimuli (an ImageNet label
# task) is not applicable; legacy/focalnet_tiny_lrf_in1k answers it.
# The last layer of the legacy layer list.
BEHAVIORAL_READOUT_LAYER = 'head.fc'


def get_model():
    # The heavy packages are imported here: __init__.py imports this file when brainscore is imported.
    import timm
    from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper, load_preprocess_images

    model = timm.create_model('focalnet_tiny_lrf.ms_in1k', pretrained=True)
    preprocessing = functools.partial(load_preprocess_images, image_size=224)
    wrapper = PytorchWrapper(identifier='focalnet_tiny_lrf_in1k', model=model, preprocessing=preprocessing)
    wrapper.image_size = 224
    return wrapper

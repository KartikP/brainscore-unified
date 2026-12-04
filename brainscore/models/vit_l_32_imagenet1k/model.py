import functools

from brainscore import CompositeSelector

BIBTEX = """@inproceedings{
                dosovitskiy2021an,
                title={An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale},
                author={Alexey Dosovitskiy and Lucas Beyer and Alexander Kolesnikov and Dirk Weissenborn and Xiaohua Zhai and Thomas Unterthiner and Mostafa Dehghani and Matthias Minderer and Georg Heigold and Sylvain Gelly and Jakob Uszkoreit and Neil Houlsby},
                booktitle={International Conference on Learning Representations},
                year={2021},
                url={https://openreview.net/forum?id=YicbFdNTTy}
                }"""

# The output of each of the 24 transformer blocks, from the first to the last before the final norm and head.
LAYERS = [f'transformer.blocks.{i}' for i in range(24)]

# The four regions as brainscore_vision committed them for this network, and cortex: every layer above.
REGION_LAYER_MAP = {
    'V1': 'transformer.blocks.2.pwff.fc2',
    'V2': 'transformer.blocks.16.pwff.fc2',
    'V4': 'transformer.blocks.0.pwff.fc2',
    'IT': 'transformer.blocks.6.pwff.fc2',
    'cortex': CompositeSelector(tuple((layer, None) for layer in LAYERS)),
}
# Limit: the network's ImageNet classifier is not wired, so a choice without fitting stimuli (an ImageNet label
# task) is not applicable; legacy/ViT_L_32_imagenet1k answers it.
# The last layer of the legacy layer list.
BEHAVIORAL_READOUT_LAYER = 'transformer.blocks.23.pwff.fc2'


def get_model():
    # The heavy packages are imported here: __init__.py imports this file when brainscore is imported.
    import ssl
    from pytorch_pretrained_vit import ViT
    from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper, load_preprocess_images

    # The weights download needs this, as in the brainscore_vision plugin.
    ssl._create_default_https_context = ssl._create_unverified_context
    # PyTorch implementation and converted weights from https://github.com/lukemelas/PyTorch-Pretrained-ViT.
    # 'L_32_imagenet1k' (the weights fine-tuned on ImageNet-1k at 384 pixels), as the legacy name[4:] gives;
    # 'L_32' would be the ImageNet-21k weights at 224 pixels.
    model = ViT('L_32_imagenet1k', pretrained=True)
    preprocessing = functools.partial(load_preprocess_images, image_size=model.image_size[0])
    wrapper = PytorchWrapper(identifier='ViT_L_32_imagenet1k', model=model, preprocessing=preprocessing)
    wrapper.image_size = model.image_size[0]
    return wrapper

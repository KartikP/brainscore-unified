import functools

from brainscore import CompositeSelector, rowwise

BIBTEX = """@inproceedings{
                dosovitskiy2021an,
                title={An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale},
                author={Alexey Dosovitskiy and Lucas Beyer and Alexander Kolesnikov and Dirk Weissenborn and Xiaohua Zhai and Thomas Unterthiner and Mostafa Dehghani and Matthias Minderer and Georg Heigold and Sylvain Gelly and Jakob Uszkoreit and Neil Houlsby},
                booktitle={International Conference on Learning Representations},
                year={2021},
                url={https://openreview.net/forum?id=YicbFdNTTy}
                }"""

# The MLP hidden layer of each of the 24 transformer blocks, after the GELU (owner, 2026-12-08): 145 tokens x 4,096
# units a layer. pytorch_pretrained_vit applies the GELU as a function, so ``get_model`` gives each block's
# feed-forward part the GELU as a module ``act`` (``add_activation_modules``).
LAYERS = [f'transformer.blocks.{i}.pwff.act' for i in range(24)]

# The four regions as brainscore_vision committed them for this network, and cortex: every layer above.
REGION_LAYER_MAP = {
    'V1': 'transformer.blocks.2.pwff.fc2',
    'V2': 'transformer.blocks.16.pwff.fc2',
    'V4': 'transformer.blocks.0.pwff.fc2',
    'IT': 'transformer.blocks.6.pwff.fc2',
    'cortex': CompositeSelector(tuple((layer, None) for layer in LAYERS)),
}
# The last layer of the legacy layer list.
BEHAVIORAL_READOUT_LAYER = 'transformer.blocks.23.pwff.fc2'


def add_activation_modules(model) -> None:
    """Give each block's feed-forward part its GELU as a module ``act``, so that a hook can record the hidden layer.

    pytorch_pretrained_vit computes ``fc2(F.gelu(fc1(x)))``; ``torch.nn.GELU()`` calls the same function with the
    same arguments, so every value of the model stays the same (a test compares the outputs). The forward is a method
    bound to its module (``types.MethodType``), so a deep copy of the network computes with its own modules."""
    import types
    import torch
    for block in model.transformer.blocks:
        feed_forward = block.pwff
        feed_forward.act = torch.nn.GELU()
        feed_forward.forward = types.MethodType(_feed_forward, feed_forward)


def _feed_forward(self, x):
    """The forward of a block's feed-forward part with its GELU as a module: ``fc2(act(fc1(x)))``."""
    return self.fc2(self.act(self.fc1(x)))


def get_model():
    # The heavy packages are imported here: __init__.py imports this file, and a registration loads none.
    import ssl
    from pytorch_pretrained_vit import ViT
    from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper, load_preprocess_images

    # PyTorch implementation and converted weights from https://github.com/lukemelas/PyTorch-Pretrained-ViT.
    # 'L_32_imagenet1k' (the weights fine-tuned on ImageNet-1k at 384 pixels), as the legacy name[4:] gives;
    # 'L_32' would be the ImageNet-21k weights at 224 pixels.
    # No certificate check for this one download, as in the brainscore_vision plugin.
    checked = ssl._create_default_https_context
    ssl._create_default_https_context = ssl._create_unverified_context
    try:
        model = ViT('L_32_imagenet1k', pretrained=True)
    finally:
        ssl._create_default_https_context = checked
    add_activation_modules(model)
    preprocessing = rowwise(functools.partial(load_preprocess_images, image_size=model.image_size[0]))
    wrapper = PytorchWrapper(identifier='ViT_L_32_imagenet1k', model=model, preprocessing=preprocessing)
    wrapper.independent_layers = True
    wrapper.image_size = model.image_size[0]
    return wrapper

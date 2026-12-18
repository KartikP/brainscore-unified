import functools

from brainscore import CompositeSelector, rowwise

BIBTEX = """@InProceedings{pmlr-v97-tan19a,
  title = {{E}fficient{N}et: Rethinking Model Scaling for Convolutional Neural Networks},
  author = {Tan, Mingxing and Le, Quoc},
  booktitle = {Proceedings of the 36th International Conference on Machine Learning},
  pages = {6105--6114},
  year = {2019},
  editor = {Chaudhuri, Kamalika and Salakhutdinov, Ruslan},
  volume = {97},
  series = {Proceedings of Machine Learning Research},
  publisher = {PMLR},
  url = {https://proceedings.mlr.press/v97/tan19a.html}
}"""

# The output of every 2nd of the 55 MBConv blocks, from the first to the last: 28 layers (the rule: at most
# 40, every k-th block with the smallest such k). The stem and the head are left out: their activation is
# one shared module that runs twice for one image.
LAYERS = [f'_blocks.{block}' for block in range(0, 55, 2)]

# The four regions as brainscore_vision committed them for this network, and cortex: every layer above.
REGION_LAYER_MAP = {
    'V1': '_blocks.14',
    'V2': '_blocks.24',
    'V4': '_blocks.11',
    'IT': '_blocks.38',
    'cortex': CompositeSelector(tuple((layer, None) for layer in LAYERS)),
}
BEHAVIORAL_READOUT_LAYER = '_blocks.54'


def get_model():
    # The heavy packages are imported here: __init__.py imports this file, and a registration loads none.
    from efficientnet_pytorch import EfficientNet
    from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper, load_preprocess_images

    model = EfficientNet.from_pretrained('efficientnet-b7', advprop=True)
    model.set_swish(memory_efficient=False)
    preprocessing = rowwise(functools.partial(load_preprocess_images, image_size=224,
                                              normalize_mean=(0.5, 0.5, 0.5), normalize_std=(0.5, 0.5, 0.5)))
    wrapper = PytorchWrapper(identifier='AdvProp_efficientnet-b7', model=model, preprocessing=preprocessing)
    wrapper.independent_layers = True
    # The logits are the classifier _fc, as the brainscore_vision plugin states; without this line the extractor
    # takes the last module that the network defines.
    wrapper._output_layer = lambda: model._fc
    wrapper.image_size = 224
    return wrapper

import functools

from brainscore import CompositeSelector, rowwise

BIBTEX = """@inproceedings{he2016deep,
  title={Deep residual learning for image recognition},
  author={He, Kaiming and Zhang, Xiangyu and Ren, Shaoqing and Sun, Jian},
  booktitle={Proceedings of the IEEE conference on computer vision and pattern recognition},
  pages={770--778},
  year={2016}
}"""

# The output of each residual block over the full depth (3, 4, 6, 3 blocks).
LAYERS = ([f'layer1.{i}' for i in range(3)] + [f'layer2.{i}' for i in range(4)] +
          [f'layer3.{i}' for i in range(6)] + [f'layer4.{i}' for i in range(3)])

# The four regions as brainscore_vision committed them for this network, and cortex: every layer above.
REGION_LAYER_MAP = {
    'V1': 'layer2.3',
    'V2': 'layer3.0',
    'V4': 'layer2.3',
    'IT': 'layer4.0',
    'cortex': CompositeSelector(tuple((layer, None) for layer in LAYERS)),
}
BEHAVIORAL_READOUT_LAYER = 'avgpool'


def get_model():
    # The heavy packages are imported here: __init__.py imports this file, and a registration loads none.
    import torchvision.models
    from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper, load_preprocess_images

    model = torchvision.models.resnet50(weights='IMAGENET1K_V1')
    preprocessing = rowwise(functools.partial(load_preprocess_images, image_size=224))
    wrapper = PytorchWrapper(identifier='resnet_50_v1', model=model, preprocessing=preprocessing)
    wrapper.independent_layers = True
    wrapper.image_size = 224
    return wrapper

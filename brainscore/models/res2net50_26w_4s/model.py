import functools

from brainscore import CompositeSelector, rowwise

BIBTEX = """@article{DBLP:journals/corr/abs-1904-01169,
  author       = {Shanghua Gao and
                  Ming{-}Ming Cheng and
                  Kai Zhao and
                  Xinyu Zhang and
                  Ming{-}Hsuan Yang and
                  Philip H. S. Torr},
  title        = {Res2Net: {A} New Multi-scale Backbone Architecture},
  journal      = {CoRR},
  volume       = {abs/1904.01169},
  year         = {2019},
  url          = {http://arxiv.org/abs/1904.01169}
}"""

# The output of each Res2Net block over the full depth (3, 4, 6, 3 blocks).
LAYERS = ([f'layer1.{i}' for i in range(3)] + [f'layer2.{i}' for i in range(4)] +
          [f'layer3.{i}' for i in range(6)] + [f'layer4.{i}' for i in range(3)])

# The four regions as brainscore_vision committed them for this network, and cortex: every layer above.
REGION_LAYER_MAP = {
    'V1': 'layer1.0',
    'V2': 'layer3.0',
    'V4': 'layer2.1',
    'IT': 'layer3.5',
    'cortex': CompositeSelector(tuple((layer, None) for layer in LAYERS)),
}
BEHAVIORAL_READOUT_LAYER = 'fc'


def get_model():
    # The heavy packages are imported here: __init__.py imports this file, and a registration loads none.
    import torch
    from brainscore_core.supported_data_standards.brainio.s3 import load_weight_file
    from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper, load_preprocess_images
    from .helpers.res2net import Bottle2neck, Res2Net

    model = Res2Net(Bottle2neck, [3, 4, 6, 3], baseWidth=26, scale=4)
    weights_path = load_weight_file(bucket="brainscore-storage", folder_name="brainscore-vision/models",
                                    relative_path="Res2Net50_26w_4s/res2net50_26w_4s-06e79181.pth",
                                    version_id="null",
                                    sha1="905ad1183c7c8fb4b13f0df8c1a22bb76ee2a2fb")
    model.load_state_dict(torch.load(weights_path, map_location='cpu'))
    preprocessing = rowwise(functools.partial(load_preprocess_images, image_size=224))
    wrapper = PytorchWrapper(identifier='Res2Net50_26w_4s', model=model, preprocessing=preprocessing)
    wrapper.independent_layers = True
    wrapper.image_size = 224
    return wrapper

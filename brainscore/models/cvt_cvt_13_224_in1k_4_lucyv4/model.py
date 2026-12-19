import functools

from brainscore import CompositeSelector, rowwise

BIBTEX = """@misc{wu2021cvtintroducingconvolutionsvision,
                    title={CvT: Introducing Convolutions to Vision Transformers},
                    author={Haiping Wu and Bin Xiao and Noel Codella and Mengchen Liu and Xiyang Dai and Lu Yuan and Lei Zhang},
                    year={2021},
                    eprint={2103.15808},
                    archivePrefix={arXiv},
                    primaryClass={cs.CV},
                    url={https://arxiv.org/abs/2103.15808},
              }"""

# The MLP hidden layer of each transformer layer of the three stages (depths 1, 2 and 10), first to last
# (``intermediate.activation``: the output of the activation of the layer's feed-forward part; owner, 2026-12-08).
LAYERS = ([f'cvt.encoder.stages.0.layers.{i}.intermediate.activation' for i in range(1)]
          + [f'cvt.encoder.stages.1.layers.{i}.intermediate.activation' for i in range(2)]
          + [f'cvt.encoder.stages.2.layers.{i}.intermediate.activation' for i in range(10)])

# The four regions as brainscore_vision committed them for this network, and cortex: every layer above.
REGION_LAYER_MAP = {
    'V1': 'cvt.encoder.stages.1.layers.0',
    'V2': 'cvt.encoder.stages.1.layers.1',
    'V4': 'cvt.encoder.stages.2.layers.0',
    'IT': 'cvt.encoder.stages.2.layers.1',
    'cortex': CompositeSelector(tuple((layer, None) for layer in LAYERS)),
}
# The last layer of the legacy layer list.
BEHAVIORAL_READOUT_LAYER = 'layernorm'


def get_model():
    # The heavy packages are imported here: __init__.py imports this file, and a registration loads none.
    import torch
    from transformers import AutoImageProcessor, CvtForImageClassification
    from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper

    # https://huggingface.co/models?sort=downloads&search=cvt
    image_size = 224
    # The slow ConvNextImageProcessor: the class that the legacy AutoFeatureExtractor gives, without the
    # deprecated feature-extractor name.
    processor = AutoImageProcessor.from_pretrained('microsoft/cvt-13', use_fast=False)
    # float32 named: transformers 5 loads the checkpoint dtype by default, 4.57 loads float32.
    model = CvtForImageClassification.from_pretrained('microsoft/cvt-13', dtype=torch.float32)
    preprocessing = rowwise(functools.partial(load_preprocess_images, processor=processor, image_size=image_size))
    wrapper = PytorchWrapper(identifier='cvt_cvt-13-224-in1k_4_LucyV4', model=model, preprocessing=preprocessing)
    wrapper.independent_layers = True
    wrapper.image_size = image_size
    return wrapper


def load_preprocess_images(image_filepaths, image_size, processor=None, **kwargs):
    # Copied from the brainscore_vision plugin: a PIL resize to the square size, then the processor
    # or the torchvision resize and ImageNet normalization.
    import torch
    from brainscore_vision.model_helpers.activations.pytorch import load_images
    images = load_images(image_filepaths)
    images = [image.resize((image_size, image_size)) for image in images]
    if processor is not None:
        images = [processor(images=image, return_tensors="pt", **kwargs) for image in images]
        if len(images[0].keys()) != 1:
            raise NotImplementedError(f'unknown processor for getting model {processor}')
        assert list(images[0].keys())[0] == 'pixel_values'
        images = [image['pixel_values'] for image in images]
        images = torch.cat(images)
        images = images.cpu().numpy()
    else:
        images = preprocess_images(images, image_size=image_size, **kwargs)
    return images


def preprocess_images(images, image_size, **kwargs):
    import numpy as np
    preprocess = torchvision_preprocess_input(image_size, **kwargs)
    images = [preprocess(image) for image in images]
    images = np.concatenate(images)
    return images


def torchvision_preprocess_input(image_size, **kwargs):
    from torchvision import transforms
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        torchvision_preprocess(**kwargs),
    ])


def torchvision_preprocess(normalize_mean=(0.485, 0.456, 0.406), normalize_std=(0.229, 0.224, 0.225)):
    from torchvision import transforms
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=normalize_mean, std=normalize_std),
        lambda img: img.unsqueeze(0)
    ])

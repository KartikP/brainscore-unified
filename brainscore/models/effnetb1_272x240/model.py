import functools

from brainscore import CompositeSelector

BIBTEX = """@InProceedings{pmlr-v97-tan19a,
                title = 	 {{E}fficient{N}et: Rethinking Model Scaling for Convolutional Neural Networks},
                author =       {Tan, Mingxing and Le, Quoc},
                booktitle = 	 {Proceedings of the 36th International Conference on Machine Learning},
                pages = 	 {6105--6114},
                year = 	 {2019},
                editor = 	 {Chaudhuri, Kamalika and Salakhutdinov, Ruslan},
                volume = 	 {97},
                series = 	 {Proceedings of Machine Learning Research},
                month = 	 {09--15 Jun},
                publisher =    {PMLR},
                pdf = 	 {http://proceedings.mlr.press/v97/tan19a/tan19a.pdf},
                url = 	 {https://proceedings.mlr.press/v97/tan19a.html},
                abstract = 	 {Convolutional Neural Networks (ConvNets) are commonly developed at a fixed resource budget, and then scaled up for better accuracy if more resources are given. In this paper, we systematically study model scaling and identify that carefully balancing network depth, width, and resolution can lead to better performance. Based on this observation, we propose a new scaling method that uniformly scales all dimensions of depth/width/resolution using a simple yet highly effective compound coefficient. We demonstrate the effectiveness of this method on MobileNets and ResNet. To go even further, we use neural architecture search to design a new baseline network and scale it up to obtain a family of models, called EfficientNets, which achieve much better accuracy and efficiency than previous ConvNets. In particular, our EfficientNet-B7 achieves stateof-the-art 84.4% top-1 / 97.1% top-5 accuracy on ImageNet, while being 8.4x smaller and 6.1x faster on inference than the best existing ConvNet (Huang et al., 2018). Our EfficientNets also transfer well and achieve state-of-the-art accuracy on CIFAR-100 (91.7%), Flower (98.8%), and 3 other transfer learning datasets, with an order of magnitude fewer parameters.}
                }"""

image_resize = 272
image_crop = 240
norm_mean = [0.485, 0.456, 0.406]
norm_std = [0.229, 0.224, 0.225]

# The output of each of the 23 MBConv blocks (stages 0 to 6), first to last, and of the head
# convolution after its normalization and nonlinearity (bn2), the last stage before the pooling.
LAYERS = ([f'blocks.{stage}.{block}' for stage, depth in enumerate((2, 3, 3, 4, 4, 5, 2)) for block in range(depth)]
          + ['bn2'])

# The four regions as brainscore_vision committed them for this network, and cortex: every layer above.
REGION_LAYER_MAP = {
    'V1': 'blocks.4.0',
    'V2': 'blocks.3.0',
    'V4': 'blocks.3.0',
    'IT': 'blocks.5.0',
    'cortex': CompositeSelector(tuple((layer, None) for layer in LAYERS)),
}
# The last layer of the legacy layer list.
BEHAVIORAL_READOUT_LAYER = 'global_pool.pool'


def custom_image_preprocess(images, **kwargs):
    import numpy as np
    from albumentations import Compose, Normalize, Resize, CenterCrop
    from albumentations.pytorch import ToTensorV2

    transforms_val = Compose([
        Resize(image_resize, image_resize),
        CenterCrop(image_crop, image_crop),
        Normalize(mean=norm_mean, std=norm_std,),
        ToTensorV2()])

    images = [np.array(pillow_image) for pillow_image in images]
    images = [transforms_val(image=image)["image"] for image in images]
    images = np.stack(images)

    return images


def load_preprocess_images_custom(image_filepaths, preprocess_images=custom_image_preprocess, **kwargs):
    from brainscore_vision.model_helpers.activations.pytorch import load_images
    images = load_images(image_filepaths)
    images = preprocess_images(images, **kwargs)
    return images


def get_model():
    # The heavy packages are imported here: __init__.py imports this file, and a registration loads none.
    import ssl
    import timm
    from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper

    # No certificate check for this one download, as in the brainscore_vision plugin.
    checked = ssl._create_default_https_context
    ssl._create_default_https_context = ssl._create_unverified_context
    try:
        model = timm.create_model('tf_efficientnet_b1_ns', pretrained=True)
    finally:
        ssl._create_default_https_context = checked
    preprocessing = functools.partial(load_preprocess_images_custom,
                                      preprocess_images=custom_image_preprocess)
    # The extractor identifier of the brainscore_vision plugin, so that both share one activation store.
    wrapper = PytorchWrapper(identifier='my-model', model=model, preprocessing=preprocessing, batch_size=8)
    # Each layer has the same values recorded alone or with others: PytorchWrapper runs the network in eval
    # mode with no gradient on every call, and nothing in the network keeps a state between calls.
    wrapper.independent_layers = True
    wrapper.image_size = image_crop
    return wrapper

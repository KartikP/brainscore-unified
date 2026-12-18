import functools

from brainscore import CompositeSelector, rowwise

BIBTEX = """@inproceedings{mobilenetv22018,
                title={MobileNetV2: Inverted Residuals and Linear Bottlenecks},
                author={Mark Sandler and Andrew Howard and Menglong Zhu and Andrey Zhmoginov and Liang-Chieh Chen},
                booktitle={CVPR},
                year={2018}
                }"""

# The stem block, each of the 16 inverted-residual blocks, and the last 1x1 convolution before the pooling.
LAYERS = (['mobilenet_v2.conv_stem'] + [f'mobilenet_v2.layer.{i}' for i in range(16)] +
          ['mobilenet_v2.conv_1x1'])

# The four regions as brainscore_vision committed them for this network, and cortex: every layer above.
REGION_LAYER_MAP = {
    'V1': 'mobilenet_v2.layer.3',
    'V2': 'mobilenet_v2.layer.6',
    'V4': 'mobilenet_v2.layer.6',
    'IT': 'mobilenet_v2.layer.12',
    'cortex': CompositeSelector(tuple((layer, None) for layer in LAYERS)),
}
# The last layer of the brainscore_vision layer list.
BEHAVIORAL_READOUT_LAYER = 'classifier'


def get_model():
    # The heavy packages are imported here: __init__.py imports this file, and a registration loads none.
    import torch
    from torch import nn
    from transformers import MobileNetV2ForImageClassification
    from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper, load_preprocess_images

    class _DropBackgroundClass(nn.Module):
        def __init__(self, linear):
            super().__init__()
            # The weights of the linear module, with no child module: the layer 'logits' of the
            # extractor is the last module with no children, which must give the 1000 values too.
            self.weight, self.bias = linear.weight, linear.bias

        def forward(self, features):
            return nn.functional.linear(features, self.weight, self.bias)[:, 1:]

    # float32 named: transformers 5 loads the checkpoint dtype by default, 4.57 loads float32.
    model = MobileNetV2ForImageClassification.from_pretrained("Matthijs/mobilenet_v2_1.4_224",
                                                              dtype=torch.float32)
    # This network was trained with 1001 classes where index 0 is the background class: the classifier is put in
    # a module that drops that class, so the layers 'classifier' and 'logits' give the 1000 ImageNet classes.
    model.classifier = _DropBackgroundClass(model.classifier)
    preprocessing = rowwise(functools.partial(load_preprocess_images, image_size=224))
    wrapper = PytorchWrapper(identifier='mobilenet_v2_1_4_224', model=model, preprocessing=preprocessing,
                             batch_size=4)
    wrapper.independent_layers = True
    wrapper.image_size = 224
    return wrapper

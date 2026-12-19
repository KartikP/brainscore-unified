import functools

from brainscore import CompositeSelector, rowwise

BIBTEX = """"""

# The output of each residual block over the full depth (3, 4, 6, 3 blocks).
LAYERS = ([f'layer1.{i}' for i in range(3)] + [f'layer2.{i}' for i in range(4)] +
          [f'layer3.{i}' for i in range(6)] + [f'layer4.{i}' for i in range(3)])

# The four regions as brainscore_vision committed them for this network, and cortex: every layer above.
REGION_LAYER_MAP = {
    'V1': 'layer3.0.downsample.0',
    'V2': 'layer3.1',
    'V4': 'layer2',
    'IT': 'layer4.0.conv2',
    'cortex': CompositeSelector(tuple((layer, None) for layer in LAYERS)),
}
BEHAVIORAL_READOUT_LAYER = 'fc'


def get_model():
    # The heavy packages are imported here: __init__.py imports this file, and a registration loads none.
    import torch
    import torchvision.models
    from brainscore_core.supported_data_standards.brainio.s3 import load_weight_file
    from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper, load_preprocess_images

    model = torchvision.models.resnet50(weights=None)
    weights_path = load_weight_file(
        bucket="brainscore-storage", folder_name="brainscore-vision/models",
        relative_path="resnet_SIN_IN_FT_IN/"
                      "resnet50_finetune_60_epochs_lr_decay_after_30_start_resnet50_train_45_epochs_combined_IN_SF-ca06340c.pth.tar",
        version_id="null",
        sha1="f659302d3ee6efe0e9459331ea99fc65b6aa636b")
    checkpoint = torch.load(weights_path, map_location='cpu')
    # The checkpoint was saved from a DataParallel: the names start with 'module.'.
    model.load_state_dict({key.replace('module.', ''): value for key, value in checkpoint['state_dict'].items()})
    preprocessing = rowwise(functools.partial(load_preprocess_images, image_size=224))
    wrapper = PytorchWrapper(identifier='resnet_SIN_IN_FT_IN', model=model, preprocessing=preprocessing)
    wrapper.independent_layers = True
    wrapper.image_size = 224
    return wrapper

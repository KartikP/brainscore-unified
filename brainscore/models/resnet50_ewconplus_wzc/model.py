import functools

from brainscore import CompositeSelector

BIBTEX = """"""

# The output of each residual block over the full depth (3, 4, 6, 3 blocks).
LAYERS = ([f'layer1.{i}' for i in range(3)] + [f'layer2.{i}' for i in range(4)] +
          [f'layer3.{i}' for i in range(6)] + [f'layer4.{i}' for i in range(3)])

# The four regions as brainscore_vision committed them for this network, and cortex: every layer above.
REGION_LAYER_MAP = {
    'V1': 'layer1.0',
    'V2': 'layer3.1',
    'V4': 'layer3.0',
    'IT': 'layer4.0',
    'cortex': CompositeSelector(tuple((layer, None) for layer in LAYERS)),
}
BEHAVIORAL_READOUT_LAYER = 'avgpool'


def get_model():
    # The heavy packages are imported here: __init__.py imports this file, and a registration loads none.
    import torch
    import torchvision.models
    from brainscore_core.supported_data_standards.brainio.s3 import load_file
    from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper
    from .preprocessing import load_preprocess_images_change

    file_path = load_file(bucket="brainscore-storage", folder_name="brainscore-vision/models/user_672/",
                          relative_path="resnet50_ewcon+_wzc_checkpoint_89.pth",
                          version_id="6xLFmPsjMoi8do8RwEmslI4knz13UL_g")
    checkpoint = torch.load(str(file_path), map_location=lambda storage, loc: storage)
    state_dict = {key.replace('module.', '', 1): value for key, value in checkpoint["state_dict"].items()}
    model = torchvision.models.resnet50()
    model.load_state_dict(state_dict, strict=True)
    model.to(torch.device("cpu"))
    model.eval()
    preprocessing = functools.partial(load_preprocess_images_change, image_size=224)
    wrapper = PytorchWrapper(identifier='resnet50_ewconplus_wzc', model=model, preprocessing=preprocessing)
    # Each layer has the same values recorded alone or with others: PytorchWrapper runs the network in eval
    # mode with no gradient on every call, and nothing in the network keeps a state between calls.
    wrapper.independent_layers = True
    wrapper.image_size = 224
    return wrapper

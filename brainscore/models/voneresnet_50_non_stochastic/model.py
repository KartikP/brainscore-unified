import functools
from pathlib import Path

from brainscore import CompositeSelector, rowwise

BIBTEX = """@inproceedings{NEURIPS2020_98b17f06,
 author = {Dapello, Joel and Marques, Tiago and Schrimpf, Martin and Geiger, Franziska and Cox, David and DiCarlo, James J},
 booktitle = {Advances in Neural Information Processing Systems},
 editor = {H. Larochelle and M. Ranzato and R. Hadsell and M.F. Balcan and H. Lin},
 pages = {13073--13087},
 publisher = {Curran Associates, Inc.},
 title = {Simulating a Primary Visual Cortex at the Front of CNNs Improves Robustness to Image Perturbations},
 url = {https://proceedings.neurips.cc/paper_files/paper/2020/file/98b17f068d5d9b7668e19fb8ae470841-Paper.pdf},
 volume = {33},
 year = {2020}
}"""

# The VOne block (the first block) and the output of each residual block of the back end (3, 4, 6, 3 blocks).
LAYERS = (['vone_block'] + [f'model.layer1.{i}' for i in range(3)] + [f'model.layer2.{i}' for i in range(4)] +
          [f'model.layer3.{i}' for i in range(6)] + [f'model.layer4.{i}' for i in range(3)])

# The four regions as brainscore_vision committed them for this network, and cortex: every layer above.
REGION_LAYER_MAP = {
    'V1': 'vone_block',
    'V2': 'model.layer3.1',
    'V4': 'model.layer2.1',
    'IT': 'model.layer4.0',
    'cortex': CompositeSelector(tuple((layer, None) for layer in LAYERS)),
}
BEHAVIORAL_READOUT_LAYER = 'model.avgpool'


def _vonenet():
    """``VOneNet`` of the VOneNet package (GPL-3.0), which Brain-Score does not ship."""
    try:
        from vonenet.vonenet import VOneNet
    except ModuleNotFoundError as error:
        if error.name not in ('vonenet', 'vonenet.vonenet'):
            raise       # VOneNet is installed and one of its own packages is missing
        requirement = Path(__file__).with_name('requirements.txt').read_text().strip()
        raise ModuleNotFoundError(
            f'voneresnet-50-non_stochastic needs the VOneNet package (GPL-3.0), which Brain-Score does '
            f'not ship; install it with: pip install "{requirement}"', name='vonenet') from error
    return VOneNet


def _load_vonenet():
    VOneNet = _vonenet()
    import torch
    from torch.nn import Module
    from brainscore_core.supported_data_standards.brainio.s3 import load_weight_file

    class Wrapper(Module):
        def __init__(self, model):
            super(Wrapper, self).__init__()
            self.module = model

    weights_path = load_weight_file(bucket="brainscore-storage", folder_name="brainscore-vision/models",
                                    relative_path="voneresnet-50-non_stochastic/voneresnet50_ns_e70.pth.tar",
                                    version_id="null",
                                    sha1="c270528818d6d7fc67a6aec86919d47311ad6221")
    ckpt_data = torch.load(weights_path, map_location=torch.device('cpu'))
    flags = ckpt_data['flags']
    model = VOneNet(model_arch=flags['arch'].replace('_', '').lower(), stride=flags['stride'], k_exc=flags['k_exc'],
                    simple_channels=flags['simple_channels'], complex_channels=flags['complex_channels'],
                    noise_mode=flags['noise_mode'], noise_scale=flags['noise_scale'],
                    noise_level=flags['noise_level'])
    # The checkpoint was saved from a DataParallel: the names start with 'module.'.
    model = Wrapper(model)
    model.load_state_dict(ckpt_data['state_dict'])
    model = model.module
    model.to("cpu")
    return model


def get_model():
    # The heavy packages are imported here: __init__.py imports this file, and a registration loads none.
    from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper, load_preprocess_images

    model = _load_vonenet()
    preprocessing = rowwise(functools.partial(load_preprocess_images, image_size=224,
                                              normalize_mean=(0.5, 0.5, 0.5), normalize_std=(0.5, 0.5, 0.5)))
    wrapper = PytorchWrapper(identifier='voneresnet50_ns', model=model, preprocessing=preprocessing)
    wrapper.image_size = 224
    return wrapper

import functools

from brainscore import CompositeSelector

BIBTEX = """@ARTICLE {,
                author = {G. Cortelazzo and M. Balanza},
                journal = {IEEE Transactions on Pattern Analysis & Machine Intelligence},
                title = {Frequency Domain Analysis of Translations with Piecewise Cubic Trajectories},
                year = {1993},
                volume = {29},
                number = {04},
                issn = {1939-3539},
                pages = {411-416},
                doi = {10.1109/34.206960},
                publisher = {IEEE Computer Society},
                address = {Los Alamitos, CA, USA},
                month = {apr}
                }"""

_PATCH_SET_SHA1 = 'acc7316fcb0d1797486bb62753b71e158216a92a'

# Each unit of each stage over the full depth: 16 S1, 8 C1, 8 S2 and 8 C2 units (40; each runs once per image).
# An S2 unit is read at its child 'joined', which gives its list of maps as one tensor.
LAYERS = ([f's1_{size:02d}' for size in range(7, 38, 2)] + [f'c1_{size:02d}' for size in range(8, 23, 2)] +
          [f's2_{i}.joined' for i in range(8)] + [f'c2_{i}' for i in range(8)])

# The four regions as brainscore_vision committed them for this network, and cortex: every layer above.
REGION_LAYER_MAP = {
    'V1': 'c2_7',
    'V2': 'c2_3',
    'V4': 'c2_0',
    'IT': 'c2_2',
    'cortex': CompositeSelector(tuple((layer, None) for layer in LAYERS)),
}
# Limit: no part gives behavior:choice. The network has no classifier of its own, and its fitted readout gives
# only probabilities and ratings, so a choice task is not applicable. The _readout variant of a choice benchmark
# reads the model's layer for the region that the benchmark names.
# The brainscore_vision layer list is the last eight modules (c2_0 to c2_7); the readout takes the last one.
BEHAVIORAL_READOUT_LAYER = 'c2_7'


def get_model():
    # The heavy packages are imported here: __init__.py imports this file, and a registration loads none.
    from brainscore_core.supported_data_standards.brainio.fetch import verify_sha1
    from brainscore_core.supported_data_standards.brainio.s3 import load_weight_file
    from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper, load_preprocess_images
    from .helpers.joined import HMAXJoinedS2

    weights_path = load_weight_file(bucket="brainscore-storage", folder_name="brainscore-vision/models",
                                    relative_path="hmax/universal_patch_set.mat",
                                    version_id="null",
                                    sha1=_PATCH_SET_SHA1)
    verify_sha1(weights_path, _PATCH_SET_SHA1)
    model = HMAXJoinedS2(str(weights_path))
    preprocessing = functools.partial(load_preprocess_images, image_size=224)
    wrapper = PytorchWrapper(identifier='hmax', model=model, preprocessing=preprocessing)
    # Each layer has the same values recorded alone or with others: PytorchWrapper runs the network in eval
    # mode with no gradient on every call, and nothing in the network keeps a state between calls.
    wrapper.independent_layers = True
    wrapper.image_size = 224
    return wrapper

from collections import OrderedDict

from brainscore import CompositeSelector

BIBTEX = """"""

# No network: the one layer is the picture itself (the count rule of 8 to 40 layers does not apply).
LAYERS = ['pixels']

# The four regions as brainscore_vision committed them, and cortex: the one layer.
REGION_LAYER_MAP = {
    'V1': 'pixels',
    'V2': 'pixels',
    'V4': 'pixels',
    'IT': 'pixels',
    'cortex': CompositeSelector(tuple((layer, None) for layer in LAYERS)),
}
# Limit: the network has no ImageNet classifier, so a choice without fitting stimuli (an ImageNet label task) is
# not applicable.
BEHAVIORAL_READOUT_LAYER = 'pixels'


class PixelModel:
    def __init__(self):
        from brainscore_vision.model_helpers.activations.core import ActivationsExtractorHelper
        self._extractor = ActivationsExtractorHelper(identifier='pixels', preprocessing=None,
                                                     get_activations=self._pixels_from_paths)
        self._extractor.insert_attrs(self)

    @property
    def identifier(self):
        return self._extractor.identifier

    @identifier.setter
    def identifier(self, value):
        self._extractor.identifier = value

    def __call__(self, *args, **kwargs):  # cannot assign __call__ as attribute due to Python convention
        return self._extractor(*args, **kwargs)

    def _pixels_from_paths(self, paths, layer_names):
        import numpy as np
        np.testing.assert_array_equal(layer_names, ['pixels'])
        pixels = [self._parse_image(path) for path in paths]
        return OrderedDict([('pixels', np.array(pixels))])

    def _parse_image(self, path):
        import numpy as np
        from PIL import Image
        image = Image.open(path)
        image = image.convert('RGB')  # make sure everything is in RGB and not grayscale L
        image = image.resize((256, 256))  # resize all images to same size
        return np.array(image)


def get_model():
    return PixelModel()

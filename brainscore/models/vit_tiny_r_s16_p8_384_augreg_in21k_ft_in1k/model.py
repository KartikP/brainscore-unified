from brainscore import CompositeSelector

BIBTEX = """"""

# The output of each of the 12 transformer blocks (the convolution stem before them is one patch embedding).
LAYERS = [f'blocks.{block}' for block in range(12)]

# The four regions as brainscore_vision committed them for this network, and cortex: every layer above.
REGION_LAYER_MAP = {
    'V1': 'blocks.1',
    'V2': 'blocks.3',
    'V4': 'blocks.1',
    'IT': 'blocks.5',
    'cortex': CompositeSelector(tuple((layer, None) for layer in LAYERS)),
}
BEHAVIORAL_READOUT_LAYER = 'fc_norm'


def get_model():
    from brainscore.models._shared import build_timm_wrapper
    return build_timm_wrapper('vit_tiny_r_s16_p8_384:augreg_in21k_ft_in1k', 'vit_tiny_r_s16_p8_384.augreg_in21k_ft_in1k')

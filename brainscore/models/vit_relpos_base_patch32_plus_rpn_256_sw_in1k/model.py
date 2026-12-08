from brainscore import CompositeSelector

BIBTEX = """"""

# The output of each of the 12 transformer blocks.
LAYERS = [
    'blocks.0',
    'blocks.1',
    'blocks.2',
    'blocks.3',
    'blocks.4',
    'blocks.5',
    'blocks.6',
    'blocks.7',
    'blocks.8',
    'blocks.9',
    'blocks.10',
    'blocks.11',
]

# The four regions as brainscore_vision committed them for this network, and cortex: every layer above.
REGION_LAYER_MAP = {
    'V1': 'blocks.3.norm1',
    'V2': 'blocks.6.norm1',
    'V4': 'blocks.3.norm1',
    'IT': 'blocks.8.norm1',
    'cortex': CompositeSelector(tuple((layer, None) for layer in LAYERS)),
}
BEHAVIORAL_READOUT_LAYER = 'fc_norm'


def get_model():
    from brainscore.models._shared import build_timm_wrapper
    return build_timm_wrapper('vit_relpos_base_patch32_plus_rpn_256:sw_in1k', 'vit_relpos_base_patch32_plus_rpn_256.sw_in1k')

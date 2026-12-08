from brainscore import CompositeSelector

BIBTEX = """"""

# The output of each of the 24 transformer blocks.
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
    'blocks.12',
    'blocks.13',
    'blocks.14',
    'blocks.15',
    'blocks.16',
    'blocks.17',
    'blocks.18',
    'blocks.19',
    'blocks.20',
    'blocks.21',
    'blocks.22',
    'blocks.23',
]

# The four regions as brainscore_vision committed them for this network, and cortex: every layer above.
REGION_LAYER_MAP = {
    'V1': 'blocks.6',
    'V2': 'blocks.7.attn',
    'V4': 'blocks.6.attn',
    'IT': 'blocks.10.attn',
    'cortex': CompositeSelector(tuple((layer, None) for layer in LAYERS)),
}
BEHAVIORAL_READOUT_LAYER = 'fc_norm'


def get_model():
    from brainscore.models._shared import build_timm_wrapper
    return build_timm_wrapper('vit_large_patch14_clip_224:openai_ft_in1k', 'vit_large_patch14_clip_224.openai_ft_in1k')

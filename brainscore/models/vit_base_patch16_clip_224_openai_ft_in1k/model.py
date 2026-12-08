from brainscore import CompositeSelector

BIBTEX = """"""

# The output of each of the 12 transformer blocks.
LAYERS = [f'blocks.{block}' for block in range(12)]

# The four regions as brainscore_vision committed them for this network, and cortex: every layer above.
REGION_LAYER_MAP = {
    'V1': 'blocks.2.attn',
    'V2': 'blocks.8.norm2',
    'V4': 'blocks.3.attn.qkv',
    'IT': 'blocks.6.attn',
    'cortex': CompositeSelector(tuple((layer, None) for layer in LAYERS)),
}
BEHAVIORAL_READOUT_LAYER = 'fc_norm'


def get_model():
    from brainscore.models._shared import build_timm_wrapper
    return build_timm_wrapper('vit_base_patch16_clip_224:openai_ft_in1k', 'vit_base_patch16_clip_224.openai_ft_in1k')

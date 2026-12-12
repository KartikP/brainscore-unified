from brainscore import CompositeSelector

BIBTEX = """"""

# The MLP hidden layer of each transformer block (``mlp.act``: the output of the activation of the block's
# feed-forward part; owner, 2026-12-08).
LAYERS = [f'blocks.{block}.mlp.act' for block in range(12)]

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
    from brainscore.models._timm import timm_extractor
    return timm_extractor('vit_base_patch16_clip_224.openai_ft_in1k', 'vit_base_patch16_clip_224:openai_ft_in1k')

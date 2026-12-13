from brainscore import CompositeSelector

BIBTEX = """"""

# The MLP hidden layer of each transformer block (``mlp.act``: the output of the activation of the block's
# feed-forward part; owner, 2026-12-08).
LAYERS = [
    'blocks.0.mlp.act',
    'blocks.1.mlp.act',
    'blocks.2.mlp.act',
    'blocks.3.mlp.act',
    'blocks.4.mlp.act',
    'blocks.5.mlp.act',
    'blocks.6.mlp.act',
    'blocks.7.mlp.act',
    'blocks.8.mlp.act',
    'blocks.9.mlp.act',
    'blocks.10.mlp.act',
    'blocks.11.mlp.act',
    'blocks.12.mlp.act',
    'blocks.13.mlp.act',
    'blocks.14.mlp.act',
    'blocks.15.mlp.act',
    'blocks.16.mlp.act',
    'blocks.17.mlp.act',
    'blocks.18.mlp.act',
    'blocks.19.mlp.act',
    'blocks.20.mlp.act',
    'blocks.21.mlp.act',
    'blocks.22.mlp.act',
    'blocks.23.mlp.act',
    'blocks.24.mlp.act',
    'blocks.25.mlp.act',
    'blocks.26.mlp.act',
    'blocks.27.mlp.act',
    'blocks.28.mlp.act',
    'blocks.29.mlp.act',
    'blocks.30.mlp.act',
    'blocks.31.mlp.act',
]

# The four regions as brainscore_vision committed them for this network, and cortex: every layer above.
REGION_LAYER_MAP = {
    'V1': 'blocks.7.attn.qkv',
    'V2': 'blocks.7.attn',
    'V4': 'blocks.6.attn.qkv',
    'IT': 'blocks.11.attn',
    'cortex': CompositeSelector(tuple((layer, None) for layer in LAYERS)),
}
BEHAVIORAL_READOUT_LAYER = 'fc_norm'


def get_model():
    from brainscore.models._timm import timm_extractor
    return timm_extractor('vit_huge_patch14_clip_224.laion2b_ft_in12k_in1k', 'vit_huge_patch14_clip_224:laion2b_ft_in12k_in1k')

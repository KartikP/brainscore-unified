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
    from brainscore.models._timm import timm_extractor
    return timm_extractor('vit_relpos_base_patch32_plus_rpn_256.sw_in1k', 'vit_relpos_base_patch32_plus_rpn_256:sw_in1k')

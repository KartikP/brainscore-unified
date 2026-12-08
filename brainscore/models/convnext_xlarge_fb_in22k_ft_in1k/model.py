from brainscore import CompositeSelector

BIBTEX = """"""

# The output of each of the 36 ConvNeXt blocks of the four stages (depths 3, 3, 27, 3), first to last.
LAYERS = [f'stages.{stage}.blocks.{block}' for stage, depth in enumerate((3, 3, 27, 3)) for block in range(depth)]

# The four regions as brainscore_vision committed them for this network, and cortex: every layer above.
REGION_LAYER_MAP = {
    'V1': 'stages.2.blocks.2.mlp.act',
    'V2': 'stages.2.blocks.15.norm',
    'V4': 'stages.2.blocks.0.conv_dw',
    'IT': 'stages.2.blocks.1.conv_dw',
    'cortex': CompositeSelector(tuple((layer, None) for layer in LAYERS)),
}
BEHAVIORAL_READOUT_LAYER = 'head.pre_logits'


def get_model():
    from brainscore.models._shared import build_timm_wrapper
    return build_timm_wrapper('convnext_xlarge:fb_in22k_ft_in1k', 'convnext_xlarge.fb_in22k_ft_in1k')

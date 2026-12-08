from brainscore import CompositeSelector

BIBTEX = """"""

# The output of each of the 24 Swin blocks of the four stages (depths 2, 2, 18, 2), first to last.
LAYERS = [f'layers.{stage}.blocks.{block}' for stage, depth in enumerate((2, 2, 18, 2)) for block in range(depth)]

# The four regions as brainscore_vision committed them for this network, and cortex: every layer above.
REGION_LAYER_MAP = {
    'V1': 'layers.2.downsample.reduction',
    'V2': 'layers.2.blocks.6',
    'V4': 'layers.2.downsample.reduction',
    'IT': 'layers.3.blocks.0.norm2',
    'cortex': CompositeSelector(tuple((layer, None) for layer in LAYERS)),
}
BEHAVIORAL_READOUT_LAYER = 'head.global_pool'


def get_model():
    from brainscore.models._shared import build_timm_wrapper
    return build_timm_wrapper('swin_small_patch4_window7_224:ms_in22k_ft_in1k', 'swin_small_patch4_window7_224.ms_in22k_ft_in1k')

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
]

# The four regions as brainscore_vision committed them for this network, and cortex: every layer above.
REGION_LAYER_MAP = {
    'V1': 'blocks.4.norm1',
    'V2': 'blocks.9.norm1',
    'V4': 'blocks.9.norm1',
    'IT': 'blocks.20.norm2',
    'cortex': CompositeSelector(tuple((layer, None) for layer in LAYERS)),
}
BEHAVIORAL_READOUT_LAYER = 'fc_norm'


def get_model():
    # The heavy packages are imported here: __init__.py imports this file, and a registration loads none.
    import timm
    from brainscore.models._scaling import scaling_extractor

    # As the legacy plugin scaling_models: no pretrained weights, then the checkpoint of the scaling study.
    return scaling_extractor(
        'deit_large_imagenet_full_seed-0',
        lambda: timm.create_model('deit3_large_patch16_224', pretrained=False, num_classes=1000),
        'https://epfl-neuroailab-scalinglaws.s3.eu-north-1.amazonaws.com/checkpoints/deit_large_imagenet_full_seed-0/ep300.pt',
        'deit_large_imagenet_full_seed-0_ep300.pt',
        state_key='model_ema_state_dict')

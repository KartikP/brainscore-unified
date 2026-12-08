from brainscore import CompositeSelector
from brainscore.models.vit_large_patch14_clip_224_openai_ft_in1k.model import BEHAVIORAL_READOUT_LAYER, REGION_LAYER_MAP
from brainscore.models.vit_large_patch14_clip_224_openai_ft_in1k.model import get_model as get_base_model

# Two variants of vit_large_patch14_clip_224:openai_ft_in1k that differ from it only in the cortex layers. The base
# model gives cortex the output of each of its 24 blocks (the residual stream). Per image: 257 tokens (256 patches and
# the class token).
# The MLP output of each block, before it joins the residual stream (timm Mlp; ls2 and drop_path2 are identities):
# 257 x 1,024 = 263,168 units a layer.
OUTPUT_LAYERS = [f'blocks.{i}.mlp.fc2' for i in range(24)]
# The MLP hidden layer of each block, after the GELU (the timm module mlp.act): 257 x 4,096 = 1,052,672 units a layer.
HIDDEN_LAYERS = [f'blocks.{i}.mlp.act' for i in range(24)]


def region_layer_map(layers) -> dict:
    """The four regions of the base model, and cortex: every layer of ``layers``."""
    return {**REGION_LAYER_MAP, 'cortex': CompositeSelector(tuple((layer, None) for layer in layers))}


def get_model(identifier: str):
    """The base plugin's extractor (weights and preprocessing) under ``identifier``."""
    wrapper = get_base_model()
    wrapper.identifier = identifier
    return wrapper

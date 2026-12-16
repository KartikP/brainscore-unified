"""The BLIP-2 load names eager attention for its Q-Former: transformers 5 gives the Q-Former sdpa by default,
transformers 4.57 has eager attention only. A tiny network built from a config: no weights are downloaded."""
import pytest
import torch
import transformers

pytestmark = pytest.mark.unit


def _tiny_blip2():
    config = transformers.Blip2Config(
        vision_config=dict(hidden_size=8, intermediate_size=16, num_hidden_layers=1, num_attention_heads=2,
                           image_size=8, patch_size=4),
        qformer_config=dict(hidden_size=8, intermediate_size=16, num_hidden_layers=2, num_attention_heads=2,
                            encoder_hidden_size=8, vocab_size=30),
        text_config=dict(model_type='opt', vocab_size=40, hidden_size=8, ffn_dim=16, num_hidden_layers=1,
                         num_attention_heads=2, word_embed_proj_dim=8, max_position_embeddings=32),
        num_query_tokens=2)
    torch.manual_seed(0)
    return transformers.Blip2ForConditionalGeneration(config).eval()


def _outputs(network):
    generator = torch.Generator().manual_seed(1)
    pixels = torch.rand(2, 3, 8, 8, generator=generator)
    with torch.no_grad():
        vision = network.vision_model(pixel_values=pixels).last_hidden_state
        queries = network.qformer(query_embeds=network.query_tokens.expand(2, -1, -1),
                                  encoder_hidden_states=vision).last_hidden_state
    return vision, queries


def test_the_load_names_eager_attention_for_the_q_former(monkeypatch):
    from brainscore.models.blip2_opt_2_7b import model as blip2
    network = _tiny_blip2()
    before = _outputs(network)
    vision_attention = network.vision_model.config._attn_implementation
    monkeypatch.setattr('brainscore.model_helpers.downloads.hf_preflight', lambda *args, **kwargs: {})
    monkeypatch.setattr(blip2.Blip2ForConditionalGeneration, 'from_pretrained', lambda *args, **kwargs: network)
    monkeypatch.setattr(blip2.AutoProcessor, 'from_pretrained', lambda *args, **kwargs: object())
    monkeypatch.setattr(blip2, 'pin_image_processor', lambda processor, *args, **kwargs: processor)
    loaded, _ = blip2.load_blip2('blip2-opt-2.7b')
    assert loaded is network
    assert network.qformer.config._attn_implementation == 'eager'
    assert network.vision_model.config._attn_implementation == vision_attention     # the vision part keeps its own
    if int(transformers.__version__.split('.')[0]) < 5:     # 4.57: the setting changes no value
        after = _outputs(network)
        assert all(torch.equal(a, b) for a, b in zip(before, after))

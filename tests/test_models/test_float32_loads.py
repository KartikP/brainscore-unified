"""The model loads name ``dtype=torch.float32``: transformers 5 loads the dtype of the checkpoint by default
(``dtype='auto'``), transformers 4.57 loads float32. What the loads need holds on both releases: a checkpoint
stored in float16 gives float32 weights with the stored values."""
import pytest
import torch
import transformers

pytestmark = pytest.mark.unit


def test_a_named_float32_load_of_a_float16_checkpoint_gives_its_values_in_float32(tmp_path):
    config = transformers.GPT2Config(vocab_size=11, n_positions=8, n_embd=8, n_layer=1, n_head=2)
    torch.manual_seed(0)
    stored = transformers.GPT2LMHeadModel(config).to(torch.float16)
    stored.save_pretrained(tmp_path)
    model = transformers.GPT2LMHeadModel.from_pretrained(tmp_path, dtype=torch.float32)
    assert {parameter.dtype for parameter in model.parameters()} == {torch.float32}
    loaded, expected = model.state_dict(), stored.state_dict()
    assert loaded.keys() == expected.keys()
    for key, value in expected.items():
        assert torch.equal(loaded[key], value.float()), key

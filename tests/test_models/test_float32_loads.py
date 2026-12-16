"""The model loads name ``dtype=torch.float32``: transformers 5 loads the dtype of the checkpoint by default
(``dtype='auto'``), transformers 4.57 loads float32. A tiny checkpoint saved in float16 shows both."""
import pytest
import torch
import transformers

pytestmark = pytest.mark.unit


@pytest.fixture
def float16_checkpoint(tmp_path):
    config = transformers.GPT2Config(vocab_size=11, n_positions=8, n_embd=8, n_layer=1, n_head=2)
    torch.manual_seed(0)
    transformers.GPT2LMHeadModel(config).to(torch.float16).save_pretrained(tmp_path)
    return tmp_path


def test_a_named_float32_load_gives_float32_weights(float16_checkpoint):
    model = transformers.GPT2LMHeadModel.from_pretrained(float16_checkpoint, dtype=torch.float32)
    assert {parameter.dtype for parameter in model.parameters()} == {torch.float32}


def test_a_named_float32_load_equals_the_default_load_of_transformers_4(float16_checkpoint):
    if int(transformers.__version__.split('.')[0]) >= 5:
        pytest.skip('the default load gives float32 on transformers 4 only')
    named = transformers.GPT2LMHeadModel.from_pretrained(float16_checkpoint, dtype=torch.float32)
    default = transformers.GPT2LMHeadModel.from_pretrained(float16_checkpoint)
    assert named.config.dtype == default.config.dtype == torch.float32
    assert named.state_dict().keys() == default.state_dict().keys()
    assert all(torch.equal(named.state_dict()[key], value) for key, value in default.state_dict().items())

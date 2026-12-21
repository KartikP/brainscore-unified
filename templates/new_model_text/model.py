"""TODO: one-line description of the model and what it can be scored on.

A model that takes text. It is ONE BrainScoreModel construction; the optional parts are those of the image template
(``answer``, ``reply``, ``policy``, ``intervention``: docs/class_map.md).

**This file runs as-is.** It registers a small network with random weights, so the whole path works offline. Swap in
your real backbone a piece at a time and keep the tests green. The random weights are scaffolding, not a scientific
claim: a real registration loads pretrained weights here.
"""
from brainscore import BrainScoreModel

IDENTIFIER = 'your-model'


def tokenize(texts, max_length, padding=True, truncation=True, return_tensors='pt', **_):
    """TODO: delete this stand-in and give TextWrapper your Hugging Face tokenizer. Characters as token ids; a text
    longer than ``max_length`` keeps its newest characters."""
    import torch
    ids = [[ord(character) % 128 for character in text][-max_length:] for text in texts]
    width = max(map(len, ids))
    return {'input_ids': torch.tensor([row + [0] * (width - len(row)) for row in ids]),
            'attention_mask': torch.tensor([[1] * len(row) + [0] * (width - len(row)) for row in ids])}


def get_model() -> BrainScoreModel:
    # Heavy imports stay inside get_model: __init__.py imports this file, and a registration loads none.
    import torch.nn as nn
    from brainscore.model_helpers.text_wrapper import TextWrapper

    class Backbone(nn.Module):
        """TODO: your network, for example transformers.AutoModelForCausalLM.from_pretrained('<model>').eval()."""

        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(128, 16)
            self.encoder = nn.Linear(16, 16)       # <- recorded below

        def forward(self, input_ids, attention_mask=None):
            return self.encoder(self.embed(input_ids))

    backbone = Backbone().eval()
    text_extractor = TextWrapper(
        model=backbone, tokenizer=tokenize, identifier=IDENTIFIER,
        layer_aggregation='last',      # one vector for each text: 'last' token, or 'mean' over the tokens
        max_length=512)                # TODO: remove it when your tokenizer or network states its own window

    return BrainScoreModel(
        identifier=IDENTIFIER,
        model=backbone,
        region_layer_map={'language_system': 'encoder'},   # brain region -> layer to record. TODO: yours.
        extractor={'text': text_extractor},
    )

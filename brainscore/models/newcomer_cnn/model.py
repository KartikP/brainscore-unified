"""Exercise model: a tiny image network with fixed random weights (no scientific claim)."""
import torch
import torch.nn as nn

from brainscore import BrainScoreModel
from brainscore_vision.model_helpers.activations.pytorch import (
    PytorchWrapper, load_preprocess_images)

IDENTIFIER = 'newcomer-cnn'


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 6, 3)
        self.conv2 = nn.Conv2d(6, 8, 3)
        self.head = nn.Sequential(nn.ReLU(), nn.AdaptiveAvgPool2d(2), nn.Flatten(), nn.Linear(32, 8))

    def forward(self, x):
        return self.head(self.conv2(torch.relu(self.conv1(x))))


def build_net() -> nn.Module:
    torch.manual_seed(0)
    return Net().eval()


def get_model() -> BrainScoreModel:
    net = build_net()
    vision = PytorchWrapper(identifier=IDENTIFIER, model=net,
                            preprocessing=lambda paths: load_preprocess_images(paths, image_size=16))
    return BrainScoreModel(
        identifier=IDENTIFIER, model=net, extractor={'vision': vision},
        region_layer_map={'V1': 'conv1', 'IT': 'conv2'},
        behavioral_readout_layer='conv2',
        capability_config={'behavior-sessions': {'behavior:choice': ('readout', 'argmax')}})


IDENTIFIER_TEXT = 'newcomer-cnn-text'


class Tokenizer:
    """Characters to numbers; the form a TextWrapper tokenizer takes is a guess here."""

    def __call__(self, texts, return_tensors='pt', padding=True, **kwargs):
        ids = [[ord(c) % 50 for c in text] for text in texts]
        width = max(map(len, ids))
        return {'input_ids': torch.tensor([row + [0] * (width - len(row)) for row in ids])}


class TextNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(50, 8)
        self.fc = nn.Linear(8, 8)

    def forward(self, input_ids):
        return self.fc(self.emb(input_ids))


def get_model_with_text() -> BrainScoreModel:
    from brainscore.model_helpers.text_wrapper import TextWrapper
    from brainscore import LayerSelector
    net, text_net = build_net(), TextNet().eval()
    vision = PytorchWrapper(identifier=IDENTIFIER_TEXT, model=net,
                            preprocessing=lambda paths: load_preprocess_images(paths, image_size=16))
    text = TextWrapper(identifier=IDENTIFIER_TEXT + '-text', model=text_net, tokenizer=Tokenizer())
    return BrainScoreModel(
        identifier=IDENTIFIER_TEXT, model=net, extractor={'vision': vision, 'text': text},
        region_layer_map={'V1': LayerSelector(name='conv1', modality='vision'),
                          'IT': LayerSelector(name='conv2', modality='vision'),
                          'language': LayerSelector(name='fc', modality='text')},
        behavioral_readout_layer='conv2',
        capability_config={'behavior-sessions': {'behavior:choice': ('readout', 'argmax')}})

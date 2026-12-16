"""The 2-AFC tool's model choosers take their device from ``select_device`` (CUDA, else MPS, else CPU), as the
rest of the library does. No model weights: the loaders and the processor are stand-ins that record where the
model and its inputs go. On CUDA the load is as before: float16 with ``device_map='cuda'``."""
import sys
import types

import pytest
import torch

from brainscore.tools.rajalingham2018_2afc import score_2afc, sequential


class Inputs(dict):
    def __init__(self, **values):
        super().__init__(**values)
        self.devices = []

    def to(self, device):
        self.devices.append(device)
        return self


class Processor:
    made = []

    def __init__(self):
        self.inputs = []

    @classmethod
    def from_pretrained(cls, model_id, **kwargs):
        cls.made.append(cls())
        return cls.made[-1]

    def __call__(self, **kwargs):
        self.inputs.append(Inputs(pixel_values=torch.zeros(1, 3, 2, 2)))
        return self.inputs[-1]


class Model:
    loads, made = [], []

    def __init__(self):
        self.devices = []

    @classmethod
    def from_pretrained(cls, model_id, **kwargs):
        cls.loads.append(kwargs)
        cls.made.append(cls())
        return cls.made[-1]

    def to(self, device):
        self.devices.append(device)
        return self

    def eval(self):
        return self

    def vision_model(self, pixel_values):
        return types.SimpleNamespace(pooler_output=torch.ones(1, 4))

    def visual_projection(self, pooled):
        return pooled


@pytest.fixture
def stand_ins(monkeypatch):
    """The device that ``select_device`` gives; the stand-ins record what the tool does with it."""
    Model.loads, Model.made, Processor.made = [], [], []
    asked = []

    def stand_in(name):
        def select_device(device=None):
            asked.append(device)
            return torch.device(name)
        return select_device

    # A stand-in for the whole package, so no real loader can run (and nothing is fetched).
    monkeypatch.setitem(sys.modules, 'transformers', types.SimpleNamespace(
        Qwen2_5_VLForConditionalGeneration=Model, CLIPModel=Model, AutoProcessor=Processor, CLIPProcessor=Processor))
    for module in (score_2afc, sequential):
        monkeypatch.setattr(module, 'pin_image_processor', lambda processor, model_id: processor)

    def use(name):
        for module in (score_2afc, sequential):
            monkeypatch.setattr(module, 'select_device', stand_in(name))
        return asked
    return use


@pytest.mark.parametrize('device, dtype', [('cuda', torch.float16), ('mps', torch.float32),
                                           ('cpu', torch.float32)])
@pytest.mark.parametrize('build', [lambda: score_2afc.build_generation_chooser('stand-in'),
                                   lambda: sequential.build_sequential_generation_chooser('stand-in')],
                         ids=['generation', 'sequential'])
def test_a_generation_chooser_loads_on_the_selected_device(stand_ins, build, device, dtype):
    asked = stand_ins(device)
    build()
    assert asked == [None]                     # the library's own choice, no device stated
    assert Model.loads == [{'torch_dtype': dtype, 'device_map': device}]


@pytest.mark.parametrize('device', ['cuda', 'mps', 'cpu'])
def test_the_similarity_chooser_puts_the_model_and_its_inputs_on_the_selected_device(stand_ins, tmp_path, device):
    from PIL import Image
    asked = stand_ins(device)
    for name in ('sample', 'left', 'right'):
        Image.new('RGB', (4, 4)).save(tmp_path / f'{name}.png')
    choose, _ = score_2afc.build_similarity_chooser(None)
    answer = choose({name + '_path': str(tmp_path / f'{name}.png') for name in ('sample', 'left', 'right')})
    assert asked == [None] and answer == 'LEFT'
    assert Model.loads == [{'dtype': torch.float32}] and [model.devices for model in Model.made] == [[device]]
    inputs = [item for processor in Processor.made for item in processor.inputs]
    assert len(inputs) == 3 and all(item.devices == [device] for item in inputs)

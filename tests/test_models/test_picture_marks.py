"""The picture preprocessing of the unified models carries ``rowwise``; the picture loop of vision then prepares the
batches ahead with the values of the present loop bit for bit."""
import ast
import functools
import importlib.util
import threading
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from brainscore import rowwise
from brainscore.models._hf_image import hf_image_preprocessing

MODELS = Path(__file__).resolve().parents[2] / 'brainscore' / 'models'
# The picture loop that reads the mark is in this vision module (with it, vision has the loop that prepares ahead).
AHEAD_IN_VISION = importlib.util.find_spec('brainscore_vision.model_helpers.activations._ahead') is not None


def _carries(function) -> bool:
    return any(value is function for value in vars(function).values())


class Processor:
    """A picture processor: each picture as a float32 ``(3, 8, 8)`` array; keeps the thread of each call."""

    def __init__(self):
        self.threads = []

    def __call__(self, images=None, return_tensors='pt'):
        import torch
        self.threads.append(threading.get_ident())
        pixels = [np.asarray(image.resize((8, 8)), dtype=np.float32).transpose(2, 0, 1) / 255 for image in images]
        return {'pixel_values': torch.from_numpy(np.stack(pixels))}


@pytest.fixture
def pictures(tmp_path):
    draw, paths = np.random.default_rng(0), []
    for index in range(9):                                   # 3 batches of 4; the last is padded
        paths.append(str(tmp_path / f'picture-{index}.png'))
        Image.fromarray(draw.integers(0, 255, (10, 12, 3), dtype=np.uint8)).save(paths[-1])
    return paths


def test_the_hf_picture_loader_is_marked_with_the_key_of_the_unmarked_loader():
    from brainscore_core.extraction_cache import fingerprint
    processor = Processor()
    marked = hf_image_preprocessing(processor)
    unmarked = functools.partial(marked.func, *marked.args, **marked.keywords)
    assert _carries(marked) and not _carries(unmarked)
    assert fingerprint(marked) == fingerprint(unmarked)


@pytest.mark.parametrize('kind', [str, Path], ids=['text paths', 'Path objects'])
def test_a_marked_picture_loader_gives_the_values_of_the_present_loop(pictures, monkeypatch, kind):
    """Also with ``pathlib.Path`` objects in the first batch of the first use: the probe compares only what the
    loader returns."""
    import torch
    from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper
    monkeypatch.setenv('RESULTCACHING_DISABLE', '1')
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3 * 8 * 8, 16), torch.nn.ReLU())
    values, processors = {}, {}
    for marked in (False, True):
        processors[marked] = Processor()
        preprocessing = hf_image_preprocessing(processors[marked])
        if not marked:
            preprocessing = functools.partial(preprocessing.func, *preprocessing.args, **preprocessing.keywords)
        wrapper = PytorchWrapper(model, preprocessing, identifier=False, batch_size=4, device='cpu')
        values[marked] = wrapper([kind(path) for path in pictures], layers=['1', '2']).values
    assert values[True].tobytes() == values[False].tobytes()
    assert set(processors[False].threads) == {threading.get_ident()}
    if AHEAD_IN_VISION:      # batch 1 in this thread and in a worker, then batches 2 and 3 in workers
        assert len(processors[True].threads) == 4
        assert sum(thread != threading.get_ident() for thread in processors[True].threads) == 3


def _unmarked_preprocessing(path):
    """The places in ``path`` where a picture preprocessing is built without the mark: an assignment to
    ``preprocessing``, or a ``preprocessing=`` argument, whose value is a call of ``partial`` not inside ``rowwise``."""
    found = []
    for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
        values = []
        if isinstance(node, ast.Assign) and any(getattr(target, 'id', None) == 'preprocessing' for target in node.targets):
            values.append(node.value)
        if isinstance(node, ast.Call):
            values += [keyword.value for keyword in node.keywords if keyword.arg == 'preprocessing']
        for value in values:
            name = getattr(getattr(value, 'func', None), 'attr', None) or getattr(getattr(value, 'func', None), 'id', None)
            if name == 'partial':
                found.append(f'{path.relative_to(MODELS)}:{value.lineno}')
    return found


def test_each_picture_preprocessing_of_a_unified_model_carries_the_mark():
    unmarked = [place for path in sorted(MODELS.rglob('*.py')) if 'test' not in path.name
                for place in _unmarked_preprocessing(path)]
    assert unmarked == []

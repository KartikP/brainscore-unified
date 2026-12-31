"""Guard: what each caching wrapper extracts from a tiny network is pinned per ``_VERSION``.

``docs/reference/caching.md`` says what the activation cache key holds.

The activation cache key of a wrapper names the ``_VERSION`` of its class, not its
source text. So a change that moves extracted values must raise ``_VERSION`` by
hand, or the cache serves old activations. This test holds, for each wrapper and
its current ``_VERSION``, a digest of the assembly it extracts from a tiny seeded
CPU network (values, dtype, dims, every coordinate). A change of values without a
raise of ``_VERSION`` fails here.

The networks use weights that are multiples of 1/8 and integer inputs, so every
sum is exact in float32 and the digest does not depend on the order of a sum
(machine, BLAS). Paths are relative to a temporary folder, so path coordinates
are the same on every machine.

To record the digests after a raise of ``_VERSION``, or of a new case, run this
file with ``BRAINSCORE_WRAPPER_GUARD_UPDATE=1``. A digest that changed under an
unchanged ``_VERSION`` is refused in that mode too.

The reference also holds the syntax digest of the file of each versioned class
(as core keys a file: comments, docstrings and format do not count). When
the code changes, a test fails until the cases are run again and the digest is
recorded, so each edit of a versioned class is checked against its cases. A
scan fails when a class of the package states ``_VERSION`` with no case here.

The classes of vision (``ActivationsExtractorHelper``, ``PytorchWrapper``,
``LayerPCA``) and ``OneLayerPCA`` state no ``_VERSION``: the key holds the
syntax of their files, so an edit there is a new key. Their cases pin values
too, because existing scores must not move. The two PCA cases compare the
values of the reduced layer (``conv``) with a tolerance of 1e-3: the fit is a
float32 library SVD, and its rounding depends on the CPU kernel of the linear
algebra library (other summation orders move these values by up to about 3e-5).
The unreduced ``fc`` values compare exactly. The tolerance misses a change that
moves each reduced value by less than 1e-3, for example a rounding of the
projected values to three decimals (about 4e-4), though such a change can move
scores. A test checks that a first-order estimate of the rounding of the fit
stays below the tolerance with a margin, and that the sign rule of each
component is far from a tie.

The guards are samples: they catch a change of values only in code that their
inputs run. Code they do not run still needs a manual raise of ``_VERSION`` when
a change there can move values. Not run by these cases: text inputs longer than
``max_length`` (chunked ``per_token`` passes); audio layers with a pooled 2-D
output, and a mask at the resolution of the hooked output; video with a
``post_hook_fn``, a custom or non-uniform clock, sampling by ``target_fps``
(``num_frames=None``), and the ``black`` and ``gray`` padding; the VLM vision
``none`` reduction; other devices and reduced-precision models; the ``record``
paths of every wrapper.
"""
import ast
import hashlib
import inspect
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet
from tests.xarray_pin_support import later_xarray

REFERENCE = Path(__file__).parents[1] / 'fixtures' / 'wrapper_guard_reference.json'
UPDATE = os.environ.get('BRAINSCORE_WRAPPER_GUARD_UPDATE') == '1'
MODULES = {
    'text': 'brainscore.model_helpers.text_wrapper',
    'audio': 'brainscore.model_helpers.audio_wrapper',
    'video': 'brainscore.model_helpers.video_wrapper',
    'vlm_vision': 'brainscore.model_helpers.vlm_vision_wrapper',
}
CLASSES = {'text': 'TextWrapper', 'audio': 'AudioWrapper', 'video': 'VideoWrapper', 'vlm_vision': 'VLMVisionWrapper'}
# Cases of classes with no _VERSION: (module, name of the class or of the function that makes it).
UNVERSIONED = {
    'vision_helper': ('brainscore_vision.model_helpers.activations.pytorch', 'PytorchWrapper'),
    'vision_pca': ('brainscore_vision.model_helpers.activations.pca', 'LayerPCA'),
    'one_layer_pca': ('brainscore.models._shared', 'one_layer_pca'),
}
TOLERANCE = {'vision_pca': 1e-3, 'one_layer_pca': 1e-3}
PCA_COMPONENTS = 3
REDUCED_LAYER = 'conv'     # of the PCA cases: only its values get the tolerance; the fc values compare exactly


# Case names are the reference keys, recorded under the layer_aggregation names
# of that time; the values are the names of today (one set of names for all wrappers).
CASE_AGGREGATIONS = {
    'text': [('last_token', 'last'), ('mean_tokens', 'mean'), ('per_token', 'sequence')],
    'audio': [('mean_time', 'mean'), ('time_series', 'sequence')],
    'vlm_vision': [('mean_patches', 'mean'), ('first_patch', 'first')],
}


@pytest.fixture(autouse=True)
def _in_tmp(tmp_path, monkeypatch):
    monkeypatch.setenv('RESULTCACHING_DISABLE', '1')
    monkeypatch.chdir(tmp_path)


def _eighths(module: nn.Module, seed: int) -> nn.Module:
    """``module`` with seeded weights that are multiples of 1/8 in [-1, 1]."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.copy_(torch.randint(-8, 9, parameter.shape, generator=generator).float() / 8)
    return module.eval()


def _stimuli(identifier: str, **columns) -> StimulusSet:
    n = len(next(iter(columns.values())))
    stimuli = StimulusSet(pd.DataFrame({'stimulus_id': [f's{i}' for i in range(n)], **columns}))
    stimuli.identifier = identifier
    return stimuli


# -- text ---------------------------------------------------------------------

class _TextNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Embedding(9, 4)
        self.proj = nn.Linear(4, 3)

    def forward(self, input_ids=None, attention_mask=None, **_):
        return self.proj(self.enc(input_ids))


def _tokenizer():
    tokenizers = pytest.importorskip('tokenizers')
    from transformers import PreTrainedTokenizerFast
    vocab = {'[PAD]': 0, '[UNK]': 1, 'the': 2, 'cat': 3, 'sat': 4, 'on': 5, 'mat': 6, 'dog': 7, 'ran': 8}
    backend = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab=vocab, unk_token='[UNK]'))
    backend.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=backend, unk_token='[UNK]', pad_token='[PAD]',
                                   model_max_length=64)


def text_wrapper(**settings):
    from brainscore.model_helpers.text_wrapper import TextWrapper
    return TextWrapper(_eighths(_TextNet(), 1), _tokenizer(), identifier='guard-text', device='cpu', **settings)


def _text_cases():
    stimuli = _stimuli('guard-text-stimuli', sentence=['the cat sat on the mat', 'dog ran', 'the dog sat'])
    for case, aggregation in CASE_AGGREGATIONS['text']:
        wrapper = text_wrapper(layer_aggregation=aggregation, batch_size=2)
        yield case, wrapper(stimuli, layers=['enc', 'proj'])


# -- audio --------------------------------------------------------------------

class _AudioNet(nn.Module):
    """Frames the waveform in steps of 8 samples: ``(B, L)`` -> ``(B, L // 8, 3)``."""

    def __init__(self):
        super().__init__()
        self.frames = nn.Linear(8, 4)
        self.head = nn.Linear(4, 3)

    def forward(self, input_values=None, attention_mask=None, **_):
        steps = input_values.reshape(input_values.shape[0], -1, 8)
        return self.head(self.frames(steps))


class _AudioProcessor:
    sampling_rate = 16

    def __call__(self, waveforms, sampling_rate, return_tensors='pt', padding=True):
        longest = max(len(w) for w in waveforms)
        values = np.zeros((len(waveforms), longest), dtype=np.float32)
        mask = np.zeros((len(waveforms), longest), dtype=np.int64)
        for i, waveform in enumerate(waveforms):
            values[i, :len(waveform)], mask[i, :len(waveform)] = waveform, 1
        return {'input_values': torch.from_numpy(values), 'attention_mask': torch.from_numpy(mask)}


def _load_npy(path, _rate):
    return np.load(path)


def audio_wrapper(**settings):
    from brainscore.model_helpers.audio_wrapper import AudioWrapper
    return AudioWrapper(_eighths(_AudioNet(), 2), _AudioProcessor(), identifier='guard-audio',
                        max_duration_sec=4.0, audio_loader=_load_npy, device='cpu', **settings)


def _audio_files():
    generator = np.random.default_rng(3)
    names = []
    for i, length in enumerate((32, 48, 80)):            # the last clip has two chunks of 4 s
        names.append(f'clip{i}.npy')
        np.save(names[-1], generator.integers(-3, 4, length).astype(np.float32))
    return names


def _audio_cases():
    stimuli = _stimuli('guard-audio-stimuli', audio_path=_audio_files())
    for case, aggregation in CASE_AGGREGATIONS['audio']:
        wrapper = audio_wrapper(layer_aggregation=aggregation, batch_size=2)
        yield case, wrapper(stimuli, layers=['frames', 'head'])


# -- video --------------------------------------------------------------------

class _VideoNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = nn.Linear(12, 4)
        self.head = nn.Linear(4, 2)

    def forward(self, video):
        batch, steps = video.shape[:2]
        return self.head(self.block(video.reshape(batch, steps, -1)))


def _frames_to_tensor(frames):
    """Each frame becomes ``(3, 2, 2)`` filled with 0 or 1 (dark or bright): robust to the codec."""
    bright = [float(round(float(np.asarray(frame).mean()) / 255.0)) for frame in frames]
    scale = torch.arange(1, 4, dtype=torch.float32).reshape(3, 1, 1).expand(3, 2, 2)
    return torch.stack([scale * value for value in bright])


def _video_files():
    cv2 = pytest.importorskip('cv2')
    names = []
    for i, (count, period) in enumerate(((20, 3), (20, 4))):
        names.append(f'clip{i}.mp4')
        writer = cv2.VideoWriter(names[-1], cv2.VideoWriter_fourcc(*'mp4v'), 5.0, (16, 16))
        if not writer.isOpened():
            pytest.skip('cv2 VideoWriter could not open the mp4v codec')
        for frame in range(count):
            writer.write(np.full((16, 16, 3), 255 if frame % period == 0 else 0, dtype=np.uint8))
        writer.release()
    return names


def video_wrapper(**settings):
    from brainscore.model_helpers.video_wrapper import VideoWrapper
    return VideoWrapper(_eighths(_VideoNet(), 4), _frames_to_tensor, identifier='guard-video',
                        num_frames=4, device='cpu', **settings)


def _video_cases():
    stimuli = _stimuli('guard-video-stimuli', video_path=_video_files())
    yield 'whole', video_wrapper(batch_size=2)(stimuli, layers=['block', 'head'])
    yield 'block', video_wrapper(context_window_ms=1500)(stimuli, layers=['block', 'head'])
    yield 'causal', video_wrapper(context_window_ms=1500, context_strategy='causal')(
        stimuli, layers=['block', 'head'])


# -- VLM vision (flattened patches, Qwen layout) --------------------------------

class _PatchNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([nn.Linear(12, 4), nn.Linear(4, 3)])

    def forward(self, pixel_values, grid_thw=None):
        for block in self.blocks:
            pixel_values = block(pixel_values)
        return pixel_values


class _PatchProcessor:
    """Cuts each image into 2x2 patches of pixel quarters (0..3), flattened across images."""

    def __call__(self, images=None, return_tensors='pt'):
        patches, grids = [], []
        for image in images:
            pixels = np.asarray(image, dtype=np.int64) // 64             # (H, W, 3)
            h, w = pixels.shape[0] // 2, pixels.shape[1] // 2
            blocks = pixels[:2 * h, :2 * w].reshape(h, 2, w, 2, 3).transpose(0, 2, 1, 3, 4)
            patches.append(blocks.reshape(h * w, 12))
            grids.append((1, h, w))
        return {'pixel_values': torch.from_numpy(np.concatenate(patches).astype(np.float32)),
                'image_grid_thw': torch.tensor(grids)}


def vlm_vision_wrapper(**settings):
    from brainscore.model_helpers.vlm_vision_wrapper import VLMVisionWrapper
    return VLMVisionWrapper(_eighths(_PatchNet(), 5), _PatchProcessor(), identifier='guard-vlm',
                            device='cpu', **settings)


class _PerImageProcessor(_PatchProcessor):
    """The same patches, one row per image: ``(images, patches, 12)``, as a model that keeps images apart."""

    def __call__(self, images=None, return_tensors='pt'):
        flat = super().__call__(images=images)
        return {'pixel_values': flat['pixel_values'].reshape(len(images), -1, 12)}


def _image_files(sizes=((4, 4), (4, 6), (2, 2)), seed=6):
    from PIL import Image
    generator = np.random.default_rng(seed)
    names = []
    for i, (height, width) in enumerate(sizes):
        names.append(f'image{seed}-{i}.png' if seed != 6 else f'image{i}.png')
        Image.fromarray(generator.integers(0, 256, (height, width, 3), dtype=np.uint8)).save(names[-1])
    return names


def _vlm_vision_cases():
    stimuli = _stimuli('guard-vlm-stimuli', image_file_name=_image_files())
    for case, aggregation in CASE_AGGREGATIONS['vlm_vision']:
        wrapper = vlm_vision_wrapper(layer_aggregation=aggregation, batch_size=2)
        yield case, wrapper(stimuli, layers=['blocks.0', 'blocks.1'])
    # Images already apart on the first axis (no patch counts): the per-image branch.
    from brainscore.model_helpers.vlm_vision_wrapper import VLMVisionWrapper
    same_size = _stimuli('guard-vlm-per-image', image_file_name=_image_files(((4, 4),) * 3, seed=7))
    wrapper = VLMVisionWrapper(_eighths(_PatchNet(), 5), _PerImageProcessor(), identifier='guard-vlm',
                               batch_size=2, device='cpu')
    yield 'per_image_mean_patches', wrapper(same_size, layers=['blocks.0', 'blocks.1'])


# -- vision (no _VERSION) --------------------------------------------------------

class _PictureNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 2, kernel_size=2)
        self.fc = nn.Linear(18, 3)

    def forward(self, images):
        return self.fc(torch.relu(self.conv(images)).flatten(1))


def _quarters(paths):
    """Each picture as ``(3, 4, 4)`` float32 of pixel quarters (0..3): whole numbers, so every sum is exact."""
    from PIL import Image
    return [(np.asarray(Image.open(path).convert('RGB'), dtype=np.int64) // 64).transpose(2, 0, 1).astype(np.float32)
            for path in paths]


def vision_wrapper(**settings):
    from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper
    return PytorchWrapper(_eighths(_PictureNet(), 8), _quarters, identifier='guard-vision', device='cpu', **settings)


def _pictures():
    return _image_files(((4, 4),) * 3, seed=8)


def _vision_helper_cases():
    pictures = _pictures()
    yield 'plain', vision_wrapper(batch_size=2)(pictures, layers=['conv', 'fc'])
    duplicates = [pictures[0], pictures[1], pictures[0], pictures[2], pictures[1]]
    yield 'duplicate_paths', vision_wrapper(batch_size=2)(duplicates, layers=['conv', 'fc'])
    stimuli = _stimuli('guard-vision-stimuli', image_path=pictures, label=['a', 'b', 'a'])
    yield 'stimulus_set', vision_wrapper(batch_size=2)(stimuli, layers=['conv', 'fc'])


def _corpus():
    return _image_files(((4, 4),) * 6, seed=9)


def _reduced(reduction_class):
    """The pictures through ``reduction_class`` (3 components) fitted on 6 seeded pictures in place of ImageNet.
    Layer ``conv`` (18 units) is reduced; ``fc`` (3 units) passes unchanged."""
    from brainscore_vision.model_helpers.activations import pca as vision_pca
    corpus, pictures = _corpus(), _pictures()
    wrapper = vision_wrapper(batch_size=2)
    reduction = reduction_class(wrapper, PCA_COMPONENTS)
    reduction.handle = wrapper.register_batch_activations_hook(reduction)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(vision_pca, '_get_imagenet_val', lambda num_images: corpus)
        return wrapper(pictures, layers=['conv', 'fc'])


def _vision_pca_cases():
    from brainscore_vision.model_helpers.activations.pca import LayerPCA
    yield 'conv_fc', _reduced(LayerPCA)


def _one_layer_pca_cases():
    from brainscore.models._shared import one_layer_pca
    yield 'conv_fc', _reduced(one_layer_pca())


def test_the_pca_tolerance_covers_the_estimated_rounding_of_the_fit():
    """The PCA cases fit in float32, and the rounding of the fit depends on the machine. To first order a component
    moves by eps * s1 / gap (s1 the largest singular value of the centered corpus, gap the smallest distance between
    the singular values of the kept components and the next one), and a reduced value by that times the length of its
    centered row. That estimate must stay 10 times below the tolerance, and each component's two largest entries (the
    sign rule of sklearn's ``svd_flip``) must differ by 10 times the component estimate, so that a sign flip is far.
    The estimate assumes that the SVD of the library has a backward error of about eps * s1 and that first-order
    perturbation holds; it is not a bound: it does not cover every SVD implementation, the rounding of the mean and of
    the projection, or the difference between two runs. The margin of 10 stands for these.
    A new corpus, network or number of components that fails this needs a better separated corpus."""
    wrapper = vision_wrapper(batch_size=2)
    corpus, pictures = (wrapper(paths, layers=['conv']).values.astype(np.float64) for paths in (_corpus(), _pictures()))
    mean = corpus.mean(axis=0)
    _, singular, components = np.linalg.svd(corpus - mean, full_matrices=False)
    gap = (-np.diff(singular[:PCA_COMPONENTS + 1])).min()
    assert gap > 0, singular
    component_estimate = np.finfo(np.float32).eps * singular[0] / gap
    value_estimate = component_estimate * np.linalg.norm(pictures - mean, axis=1).max()
    assert 10 * value_estimate <= min(TOLERANCE.values()), (value_estimate, TOLERANCE)
    largest = np.sort(np.abs(components[:PCA_COMPONENTS]), axis=1)
    assert (largest[:, -1] - largest[:, -2]).min() >= 10 * component_estimate, (largest[:, -2:], component_estimate)


CASES = {'text': _text_cases, 'audio': _audio_cases, 'video': _video_cases, 'vlm_vision': _vlm_vision_cases,
         'vision_helper': _vision_helper_cases, 'vision_pca': _vision_pca_cases, 'one_layer_pca': _one_layer_pca_cases}


# -- digest -------------------------------------------------------------------

def _coordinate_names(assembly):
    names = set(assembly.coords)
    for dim, index in assembly.indexes.items():
        if getattr(index, 'nlevels', 1) > 1:
            names.discard(dim)
            names.update(index.names)
    return sorted(names)


def digest(assembly, tolerance=None) -> dict:
    """Values, dtype, dims and every coordinate of ``assembly``, in a form that compares exactly. With a
    ``tolerance``, the values themselves, compared within it (``same``)."""
    values = np.ascontiguousarray(assembly.values)
    coords = {}
    for name in _coordinate_names(assembly):
        coordinate = assembly[name]
        listed = json.dumps([repr(item) for item in coordinate.values.tolist()])
        coords[name] = [list(coordinate.dims), str(coordinate.values.dtype),
                        hashlib.sha256(listed.encode()).hexdigest()]
    return {'dims': list(assembly.dims), 'shape': list(values.shape), 'dtype': str(values.dtype),
            'values': (values.astype(np.float64).ravel().tolist() if tolerance is not None
                       else hashlib.sha256(values.tobytes()).hexdigest()), 'coords': coords}


def reduced(assembly) -> np.ndarray:
    """Which values of ``assembly`` belong to ``REDUCED_LAYER``, flat in the order of ``digest``'s values."""
    layer = assembly['layer']
    shape = [-1 if dim in layer.dims else 1 for dim in assembly.dims]
    return np.broadcast_to((np.asarray(layer.values) == REDUCED_LAYER).reshape(shape), assembly.shape).ravel()


def _same_coordinate(recorded, actual) -> bool:
    """Equal dims, labels and dtype. On a later xarray, object against another text dtype is equal too: a fixed width,
    or the variable width of numpy 2 (``StringDType``), which that xarray gives a text column of pandas 3 (vision puts
    the columns of a stimulus set on the assembly as they are). Two different widths are not equal."""
    (dims, dtype, labels), (other_dims, other_dtype, other_labels) = recorded, actual
    one_is_object = 'object' in (dtype, other_dtype) and any(
        d.startswith(('<U', 'StringDType(')) for d in (dtype, other_dtype))
    return (dims == other_dims and labels == other_labels
            and (dtype == other_dtype or (later_xarray() and one_is_object)))


def same(recorded: dict, actual: dict, tolerance=None, loose=None) -> bool:
    """Equal digests; with a ``tolerance``, the values at ``loose`` (a flat mask, all values if None) within it and
    the other values exactly.

    The digests were recorded on xarray 2022.3.0, where a text level of a MultiIndex has dtype object. On a later
    xarray it has a fixed-width text dtype, or ``StringDType`` on pandas 3, with equal labels. Only there, the dtypes
    count as equal
    (``_same_coordinate``)."""
    coords, others = recorded['coords'], actual['coords']
    if coords.keys() != others.keys() or not all(_same_coordinate(coords[name], others[name]) for name in coords):
        return False
    apart = {'coords'} if tolerance is None else {'coords', 'values'}
    rest = [{key: value for key, value in item.items() if key not in apart} for item in (recorded, actual)]
    if rest[0] != rest[1]:
        return False
    if tolerance is None:
        return True
    before, after = np.asarray(recorded['values']), np.asarray(actual['values'])
    loose = np.ones(after.shape, dtype=bool) if loose is None else loose
    return (np.array_equal(before[~loose], after[~loose])
            and np.allclose(before[loose], after[loose], rtol=0, atol=tolerance))


def test_only_the_text_dtype_of_a_coordinate_may_differ_and_only_on_a_later_xarray(monkeypatch):
    recorded = {'dims': ['neuroid'], 'shape': [2], 'dtype': 'float32', 'values': 'v',
                'coords': {'layer': [['neuroid'], 'object', 'labels'], 'neuroid_num': [['neuroid'], 'int64', 'n'],
                           'path': [['neuroid'], '<U9', 'paths']}}

    def with_(name, *entry):
        return {**recorded, 'coords': {**recorded['coords'], name: list(entry)}}
    for later in (False, True):
        monkeypatch.setattr(f'{__name__}.later_xarray', lambda: later)
        assert same(recorded, recorded)
        assert same(recorded, with_('layer', ['neuroid'], '<U4', 'labels')) is later
        assert same(recorded, with_('path', ['neuroid'], 'object', 'paths')) is later
        assert same(recorded, with_('layer', ['neuroid'], 'StringDType(na_object=nan)', 'labels')) is later
        for other in (with_('layer', ['neuroid'], 'StringDType(na_object=nan)', 'other labels'),
                      with_('neuroid_num', ['neuroid'], 'StringDType(na_object=nan)', 'n'),
                      with_('layer', ['neuroid'], '<U4', 'other labels'), with_('layer', ['time'], '<U4', 'labels'),
                      with_('layer', ['neuroid'], 'int64', 'labels'), with_('neuroid_num', ['neuroid'], 'int32', 'n'),
                      with_('path', ['neuroid'], '<U100', 'paths'), with_('path', ['neuroid'], '<U4', 'paths'),
                      with_('path', ['neuroid'], '|S9', 'paths'), with_('path', ['neuroid'], 'object', 'other paths'),
                      with_('more', ['neuroid'], '<U4', 'labels'), {**recorded, 'values': 'w'},
                      {**recorded, 'dtype': 'float64'}):
            assert not same(recorded, other), other


def _largest_difference(recorded: dict, actual: dict):
    """The largest absolute difference of the values of two digests made with a tolerance; None if their shapes
    differ."""
    if recorded['shape'] != actual['shape']:
        return None
    return float(np.abs(np.subtract(recorded['values'], actual['values'])).max())


def current_version(wrapper: str):
    """The ``_VERSION`` in the body of the class of ``wrapper``; None for a class with no version."""
    return vars(wrapper_class(wrapper)).get('_VERSION')


def wrapper_class(wrapper: str):
    module, name = (MODULES[wrapper], CLASSES[wrapper]) if wrapper in MODULES else UNVERSIONED[wrapper]
    __import__(module)
    found = getattr(sys.modules[module], name)
    return found if isinstance(found, type) else found()


def class_name(wrapper: str) -> str:
    return f'{MODULES[wrapper]}.{CLASSES[wrapper]}' if wrapper in MODULES else '.'.join(UNVERSIONED[wrapper])


def file_digest(wrapper: str) -> str:
    """The syntax digest of the file that defines the class of ``wrapper``: the sha256 of its syntax tree in file
    order, without comments, docstrings, format and line numbers, as core's cache key reads a file. It is the same on
    each Python: ``ast.dump`` leaves out empty lists from 3.13, and 3.12 added the list ``type_params``."""
    return _syntax_digest(Path(inspect.getsourcefile(wrapper_class(wrapper))).read_bytes())


def _syntax_digest(source: bytes) -> str:
    tree = ast.parse(source)
    for node in ast.walk(tree):
        body = getattr(node, 'body', None)
        if (isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and body
                and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)):
            node.body = body[1:]
        if getattr(node, 'type_params', None) == []:
            del node.type_params
    every_list = {'show_empty': True} if sys.version_info >= (3, 13) else {}
    return hashlib.sha256(ast.dump(tree, **every_list).encode('utf-8')).hexdigest()


def test_the_syntax_digest_reads_each_text_of_the_code():
    assert _syntax_digest(b"x = 'a, type_params=[]'") != _syntax_digest(b"x = 'a'")


def _reference() -> dict:
    return json.loads(REFERENCE.read_text()) if REFERENCE.exists() else {}


@pytest.mark.parametrize('wrapper', sorted(CASES))
def test_values_are_pinned_for_the_current_version(wrapper):
    tolerance = TOLERANCE.get(wrapper)
    assemblies = dict(CASES[wrapper]())
    actual = {case: digest(assembly, tolerance) for case, assembly in assemblies.items()}
    loose = {case: reduced(assembly) if tolerance is not None else None for case, assembly in assemblies.items()}
    version, recorded = current_version(wrapper), _reference().get(wrapper)
    changed = recorded is not None and recorded['version'] == version and any(
        not same(recorded['cases'].get(case, digest_), digest_, tolerance, loose[case])
        for case, digest_ in actual.items())
    if version is None:
        raise_message = (f'The values that {class_name(wrapper)} extracts changed. It states no _VERSION, so the '
                         f'cache key follows the syntax of its files, but existing scores must not move. If the '
                         f'change is intended, record the new digests with BRAINSCORE_WRAPPER_GUARD_UPDATE=1.')
    else:
        raise_message = (f'The values that {class_name(wrapper)} extracts changed, and its '
                         f'_VERSION is still {version}. The activation cache would serve the old values. Raise '
                         f'_VERSION in the body of {CLASSES[wrapper]}, then record the new digests with '
                         f'BRAINSCORE_WRAPPER_GUARD_UPDATE=1.')
    if changed and tolerance is not None:
        raise_message += ' Largest value difference per case (tolerance {}): {}.'.format(tolerance, {
            case: _largest_difference(recorded['cases'][case], digest_)
            for case, digest_ in actual.items() if case in recorded['cases']})
    if UPDATE:
        assert not (changed and version is not None), raise_message
        reference = _reference()
        reference[wrapper] = {'version': version, 'cases': actual,
                              **({'file_digest': file_digest(wrapper)} if version is not None else {})}
        REFERENCE.write_text(json.dumps(reference, indent=1, sort_keys=True) + '\n')
        return
    assert recorded is not None, f'No reference for {wrapper}; record it with BRAINSCORE_WRAPPER_GUARD_UPDATE=1.'
    assert recorded['version'] == version, (
        f'{CLASSES[wrapper]} has _VERSION {version}; the reference is for {recorded["version"]}. '
        f'Record the digests of the new version with BRAINSCORE_WRAPPER_GUARD_UPDATE=1.')
    assert not changed, raise_message
    assert set(recorded['cases']) == set(actual), (
        f'The guard cases of {wrapper} are {sorted(actual)}; the reference holds {sorted(recorded["cases"])}. '
        f'Record a new case with BRAINSCORE_WRAPPER_GUARD_UPDATE=1.')


@pytest.mark.parametrize('wrapper', sorted(MODULES))
def test_the_code_of_each_versioned_class_is_the_code_its_cases_checked(wrapper):
    recorded = _reference().get(wrapper, {}).get('file_digest')
    assert recorded == file_digest(wrapper), (
        f'the code of {class_name(wrapper)} changed: confirm that the reference case passes, raise _VERSION if '
        f'activations can move, then update the recorded digest (run this file with '
        f'BRAINSCORE_WRAPPER_GUARD_UPDATE=1).')


def _states_a_version(node) -> bool:
    targets = [t for s in node.body if isinstance(s, ast.Assign) for t in s.targets] + [
        s.target for s in node.body if isinstance(s, ast.AnnAssign)]
    return any(isinstance(target, ast.Name) and target.id == '_VERSION' for target in targets)


def test_each_class_that_states_a_version_has_reference_cases():
    import brainscore
    root = Path(brainscore.__file__).parent
    stated = set()
    for path in sorted(root.rglob('*.py')):
        text = path.read_text(encoding='utf-8')
        if '_VERSION' not in text:
            continue
        parts = path.relative_to(root).with_suffix('').parts
        module = '.'.join(('brainscore',) + parts[:-1] + (() if parts[-1] == '__init__' else parts[-1:]))
        stated |= {f'{module}.{node.name}' for node in ast.walk(ast.parse(text))
                   if isinstance(node, ast.ClassDef) and _states_a_version(node)}
    cased = {class_name(wrapper) for wrapper in MODULES}
    assert stated - cased == set(), (
        f'{sorted(stated - cased)} state _VERSION with no reference case. A version is a promise that the values '
        f'stay; add cases for each class to this file (MODULES, CLASSES, CASES) and record them with '
        f'BRAINSCORE_WRAPPER_GUARD_UPDATE=1, or remove the _VERSION (then the key follows the syntax of its file).')
    assert stated == cased, f'{sorted(cased - stated)} have reference cases but state no _VERSION'

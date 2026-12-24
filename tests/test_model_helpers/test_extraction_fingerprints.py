"""Cache contract tests: only test-created temporary entries are ever enabled."""
import functools
import inspect
import logging

import numpy as np
import pytest
import torch
import result_caching

from brainscore_core.extraction_cache import extraction_fingerprint, fingerprint
from brainscore_core.supported_data_standards.brainio.assemblies import NeuroidAssembly
from brainscore.model_helpers.text_wrapper import TextWrapper
from brainscore.model_helpers.vlm_vision_wrapper import VLMVisionWrapper
from brainscore.model_helpers.video_wrapper import VideoWrapper
from brainscore.model_helpers.audio_wrapper import AudioWrapper
from tests.text_pair_stand_ins import language_pair, _stimuli


class Settings:
    def __init__(self, value=1):
        self.value = value

    def cache_config(self):
        return {'value': self.value}


def _wrapper(cls):
    wrapper = cls.__new__(cls)
    wrapper._model = torch.nn.Linear(2, 2).eval()
    wrapper._identifier = 'cache-fixture'
    for name in cls.CACHE_FIELDS:
        setattr(wrapper, name, 1)
    for name in ('_processor', '_tokenizer'):
        if name in cls.CACHE_FIELDS:
            setattr(wrapper, name, Settings())
    return wrapper


def _storage(method):
    return next(cell.cell_contents for cell in method.__func__.__closure__
                if isinstance(cell.cell_contents, result_caching._XarrayStorage))


@pytest.fixture
def isolated_cache(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in ('a', 'b'):
        (tmp_path / name).write_bytes(name.encode())
    # Keep RESULTCACHING_DISABLE=1. Only the temporary caches installed here are
    # enabled, to exercise the real result_caching read/merge/write code: the
    # legacy sentinel model, and each installed method of a unified wrapper.
    monkeypatch.setenv('RESULTCACHING_DISABLE', '1')
    installed = []
    def enable(identifier):
        return 'identifier=cache-fixture' in identifier or identifier.startswith(tuple(installed))
    monkeypatch.setattr(result_caching, 'is_enabled', enable)
    monkeypatch.setattr('brainscore_core.extraction_cache.is_enabled', enable)
    def install(method):
        storage = _storage(method)
        monkeypatch.setattr(storage, '_storage_directory', str(tmp_path))
        owner = type(method.__self__)
        stored = next(cell.cell_contents for cell in method.__func__.__closure__
                      if inspect.isfunction(cell.cell_contents))
        installed.append(f'{owner.__module__}.{owner.__name__}.{stored.__name__}')
        return storage
    return install


def _assembly(inputs, layers, value):
    return NeuroidAssembly(np.full((len(inputs), len(layers)), value, dtype=float),
        dims=['presentation', 'neuroid'], coords={
            'stimulus_path': ('presentation', inputs),
            'layer': ('neuroid', layers), 'neuroid_id': ('neuroid', layers),
            'neuroid_num': ('neuroid', [0] * len(layers))})   # as every wrapper writes: each layer from zero


@pytest.mark.parametrize('cls', [TextWrapper, VLMVisionWrapper, VideoWrapper, AudioWrapper])
def test_same_configuration_hits_changed_configuration_misses(cls, monkeypatch, isolated_cache):
    wrapper = _wrapper(cls)
    inp = 'texts' if cls is TextWrapper else 'paths'
    method = wrapper._cached
    isolated_cache(getattr(wrapper, f'_from_{inp}_stored'))
    calls = []
    def extract(inputs, layers, stimuli_identifier=None):
        calls.append(list(layers))
        return _assembly(inputs, layers, wrapper._batch_size)
    monkeypatch.setattr(wrapper, f'_from_{inp}', extract)
    expected = method(['a', 'b'], ['L'], 'stimuli')
    np.testing.assert_array_equal(method(['a', 'b'], ['L'], 'stimuli'), expected)
    assert calls == [['L']]
    # Additional layers are merged without recomputing L.
    combined = method(['a', 'b'], ['L', 'M'], 'stimuli')
    assert calls == [['L'], ['M']]
    np.testing.assert_array_equal(combined.sel(layer='L'), expected.sel(layer='L'))
    wrapper._batch_size = 2
    np.testing.assert_array_equal(method(['a', 'b'], ['L'], 'stimuli'), 2)
    assert len(calls) == 3
    wrapper._batch_size = 1
    np.testing.assert_array_equal(method(['a', 'b'], ['L'], 'stimuli'), expected)
    assert len(calls) == 3
    # Separate instance with identical config and the same weights, registered
    # under another identifier: one entry.
    other = _wrapper(cls)
    other._identifier = 'another-registration'
    other._model.load_state_dict(wrapper._model.state_dict())
    monkeypatch.setattr(other, f'_from_{inp}', lambda *a, **k: pytest.fail('cache missed'))
    np.testing.assert_array_equal(other._cached(['a', 'b'], ['L'], 'stimuli'), expected)


@pytest.mark.parametrize('cls', [TextWrapper, VLMVisionWrapper, VideoWrapper, AudioWrapper])
def test_every_declared_extraction_setting_participates(cls):
    wrapper = _wrapper(cls)
    original = fingerprint(wrapper.cache_config())
    # device moves the work, not the result, so it stays out of the cache key.
    ignored = {'self', 'model', 'identifier', 'device'}
    # A newly added constructor option cannot silently escape this contract.
    assert set(inspect.signature(cls).parameters) - ignored == {key[1:] for key in cls.CACHE_FIELDS}
    for name in cls.CACHE_FIELDS:
        old = getattr(wrapper, name)
        setattr(wrapper, name, Settings(2) if isinstance(old, Settings) else 2)
        assert fingerprint(wrapper.cache_config()) != original, name
        setattr(wrapper, name, old)
        assert fingerprint(wrapper.cache_config()) == original
    wrapper._model.double()
    assert fingerprint(wrapper.cache_config()) != original


def test_unversioned_entry_is_logged_and_left_untouched(monkeypatch, isolated_cache, caplog):
    wrapper = _wrapper(TextWrapper)
    method = wrapper._from_texts_stored
    storage = isolated_cache(method)
    function = next(cell.cell_contents for cell in method.__func__.__closure__ if inspect.isfunction(cell.cell_contents))
    args = storage.getcallargs(function, wrapper, ['L'], 'stimuli', ['a'], 'placeholder')
    args.pop('extraction_fingerprint')
    legacy_key = result_caching._XarrayStorage.get_function_identifier(storage, function, args)
    storage.save(_assembly(['a'], ['L'], 99), legacy_key)
    from pathlib import Path
    old_path = Path(storage.storage_path(legacy_key))
    old_bytes = old_path.read_bytes()
    monkeypatch.setattr(wrapper, '_from_texts', lambda texts, layers, identifier: _assembly(texts, layers, 1))
    with caplog.at_level(logging.INFO):
        actual = wrapper._cached(['a'], ['L'], 'stimuli')
    np.testing.assert_array_equal(actual, 1)
    assert 'Skipping unversioned activation cache' in caplog.text
    assert old_path.read_bytes() == old_bytes
    assert len(list(old_path.parent.glob('*.pkl'))) == 2


def test_an_entry_under_the_old_key_form_is_kept_and_not_read(monkeypatch, isolated_cache):
    """An entry stored by the source-hashing key (named by ``backbone_id``) stays on disk and is not read."""
    from pathlib import Path
    from brainscore_core.extraction_cache import wrapper_config
    wrapper = _wrapper(TextWrapper)
    storage = isolated_cache(wrapper._from_texts_stored)
    old_configuration = wrapper_config(wrapper, TextWrapper.CACHE_FIELDS)
    old_configuration['implementation'].append(('brainscore.model_helpers.extractors', 'module source'))
    old_signature = fingerprint({'configuration': old_configuration, 'inputs': ['a']})
    old_key = ('brainscore.model_helpers.text_wrapper.TextWrapper._from_texts_stored/identifier=cache-fixture,'
               f'stimuli_identifier=stimuli,extraction_fingerprint={old_signature}')
    storage.save(_assembly(['a'], ['L'], 99), old_key)
    old_path = Path(storage.storage_path(old_key))
    old_bytes = old_path.read_bytes()
    calls = []
    def extract(texts, layers, identifier):
        calls.append(1)
        return _assembly(texts, layers, 1)
    monkeypatch.setattr(wrapper, '_from_texts', extract)
    np.testing.assert_array_equal(wrapper._cached(['a'], ['L'], 'stimuli'), 1)
    assert calls == [1]
    assert old_path.read_bytes() == old_bytes
    (new_path,) = [path for path in old_path.parent.glob('*.pkl') if path != old_path]
    assert new_path.name.startswith('stimuli_identifier=stimuli,extraction_fingerprint=v2-')
    np.testing.assert_array_equal(wrapper._cached(['a'], ['L'], 'stimuli'), 1)
    assert calls == [1]


def test_real_text_cache_preserves_values_and_pereira_context(language_pair, isolated_cache, monkeypatch):
    native, _ = language_pair
    wrapper = native.extractor['text']
    isolated_cache(wrapper._from_texts_stored)
    calls = []
    extract = wrapper._from_texts
    def counted(*args, **kwargs):
        calls.append(1)
        return extract(*args, **kwargs)
    monkeypatch.setattr(wrapper, '_from_texts', counted)
    stimuli = _stimuli()
    stimuli['context_id'] = 'passage'
    from brainscore_core.streaming_helpers import neural_response
    record = lambda: neural_response(native, stimuli, ['neural:language_system'])
    first = record()
    np.testing.assert_array_equal(record(), first)
    assert len(calls) == 1  # tokenizer backend runtime padding cannot alter key
    # Compare against direct cold extraction, not another cache read.
    cold = extract(wrapper._table_inputs(stimuli), ['transformer.h.0'])
    np.testing.assert_array_equal(first, cold)
    wrapper._max_length = 3
    shortened = record()
    assert len(calls) == 2 and not np.allclose(shortened, first)
    wrapper._tokenizer.truncation_side = 'right'
    right = record()
    assert len(calls) == 3 and not np.allclose(right, shortened)
    stimuli['context_id'] = ['a', 'a', 'b', 'b']
    record()
    assert len(calls) == 4


def test_legacy_extractor_hooks_preprocessing_and_dtype(monkeypatch, isolated_cache):
    from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(torch.backends.mps, 'is_available', functools.cache(lambda: False))
    wrapper = PytorchWrapper(torch.nn.Linear(2, 2), lambda x: x, identifier='cache-fixture')
    helper = wrapper._extractor
    isolated_cache(helper._from_paths_stored)
    calls = []
    def extract(layers, stimuli_paths, require_variance=False):
        calls.append(1)
        value = 2 if helper._batch_activations_hooks else 1
        return _assembly(stimuli_paths, layers, value)
    monkeypatch.setattr(helper, '_from_paths', extract)
    run = lambda: helper.from_paths(['a'], ['L'], 'stimuli')
    np.testing.assert_array_equal(run(), 1)
    np.testing.assert_array_equal(run(), 1)
    assert len(calls) == 1
    hook = helper.register_batch_activations_hook(lambda x: x * 2)
    np.testing.assert_array_equal(run(), 2)
    np.testing.assert_array_equal(run(), 2)
    assert len(calls) == 2
    hook.remove()
    np.testing.assert_array_equal(run(), 1)
    assert len(calls) == 2
    wrapper._model.double()
    run()
    assert len(calls) == 3
    helper.preprocess = lambda x: x + 1
    run()
    assert len(calls) == 4


def test_canonical_order_closures_and_opaque_state():
    assert fingerprint({'b': 2, 'a': 1}) == fingerprint({'a': 1, 'b': 2})
    def factory(scale):
        return lambda x: x * scale
    assert fingerprint(factory(2)) == fingerprint(factory(2))
    assert fingerprint(factory(2)) != fingerprint(factory(3))
    assert extraction_fingerprint({'opaque': object()}) is None


def test_layer_pca_configuration_and_lazy_state(monkeypatch):
    from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper
    from brainscore_vision.model_helpers.activations.pca import LayerPCA
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(torch.backends.mps, 'is_available', functools.cache(lambda: False))
    wrapper = PytorchWrapper(torch.nn.Linear(2, 2), lambda x: x, identifier='cache-fixture')
    helper = wrapper._extractor
    before = fingerprint(helper.cache_config())
    handle = LayerPCA.hook(wrapper, n_components=1)
    pca = next(iter(helper._batch_activations_hooks.values()))
    installed = fingerprint(helper.cache_config())
    assert before != installed
    calls = []
    def fit(**kwargs):
        calls.append(kwargs['extraction_fingerprint'])
        return {'L': None}
    monkeypatch.setattr(pca, '_pcas', fit)
    pca._ensure_initialized(['L'])
    assert fingerprint(helper.cache_config()) == installed
    pca._ensure_initialized(['L'])
    assert len(calls) == 1
    pca._n_components = 2
    assert fingerprint(helper.cache_config()) != installed
    pca._ensure_initialized(['L'])
    assert len(calls) == 2 and calls[0] != calls[1]
    handle.disable()
    assert fingerprint(helper.cache_config()) == before
    handle.enable()
    assert fingerprint(helper.cache_config()) != before
    handle.remove()
    assert fingerprint(helper.cache_config()) == before


def test_pytorch_perturbation_hooks_participate_and_reset_restores_key():
    from brainscore.model_helpers.intervention import build_pytorch_intervention
    from brainscore_core.events import StateChange, Selection, Perturbation
    from brainscore_core.extraction_cache import model_config
    model = torch.nn.Sequential(torch.nn.Linear(2, 2))
    original = fingerprint(model_config(model))
    apply = build_pytorch_intervention(model)
    _, cleanup = apply(StateChange('ablation', target=Selection('0', [0]), perturbation=Perturbation('zero')))
    try:
        changed = fingerprint(model_config(model))
        assert changed != original
        assert fingerprint(model_config(model)) == changed
        assert model(torch.ones(1, 2))[0, 0].item() == 0
    finally:
        cleanup()
    assert fingerprint(model_config(model)) == original


def test_unsupported_provider_bypasses_storage(monkeypatch):
    wrapper = _wrapper(TextWrapper)
    wrapper.cache_config = lambda: {'opaque': object()}
    monkeypatch.setattr(wrapper, '_from_texts_stored', lambda **kwargs: pytest.fail('unsafe cache lookup'))
    monkeypatch.setattr(wrapper, '_from_texts', lambda texts, layers, identifier: _assembly(texts, layers, 5))
    np.testing.assert_array_equal(wrapper._cached(['a'], ['L'], 'stimuli'), 5)


# The loader of the nine timm plugins as it was when the activation keys were written. It is compiled alone: the
# bytecode of a function depends on the imports at the top of its module (Python 3.11 uses LOAD_ATTR, not
# LOAD_METHOD, for a name that the module imports), and this file imports numpy.
_FROZEN_TIMM_LOADER = """
def _load_preprocess_images(image_filepaths, transforms):
    import numpy as np
    from PIL import Image

    images = [transforms(Image.open(path).convert('RGB')) for path in image_filepaths]
    return np.stack([np.array(image) for image in images])
"""


class _FixedTransform:
    def cache_config(self):
        return {}


TIMM_PLUGINS = ['convnext_base_clip_laiona_augreg_ft_in1k_384', 'convnext_xlarge_fb_in22k_ft_in1k',
                'convnext_xxlarge_clip_laion2b_soup_ft_in1k', 'swin_small_patch4_window7_224_ms_in22k_ft_in1k',
                'vit_base_patch16_clip_224_openai_ft_in1k', 'vit_huge_patch14_clip_224_laion2b_ft_in12k_in1k',
                'vit_large_patch14_clip_224_openai_ft_in1k', 'vit_relpos_base_patch32_plus_rpn_256_sw_in1k',
                'vit_tiny_r_s16_p8_384_augreg_in21k_ft_in1k']


@pytest.mark.parametrize('folder', TIMM_PLUGINS)
def test_timm_preprocessing_keeps_the_key_of_the_frozen_loader(folder, monkeypatch):
    """The preprocessing of a timm plugin is part of its activation key: the loader keeps the name and code of the
    frozen copy (no weights: timm is a stand-in that records the model name)."""
    import functools
    import importlib
    import sys
    import types
    created = []
    timm = types.ModuleType('timm')
    timm.create_model = lambda name, **kwargs: created.append((name, kwargs)) or torch.nn.Linear(2, 2)
    timm.data = types.ModuleType('timm.data')
    timm.data.resolve_model_data_config = lambda model: {'input_size': (3, 224, 224)}
    timm.data.create_transform = lambda **kwargs: _FixedTransform()
    monkeypatch.setitem(sys.modules, 'timm', timm)
    monkeypatch.setitem(sys.modules, 'timm.data', timm.data)
    wrapper = importlib.import_module(f'brainscore.models.{folder}.model').get_model()
    preprocessing = wrapper._extractor.preprocess
    frozen = {}
    exec(compile(_FROZEN_TIMM_LOADER, 'frozen', 'exec'), frozen)
    assert fingerprint(preprocessing) == fingerprint(functools.partial(frozen['_load_preprocess_images'],
                                                                       transforms=_FixedTransform()))
    assert created == [(wrapper.identifier.replace(':', '.'), {'pretrained': True})]
    assert wrapper.independent_layers is True


# The picture loader of clip-vit-b-32 and blip2-opt-2.7b as it was when their activation keys were written, compiled
# with the module import that it reads (``Image``, imported at the top of its module).
_FROZEN_HF_IMAGE_LOADER = """
from PIL import Image


def _load_preprocess_images(image_filepaths, processor):
    \"\"\"The images at ``image_filepaths`` as RGB, prepared by a HuggingFace image ``processor``.\"\"\"
    images = []
    for path in image_filepaths:
        with Image.open(path) as img:
            if img.mode != 'RGB':
                img = img.convert('RGB')
            images.append(img.copy())
    processed = processor(images=images, return_tensors='pt')
    return processed['pixel_values'].numpy()
"""


@pytest.mark.parametrize('folder', ['clip_vit_b_32', 'blip2_opt_2_7b'])
def test_hf_picture_preprocessing_keeps_the_key_of_the_frozen_loader(folder):
    """The preprocessing of the CLIP and BLIP-2 picture extractors is part of their activation key: the loader keeps
    the name, code and read globals of the frozen copy."""
    import functools
    import importlib
    preprocessing = importlib.import_module(f'brainscore.models.{folder}.model').hf_image_preprocessing(
        _FixedTransform())
    frozen = {}
    exec(compile(_FROZEN_HF_IMAGE_LOADER, 'frozen', 'exec'), frozen)
    assert preprocessing.func.__qualname__ == '_load_preprocess_images'
    assert fingerprint(preprocessing.func) == fingerprint(frozen['_load_preprocess_images'])
    assert fingerprint(preprocessing) == \
        fingerprint(functools.partial(frozen['_load_preprocess_images'], processor=_FixedTransform()))


# The loader of the four scaling plugins as it was when their activation keys were written (at e3329e24), compiled
# alone: its module imports nothing at the top.
_FROZEN_SCALING_LOADER = '''
def _load_preprocess_images(image_filepaths, resize_size, crop_size):
    import albumentations as A
    import numpy as np
    from albumentations.pytorch import ToTensorV2
    from PIL import Image

    transforms = A.Compose([
        A.Resize(resize_size, resize_size, p=1.0, interpolation=1),
        A.CenterCrop(crop_size, crop_size, p=1.0),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])
    images = [np.array(Image.open(path).convert('RGB')) for path in image_filepaths]
    return np.stack([transforms(image=image)['image'] for image in images])
'''

# Plugin: (resize_size, crop_size, state_key) at e3329e24.
SCALING_PLUGINS = {'convnext_base_imagenet_full_seed_0': (256, 224, 'model_ema_state_dict'),
                   'efficientnet_b2_imagenet_full': (288, 288, 'model'),
                   'resnet152_imagenet_full': (256, 224, 'model'),
                   'deit_large_imagenet_full_seed_0': (256, 224, 'model_ema_state_dict')}


@pytest.mark.parametrize('folder', SCALING_PLUGINS)
def test_scaling_preprocessing_keeps_the_key_of_the_frozen_loader(folder, monkeypatch):
    """The settings and the loader of a scaling plugin are part of its activation key (no weights and no network
    build: a stand-in network and its stand-in checkpoint, which has the plugin's state key only)."""
    import functools
    import importlib
    import sys
    import types
    import torchvision.models
    resize_size, crop_size, state_key = SCALING_PLUGINS[folder]
    timm = types.ModuleType('timm')
    timm.create_model = lambda *args, **kwargs: torch.nn.Linear(2, 2)
    monkeypatch.setitem(sys.modules, 'timm', timm)
    for name in ('convnext_base', 'efficientnet_b2', 'resnet152'):
        monkeypatch.setattr(torchvision.models, name, lambda **kwargs: torch.nn.Linear(2, 2))
    weights = {f'module.{key}': value for key, value in torch.nn.Linear(2, 2).state_dict().items()}
    monkeypatch.setattr(torch.hub, 'load_state_dict_from_url', lambda url, **kwargs: {'state': {state_key: weights}})
    wrapper = importlib.import_module(f'brainscore.models.{folder}.model').get_model()
    assert wrapper.independent_layers is True
    frozen = {}
    exec(compile(_FROZEN_SCALING_LOADER, 'frozen', 'exec'), frozen)
    assert fingerprint(wrapper._extractor.preprocess.func) == fingerprint(frozen['_load_preprocess_images'])
    assert fingerprint(wrapper._extractor.preprocess) == fingerprint(functools.partial(
        frozen['_load_preprocess_images'], resize_size=resize_size, crop_size=crop_size))


# The picture loader of the two CvT plugins, and the functions that it reads, as they were when their activation
# keys were written (at e3329e24), compiled with the module import at the top of their module.
_FROZEN_CVT_LOADER = '''
import functools


def load_preprocess_images(image_filepaths, image_size, processor=None, **kwargs):
    import torch
    from brainscore_vision.model_helpers.activations.pytorch import load_images
    images = load_images(image_filepaths)
    images = [image.resize((image_size, image_size)) for image in images]
    if processor is not None:
        images = [processor(images=image, return_tensors="pt", **kwargs) for image in images]
        if len(images[0].keys()) != 1:
            raise NotImplementedError(f'unknown processor for getting model {processor}')
        assert list(images[0].keys())[0] == 'pixel_values'
        images = [image['pixel_values'] for image in images]
        images = torch.cat(images)
        images = images.cpu().numpy()
    else:
        images = preprocess_images(images, image_size=image_size, **kwargs)
    return images


def preprocess_images(images, image_size, **kwargs):
    import numpy as np
    preprocess = torchvision_preprocess_input(image_size, **kwargs)
    images = [preprocess(image) for image in images]
    images = np.concatenate(images)
    return images


def torchvision_preprocess_input(image_size, **kwargs):
    from torchvision import transforms
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        torchvision_preprocess(**kwargs),
    ])


def torchvision_preprocess(normalize_mean=(0.485, 0.456, 0.406), normalize_std=(0.229, 0.224, 0.225)):
    from torchvision import transforms
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=normalize_mean, std=normalize_std),
        lambda img: img.unsqueeze(0)
    ])
'''


def test_cvt_preprocessing_keeps_the_key_of_the_frozen_loader():
    """The picture loader of the CvT plugins is part of their activation key: it keeps the name, code and read
    functions of the frozen copy, and CvT-w24 uses the function of CvT-13."""
    import importlib
    cvt_13 = importlib.import_module('brainscore.models.cvt_cvt_13_224_in1k_4_lucyv4.model')
    cvt_w24 = importlib.import_module('brainscore.models.cvt_cvt_w24_384_in22k_finetuned_in1k_4.model')
    frozen = {}
    exec(compile(_FROZEN_CVT_LOADER, 'frozen', 'exec'), frozen)
    assert cvt_w24.load_preprocess_images is cvt_13.load_preprocess_images
    assert fingerprint(cvt_13.load_preprocess_images) == fingerprint(frozen['load_preprocess_images'])

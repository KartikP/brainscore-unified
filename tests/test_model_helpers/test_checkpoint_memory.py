"""The checkpoint memory check of the download pre-flight, and the GPU out-of-memory error of ``score()``."""
import sys
import types
import warnings

import pytest
from brainscore_core.memory import MemoryError as CheckpointMemoryError

from brainscore.model_helpers import downloads

GB = 1e9


@pytest.fixture
def machine(monkeypatch):
    """A machine with 16 GB in all, 8 GB of it free."""
    monkeypatch.setattr(downloads, '_memory', lambda size=0: (16 * GB, 8 * GB))


def test_a_checkpoint_loaded_as_stored_and_larger_than_the_total_memory_is_refused(machine):
    with pytest.raises(CheckpointMemoryError, match=r'about 20.0 GB, more than the total memory .*\(16.0 GB'):
        downloads._check_checkpoint_memory('big-model', 20, loaded_as_stored=True)


def test_a_checkpoint_larger_than_the_total_memory_is_a_warning_without_the_statement(machine):
    """blip2-opt-2.7b: a 15.5 GB download that loads as float16; a 12 GiB host with no GPU can hold it."""
    with pytest.warns(UserWarning, match=r'about 20.0 GB, more than the total memory .* converts or offloads'):
        downloads._check_checkpoint_memory('blip2-opt-2.7b', 20)


def test_a_checkpoint_larger_than_the_free_memory_is_a_warning_only(machine):
    with pytest.warns(UserWarning, match='about 10.0 GB, more than the free memory now'):
        downloads._check_checkpoint_memory('model', 10)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        downloads._check_checkpoint_memory('small-model', 1)


def test_only_the_models_that_load_as_stored_state_it(machine):
    import ast
    from pathlib import Path
    models = Path(downloads.__file__).parents[1] / 'models'
    stated = sorted(path.parent.name for path in models.glob('*/model.py')
                    if any(isinstance(node, ast.keyword) and node.arg == 'loaded_as_stored'
                           for node in ast.walk(ast.parse(path.read_text()))))
    assert stated == ['vjepa', 'vjepa2_vitl_16f']


def test_the_check_runs_for_a_cached_checkpoint_and_with_the_download_opt_out(tmp_path, monkeypatch):
    checked = []
    monkeypatch.setattr(downloads, '_check_checkpoint_memory', lambda *a, **k: checked.append(a))
    cached = tmp_path / 'weights.bin'
    cached.write_bytes(b'weights')
    downloads.file_preflight('cached-model', 'https://example.org/weights.bin', cached, 2.0)
    monkeypatch.setenv(downloads.SKIP_ENV, '1')
    pytest.importorskip('transformers')
    downloads.hf_preflight('hf-model', 'org/model', 3.0)
    assert checked == [('cached-model', 2.0), ('hf-model', 3.0)]


def _stand_in_torch(cuda, mps=False, devices=1):
    """A stand-in for torch: ``devices`` GPUs of 24 GB with 20 GB free each when ``cuda``."""
    class OutOfMemoryError(RuntimeError):
        pass
    return types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: cuda, device_count=lambda: devices if cuda else 0,
                                   mem_get_info=lambda device=None: (20 * GB, 24 * GB),
                                   OutOfMemoryError=OutOfMemoryError),
        backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: mps)))


def _torch(monkeypatch, cuda, mps=False, devices=1):
    """The stand-in, loaded."""
    torch = _stand_in_torch(cuda, mps, devices)
    monkeypatch.setitem(sys.modules, 'torch', torch)
    return torch


@pytest.fixture
def host(monkeypatch):
    """A host of 64 GB with 32 GB free."""
    import psutil
    from brainscore_core import memory
    monkeypatch.setattr(psutil, 'virtual_memory', lambda: types.SimpleNamespace(total=64 * GB, available=32 * GB))
    monkeypatch.setattr(memory, 'get_host_available_memory', lambda: 32 * GB)


def test_host_and_cuda_memory_add_and_apple_memory_counts_once(monkeypatch, host):
    _torch(monkeypatch, cuda=True)
    assert downloads._memory() == (88 * GB, 52 * GB)
    _torch(monkeypatch, cuda=False, mps=True)
    assert downloads._memory() == (64 * GB, 32 * GB)


def test_each_gpu_counts_so_two_gpus_hold_a_checkpoint_that_one_does_not(monkeypatch):
    import psutil
    from brainscore_core import memory
    monkeypatch.setattr(psutil, 'virtual_memory', lambda: types.SimpleNamespace(total=16 * GB, available=8 * GB))
    monkeypatch.setattr(memory, 'get_host_available_memory', lambda: 8 * GB)
    _torch(monkeypatch, cuda=True, devices=2)
    assert downloads._memory() == (64 * GB, 48 * GB)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        downloads._check_checkpoint_memory('qwen3.6-27b', 40)
    with pytest.warns(UserWarning):
        downloads._check_checkpoint_memory('qwen3.6-27b', 55.6)       # more than free, less than total


class _Finder:
    """Gives the stand-in torch to an import of ``torch``; records each import."""

    def __init__(self, torch):
        self.torch, self.imported = torch, []

    def find_spec(self, name, path=None, target=None):
        import importlib.util
        return importlib.util.spec_from_loader(name, self) if name == 'torch' else None

    def create_module(self, spec):
        self.imported.append(spec.name)
        return self.torch

    def exec_module(self, module):
        pass


@pytest.mark.parametrize('size_gb, imports', [(40, True), (10, False)])
def test_torch_is_imported_only_for_a_size_over_the_free_host_memory(size_gb, imports, monkeypatch, host):
    finder = _Finder(_stand_in_torch(cuda=True))
    monkeypatch.delitem(sys.modules, 'torch', raising=False)
    monkeypatch.setattr(sys, 'meta_path', [finder] + sys.meta_path)
    total, _ = downloads._memory(size_gb * GB)
    assert (finder.imported == ['torch']) == imports and total == (88 if imports else 64) * GB
    sys.modules.pop('torch', None)


def test_without_torch_installed_a_large_size_counts_no_gpu(monkeypatch, host):
    class Refuse:
        def find_spec(self, name, path=None, target=None):
            if name == 'torch':
                raise ImportError('no torch')
    monkeypatch.delitem(sys.modules, 'torch', raising=False)
    monkeypatch.setattr(sys, 'meta_path', [Refuse()] + sys.meta_path)
    assert downloads._memory(40 * GB) == (64 * GB, 32 * GB)


def test_a_gpu_out_of_memory_error_during_a_run_becomes_the_memory_error(monkeypatch):
    import brainscore
    from tests.test_package.test_legacy_facade_scoring import _Extractor, _UnmarkedBenchmark
    torch = _torch(monkeypatch, cuda=True)

    class Benchmark(_UnmarkedBenchmark):
        def __call__(self, candidate):
            raise torch.cuda.OutOfMemoryError('CUDA out of memory. Tried to allocate 2.00 GiB')
    model = brainscore.BrainScoreModel('typed', region_layer_map={'IT': 'layer'},
                                       extractor={'vision': _Extractor()}, visual_degrees=8)
    with pytest.raises(CheckpointMemoryError, match='The GPU ran out of memory .* Next step') as raised:
        brainscore.score(model, Benchmark(), check_mem=False)
    assert isinstance(raised.value.__cause__, torch.cuda.OutOfMemoryError)


def test_without_a_loaded_torch_another_error_is_raised_as_it_is_and_torch_is_not_imported(monkeypatch):
    import brainscore
    monkeypatch.delitem(sys.modules, 'torch', raising=False)
    monkeypatch.setattr(sys, 'meta_path', [])        # an import of torch would fail
    with pytest.raises(ValueError, match='its own error'):
        try:
            raise ValueError('its own error')
        except ValueError as error:
            brainscore._raise_gpu_out_of_memory(error, 'b', 'm')
            raise
    assert 'torch' not in sys.modules

"""Local pre-flight for the shipped multi-gigabyte model checkpoints.

No network requests or prompts. Like ``brainscore.data.local``, a missing asset
raises instructions naming the source, destination, and next step. Managed
CI/EC2 runs can opt out with ``BRAINSCORE_SKIP_MODEL_DOWNLOAD_CHECK=1``.

Each pre-flight also compares the stated checkpoint size with the memory of the
machine, also for a checkpoint that is cached: larger than the total memory of
host and GPU together is refused, larger than their free memory is a warning.
"""

import json
import os
from pathlib import Path
import shutil
import sys
import warnings

from brainscore import LoadError


__all__ = ['SKIP_ENV', 'ModelDownloadRequired', 'hf_preflight', 'file_preflight']

SKIP_ENV = 'BRAINSCORE_SKIP_MODEL_DOWNLOAD_CHECK'


class ModelDownloadRequired(LoadError):
    """A large checkpoint needs downloading; the message explains how. A ``LoadError``, so a ``RuntimeError``."""


def _present(filename) -> bool:
    return isinstance(filename, (str, Path)) and Path(filename).is_file() \
        and Path(filename).stat().st_size > 0


def _memory(size: float = 0) -> tuple:
    """``(total, free)`` bytes of host and GPU memory together; each CUDA device counts. Apple GPUs share the host
    memory: one pool, counted once. torch is read when it is loaded, and imported when ``size`` is larger than the
    free host memory (the load needs torch then anyway); no torch means no GPU."""
    import psutil
    from brainscore_core.memory import get_host_available_memory
    total, free = psutil.virtual_memory().total, get_host_available_memory()
    torch = sys.modules.get('torch')
    if torch is None and size > free:
        try:
            import torch
        except ImportError:
            torch = None
    if torch is not None and torch.cuda.is_available():
        for device in range(torch.cuda.device_count()):
            device_free, device_total = torch.cuda.mem_get_info(device)
            total, free = total + device_total, free + device_free
    return total, free


def _check_checkpoint_memory(identifier: str, approximate_gb: float, *, loaded_as_stored: bool = False) -> None:
    """Compare the stated checkpoint size with the memory of the machine. Larger than the memory of host and GPU
    together is a warning: the size of a download is not the memory of the loaded model when the model converts
    its weights (another precision), loads a part, or places a part on the disk.

    ``loaded_as_stored=True`` states that the model's code loads the complete checkpoint at its stored precision,
    with no conversion and no offload to the disk: only then is a size larger than the total memory a refusal,
    ``brainscore_core.memory.MemoryError``. Larger than the free memory is always a warning, never a stop."""
    from brainscore_core.memory import MemoryError as CheckpointMemoryError
    size = approximate_gb * 1e9
    total, free = _memory(size)
    stated = f'{identifier}: the checkpoint is about {approximate_gb:.1f} GB'
    if size > total and loaded_as_stored:
        raise CheckpointMemoryError(
            f'{stated}, more than the total memory of this machine ({total / 1e9:.1f} GB of host and GPU memory '
            'together), and the model loads it as stored, so it cannot load here. Run it on a machine with more '
            'memory.')
    if size > total:
        warnings.warn(f'{stated}, more than the total memory of this machine ({total / 1e9:.1f} GB of host and GPU '
                      'memory together). The model can still load if it converts or offloads its weights; else the '
                      'load stops.', stacklevel=3)
    elif size > free:
        warnings.warn(f'{stated}, more than the free memory now ({free / 1e9:.1f} GB of host and GPU memory '
                      'together). The load can be slow or stop: close other programs first.', stacklevel=3)


def _require_download(identifier, source, destination, approximate_gb, relocate):
    if os.environ.get(SKIP_ENV) == '1':
        return
    destination = Path(destination).expanduser().absolute()
    # The cache may not exist yet. Check its filesystem without creating it.
    existing = destination.parent
    while not existing.exists():
        existing = existing.parent
    required_gb = approximate_gb * 1.1 + 1  # staging/metadata headroom
    try:
        free_gb = shutil.disk_usage(existing).free / 1e9
        disk_status = f'{free_gb:.1f} GB free; budget about {required_gb:.1f} GB.'
        if free_gb < required_gb:
            disk_status += ' Insufficient free disk for this estimate.'
    except OSError as error:
        disk_status = f'Could not check free disk: {error}.'
    raise ModelDownloadRequired('\n'.join([
        f'{identifier} (model weights) requires a download to',
        f'    {destination}',
        '',
        'Why you have to fetch it: pretrained weights are not shipped with Brain-Score.',
        f'Get it from: {source}',
        f'What to download: approximately {approximate_gb:.1f} GB of checkpoint files.',
        f'Free disk: {disk_status}',
        '',
        f'Then either populate the cache yourself, or set {SKIP_ENV}=1 and retry',
        'to allow the download without this check (including in CI/EC2).',
        f'To change the destination: {relocate}',
        'This is a disk estimate; the memory check compares the size with the memory of this machine.',
    ]))


def hf_preflight(identifier: str, repo_id: str, approximate_gb: float, *, revision: str | None = None,
                 loaded_as_stored: bool = False) -> dict:
    """Check local weights and return kwargs for every checkpoint loader.

    Fully cached weights load with ``local_files_only=True``: a new upstream
    revision cannot trigger an unannounced download. Config alone or a partial
    shard set does not count as cached. Sizes budget a full checkpoint, even
    when some shards are present; they are approximate, not remaining bytes.
    The opt-out restores the loaders' normal online behaviour and skips disk
    checks. It does not override Hugging Face's own offline settings.
    A pinned revision checks that snapshot rather than the cache's main ref,
    and is returned unchanged in the loader kwargs. The memory check
    (``_check_checkpoint_memory``) runs first, also with the opt-out.
    """
    _check_checkpoint_memory(identifier, approximate_gb, loaded_as_stored=loaded_as_stored)
    from huggingface_hub import constants, try_to_load_from_cache
    from transformers.utils import hub

    # Transformers 4 honours legacy overrides; 5 uses the Hub cache directly.
    cache = Path(getattr(hub, 'TRANSFORMERS_CACHE', constants.HF_HUB_CACHE))
    cache = cache.expanduser().absolute()
    kwargs = {'cache_dir': str(cache)}
    if revision is not None:
        kwargs['revision'] = revision
    if os.environ.get(SKIP_ENV) == '1':
        return kwargs

    def cached(filename):
        selection = {} if revision is None else {'revision': revision}
        return try_to_load_from_cache(repo_id, filename, cache_dir=cache, **selection)

    complete = False
    if _present(cached('config.json')):
        for weights in ('model.safetensors', 'pytorch_model.bin'):
            if _present(cached(weights)):
                complete = True
                break
            index = cached(weights + '.index.json')
            if not _present(index):
                continue
            try:
                shards = set(json.loads(Path(index).read_text())['weight_map'].values())
                complete = bool(shards) and all(_present(cached(s)) for s in shards)
            except (OSError, ValueError, KeyError, AttributeError, TypeError):
                complete = False
            if complete:
                break
    if complete:
        return {**kwargs, 'local_files_only': True}
    _require_download(
        identifier, f'https://huggingface.co/{repo_id}' + (f'/tree/{revision}' if revision else ''),
        cache / ('models--' + repo_id.replace('/', '--')), approximate_gb,
        'set HF_HUB_CACHE before starting Python (or TRANSFORMERS_CACHE if already set).',
    )
    return kwargs


def file_preflight(identifier: str, source: str, destination: Path,
                   approximate_gb: float, *, loaded_as_stored: bool = False) -> None:
    """Same guard for a checkpoint downloaded directly to a file."""
    _check_checkpoint_memory(identifier, approximate_gb, loaded_as_stored=loaded_as_stored)
    if not _present(destination):
        _require_download(
            identifier, source, destination, approximate_gb,
            'set HF_HOME or XDG_CACHE_HOME before starting Python.',
        )

# Large model downloads

The factory of a model decides whether the check runs, not the size of the model: a factory that calls `hf_preflight`
or `file_preflight` of `brainscore.model_helpers.downloads` looks in its local checkpoint cache before it downloads.
These factories call it: BLIP-2 OPT-2.7B, Qwen2.5-VL (`brainscore/models/qwen25_vl_3b`), Qwen2.5-0.5B-Instruct,
Qwen3.6-27B, V-JEPA 2 (`vjepa2-vitl`, `vjepa2-vitl-16f`), V-JEPA v1, and every model of the study in
`brainscore/models/umi_dev_models` (also the small `smolvlm2-256m_UMI-dev`). Their multimodal and ablation variants
do too; the random V-JEPA v1 variants also load a checkpoint before they make it random. A factory that calls
neither has no such check; the factories of Brain-Score 2.0 call neither.

First, a memory check compares the checkpoint size with the memory of the machine, also for a cached checkpoint
and also with the opt-out below. A size above the free memory, or above the total memory of host and GPU, gives a
warning. For a model that loads its checkpoint as stored (V-JEPA 2), a size above the total memory raises
`brainscore_core.memory.MemoryError`; that error then comes before the download error.

A cache that is empty or not complete raises `ModelDownloadRequired` before the first download. Like the message
for local data ([Data](../guides/data.md)), it names the model, why it needs the download, where to get it, where
it will land, and what to do next. It also reports the free disk of the cache filesystem and an approximate
budget: the full checkpoint size plus 10% and 1 GB of headroom. It never asks for terminal input, so a job with no
terminal fails at once and does not wait.

For a managed CI/EC2 run where the download is intended, set this before the load:

```bash
export BRAINSCORE_SKIP_MODEL_DOWNLOAD_CHECK=1
```

This skips the download check and the disk estimate, not the memory check; the loader then downloads what it needs. Hugging Face offline
settings still apply. Unset the variable to turn the check on again. Or fill the checkpoint cache yourself.

## Where the checkpoints go

Hugging Face destinations follow the cache configuration of the installed Transformers (`HF_HUB_CACHE`, `HF_HOME`,
`XDG_CACHE_HOME`, or the default `~/.cache/huggingface/hub`; a `TRANSFORMERS_CACHE` override takes precedence where
the installed Transformers version supports it). Set these before you start Python. The exact path that is checked
goes to the loaders. A complete cached weight set and config loads with `local_files_only=True`, processor loads
included, so an upstream revision cannot silently fetch new weights. Missing processor metadata may still need
local preparation or an explicit opt-out.

V-JEPA v1 uses `vjepa_v1/vitl16.pth.tar` under `HF_HOME`, else `XDG_CACHE_HOME`, else `~/.cache`. A checkpoint
that is there and not empty is used again.

## A file that is not on Hugging Face

A file that is not on Hugging Face is fetched with `brainscore.model_helpers.downloads.download(url, path, *,
name=None, expected_bytes=None, check=None, resume=False)`, as V-JEPA v1, THINGS EEG2, NSD and the brain map do.
[Extend UMI](../guides/extend.md#a-file-to-download) has an example. It:

- writes `<name>.part` and continues a cut download from its last byte;
- retries an attempt with no new byte after 5 s and 20 s; three attempts in a row with no new byte raise
  `RuntimeError`, and HTTP 401, 403, 404 and 410 are raised at once;
- runs `check(part)` and gives the file its final name only when it is complete: without a `check` that passes,
  only when all its bytes are of one version of the server's file and its whole size is proved;
- publishes nothing when the server contradicts a recorded size (`OSError` that names both sizes), and never
  writes a 206 that was not asked for;
- lets one caller write a target at a time: a second caller waits for the lock (`<name>.lock`), then returns the
  file of the first after its own check, with no request.

`resume=True` continues a part file of an earlier run (give a `check`); `resume='etag'` continues it only when the
server states the same strong ETag again.

## Sizes that the check uses

Approximate checkpoint sizes (decimal GB); each model of the study states its own in `download_gb` of
`brainscore/models/umi_dev_models/model_configs.json`:

| Checkpoint | GB | Basis |
| --- | ---: | --- |
| BLIP-2 OPT-2.7B | 15.5 | [Published weight shards](https://huggingface.co/Salesforce/blip2-opt-2.7b/tree/main); budgets one format, not both |
| Qwen2.5-VL-3B | 7.6 | [Published weight shards](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/tree/main), rounded up |
| Qwen2.5-VL-7B | 16.6 | [Published weight shards](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/tree/main) |
| Qwen2.5-0.5B-Instruct | 1.0 | [Published weights](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/main) |
| Qwen3.6-27B | 55.6 | [Published checkpoint](https://huggingface.co/Qwen/Qwen3.6-27B/tree/main) |
| V-JEPA v2 ViT-L | 1.3 | [Transformers weights](https://huggingface.co/facebook/vjepa2-vitl-fpc64-256/tree/main), excluding the original training checkpoint |
| V-JEPA v1 ViT-L | 5.2 | Approximate full [training checkpoint](https://github.com/facebookresearch/jepa#model-zoo), including optimizer state |

These are conservative budgets for a full download, not the exact bytes that a partial cache still needs. They can
drift with upstream files, and they exclude auxiliary audio towers, allocator memory and later benchmark assets.
Weights loaded in float16 do not halve a checkpoint stored in float32. Free disk does not prove that a model fits
in RAM or in accelerator memory.

The activation wrappers select CUDA, then MPS, then CPU. The check does not change placement or precision, also
for registrations that state float32. It does not show that an accelerator is supported or that the run fits.

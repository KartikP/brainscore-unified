# Large model downloads

The shipped BLIP-2, Qwen2.5-VL, Qwen2.5-0.5B-Instruct, Qwen3.6-27B, and V-JEPA factories check their local
checkpoint cache before downloading. This includes their multimodal and ablation
variants; even random V-JEPA v1 variants currently load a checkpoint before
randomizing it. Smaller models and legacy domain factories keep their existing
loading behaviour.

A cold or partially populated cache raises `ModelDownloadRequired` before the
first download. Like the message for local data ([Data](../guides/data.md)), it names
the model, why it needs fetching, where to get it, where it will land, and how to
proceed. It also reports free disk on the cache filesystem and an approximate
budget: the full checkpoint size plus 10% and 1 GB of headroom. It never prompts
for terminal input, so headless jobs fail immediately rather than hanging.

For a managed CI/EC2 run where downloading is intended, set this before loading:

```bash
export BRAINSCORE_SKIP_MODEL_DOWNLOAD_CHECK=1
```

This bypasses both the opt-in and the disk estimate and restores the existing
loader behaviour. Hugging Face offline settings still apply. Unset the variable
to restore the guard. Alternatively, populate the checkpoint cache yourself.

Hugging Face destinations follow the installed Transformers cache configuration
(`HF_HUB_CACHE`, `HF_HOME`, `XDG_CACHE_HOME`, or the default
`~/.cache/huggingface/hub`; a `TRANSFORMERS_CACHE` override takes precedence where
supported by the installed Transformers version). Set these before starting
Python. The exact path checked is passed to the loaders. A complete cached
weight set and config loads with
`local_files_only=True`, including processor loads, so an upstream revision
cannot silently fetch new weights. Missing processor metadata may still need
preparing locally or an explicit opt-out.

V-JEPA v1 uses `vjepa_v1/vitl16.pth.tar` under `HF_HOME`, otherwise
`XDG_CACHE_HOME`, otherwise `~/.cache`. Its existing nonempty checkpoint is reused.

A file that is not on Hugging Face is fetched with `brainscore.model_helpers.downloads.download(url, path, *,
name=None, expected_bytes=None, check=None, resume=False)`, as V-JEPA v1, THINGS EEG2, NSD and the brain map do. It
writes `<name>.part`, continues a cut download from its last byte, retries an attempt with no new byte after 5 s and
20 s, runs `check(part)` and gives the file its final name only when it is complete: without a `check` that passes,
only when all its bytes are of one version of the server's file and its whole size is proved. A recorded size that
the server contradicts publishes nothing (`OSError` that names both sizes), and a 206 that was not asked for is never
written. One caller writes a target at a time: a second caller waits for the lock (`<name>.lock`), then returns the
file of the first after its own check, with no request. HTTP 401, 403, 404 and 410 are
raised at once; three attempts in a row with no new byte raise `RuntimeError`. `resume=True` continues a part file
of an earlier run (give a `check`); `resume='etag'` continues it only when the server states the same strong ETag
again. [Extend UMI](../guides/extend.md#a-file-to-download) has an example.

Approximate checkpoint sizes used by the guard (decimal GB):

| Checkpoint | GB | Basis |
| --- | ---: | --- |
| BLIP-2 OPT-2.7B | 15.5 | [Published weight shards](https://huggingface.co/Salesforce/blip2-opt-2.7b/tree/main); budgets one format, not both |
| Qwen2.5-VL-3B | 7.6 | [Published weight shards](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/tree/main), rounded up |
| Qwen2.5-VL-7B | 16.6 | [Published weight shards](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/tree/main) |
| Qwen2.5-0.5B-Instruct | 1.0 | [Published weights](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/main) |
| Qwen3.6-27B | 55.6 | [Published checkpoint](https://huggingface.co/Qwen/Qwen3.6-27B/tree/main) |
| V-JEPA v2 ViT-L | 1.3 | [Transformers weights](https://huggingface.co/facebook/vjepa2-vitl-fpc64-256/tree/main), excluding the original training checkpoint |
| V-JEPA v1 ViT-L | 5.2 | Approximate full [training checkpoint](https://github.com/facebookresearch/jepa#model-zoo), including optimizer state |

These are conservative full-download budgets, not exact remaining bytes for a
partial cache. They can drift with upstream files and exclude auxiliary audio
towers, allocator memory, and later benchmark assets. Loading weights in float16
does not halve a checkpoint stored in float32. Disk availability does not prove
that a model fits in RAM or accelerator memory.

The current activation wrappers already select CUDA, then MPS, then CPU. This
guard leaves placement and precision unchanged, including explicit float32
registrations; it does not claim to validate accelerator support or runtime fit.

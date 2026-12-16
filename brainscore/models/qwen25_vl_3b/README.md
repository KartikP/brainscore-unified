# Qwen2.5-VL precision configurations

`qwen2.5-vl-3b-bf16` loads Qwen/Qwen2.5-VL-3B-Instruct in bfloat16 at revision
`66285546d2b821cf421d4f5eb2576359d3770cd3`. Load it with
`brainscore.load_model('qwen2.5-vl-3b-bf16')`.

`qwen2.5-vl-3b`, `qwen2.5-vl-7b` and their `-vwfa` variants load in float16, with
their own checkpoint selection, cache identifiers and behavior.
The BF16 registration has its own model and extraction-cache identity. It
declares the base 3B model's channels; it does not enable VWFA interventions.

## Why a separate registration

On two 2048 by 3072 RGB images on Apple MPS with SDPA attention, native Hugging
Face and UMI reproduce the same float16 failure on one image: the final visual
block's down-projection overflows before the merger propagates NaNs into the
language network. The BF16 control remains finite; the measured projection
magnitude of 75,776 exceeds float16's maximum of 65,504. The checkpoint declares
bfloat16, while the float16 registration explicitly narrows it to float16.

Changing precision can change valid answers too. A separate identifier keeps the
scores and cached recordings of the float16 registration reproducible. These two images do not show that
benchmark scores, CUDA, every backend, or every future stimulus are free of the failure.

## Provenance and resources

Each BF16 response includes checkpoint/revision, weight-shard SHA-256 hashes,
effective dtype/device, Torch/Transformers versions, image-processor settings,
and generation configuration. Assemblies carry this in `attrs['provenance']`;
StreamEvents also carry it in `meta['provenance']`. The metadata decorator
delegates channels, tasks, resets and participation to the original subject.
It shares assembly values and does not normalize, clip or replace NaNs.
Weight hashes are computed once at load time, with bounded read buffers.

BF16 and FP16 both use two bytes per weight. This change addresses numerical
range, not model memory use: the full-resolution two-image diagnostic reached
roughly 28 GiB of physical memory. Run only one model copy
and use an appropriate explicit memory budget.

## Two-image registration check

On the same two original-resolution images (MPS, SDPA, Torch 2.13.0, Transformers 4.57.6), native
generation, UMI behavior only, UMI behavior with all five neural regions, and an Experiment with
saved replay artifacts returned identical answers and generated token IDs, with equal input tensors
and generation settings. All observed activations and saved neural arrays were finite, and the 24
saved assemblies kept the BF16 identifier, revision, dtype, device and weight-shard hashes. The run
peaked at 21.03 GiB of physical memory.

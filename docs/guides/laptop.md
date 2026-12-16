# Scores on a laptop

This page gives measured runs on a cloud machine with 4 CPUs and 16 GB of memory, no GPU (Linux), a stand-in for a
laptop. The machine had no credentials: no AWS key, no role, no token. Each pair ran in a new process with a new,
empty home folder, so the download column is all that the pair fetched. Use these figures to choose a first pair
for your own machine; they are not limits that the code checks.

## How to read the columns

- **Result**: the value of `float(score)`, or the reason that the pair gives no value. N/A is the result of a pair
  that does not fit (see [Score a model](score_a_model.md#when-there-is-no-score)): the value is NaN.
- **Wall time**: the time of the process of the pair, from start to end: imports, downloads and the score.
- **Peak memory**: the largest resident memory (RSS) of that process.
- **Download**: the size of the files (model weights and data) that the pair wrote into the empty home.

## Pairs that run on 16 GB with no GPU

| Kind | Model | Benchmark | Result | Wall time | Peak memory | Download |
|---|---|---|---|---|---|---|
| closed loop | the random-move subject of [Score a model](score_a_model.md#no-download-check-your-install) (seed 0) | `GridGame-reach-5x5` | 0.5333 | 45 s | 0.2 GB | 0 |
| text | `distilgpt2` | `Futrell2018-pearsonr` | 0.4113 | 14 min | 2.6 GB | 0.36 GB |
| text | `gpt2-small` | `Pereira2018.243sentences-ridge` | 0.8353 | 84 s | 2.2 GB | 0.61 GB |
| behavior | `alexnet` | `Geirhos2021colour-top1` | 0.8641 | 8.2 min | 1.3 GB | 0.39 GB |
| neural, public data | `alexnet` | `MajajHong2015public.IT-pls` | 0.4118 | 6.0 min | 2.1 GB | 0.79 GB |
| neural, public data | `random-vit-b-32` | `MajajHong2015public.IT-pls` | 0.1039 | 13.6 min | 5.0 GB | 0.93 GB |

Three values agree with the stored reference values: `gpt2-small` on Pereira2018 (0.8353), `alexnet` on Geirhos2021
colour (0.864) and `random-vit-b-32` on MajajHong2015 public IT (0.10387, made on a GPU).

## Pairs that give no value, and why

| Model | Benchmark | Result | Wall time | Peak memory | Download |
|---|---|---|---|---|---|
| `chance-baseline` | `GridGame-reach-5x5` | N/A: no `motor` output | 2 s | 0.2 GB | 0 |
| `alexnet` | `Futrell2018-pearsonr` | N/A: takes no `text` | 110 s | 1.2 GB | 0.25 GB |
| `alexnet` | `Hebart2023-match` | N/A: task type `odd_one_out` states no response | 88 s | 2.6 GB | 0.82 GB |
| `alexnet` | `Rajalingham2018-i2n` | refused: private data (403) | 9 s | 1.3 GB | 0.40 GB |
| `pixels` | `MajajHong2015public.IT-pls` | refused by the memory check: the estimated total peak is above the 15.8 GB available | 12 s | 0.8 GB | 0.43 GB |

- **Not applicable**: the model cannot give what the benchmark asks. The `alexnet` x `Futrell2018-pearsonr` pair
  downloaded the model weights (0.25 GB) before it gave the answer.
- **Private data**: a hosted file that refuses the request (403) is private. The load fails with
  `brainscore.LoadError`, which names the refused part and says whether a local build exists (see
  [Data](data.md#datasets-in-the-unified-package)).
- **Memory check**: before the run, `score` estimates the total peak memory of the benchmark (the process, the kept
  activations and the metric) and refuses a pair when that estimate is above the available memory. The estimate
  uses heuristic factors and can be too high, so a refusal is not a measured shortage. `pixels` gives the image
  pixels as its features, so its features are wide: in a second run with `BRAINSCORE_REGIONS_PER_PASS=one` (14 s),
  the estimate for the PLS metric alone was 14.9 GB. Run that pair on a machine with more memory, or, if you judge
  the estimate too high, pass `check_mem=False` to `score`, as the refusal text says.

## Float16 models on a CPU

The same machine loaded three float16 models and gave each one image. The run used two settings: `timm` was
installed for `pnasnet_large_halfPrecision`, and `BRAINSCORE_SKIP_MODEL_DOWNLOAD_CHECK=1` was set. Without that
variable, the download check stops the two large models in a process with no terminal (see
[model downloads](../reference/model_downloads.md)). MPS (Apple silicon) is not verified.

| Model | Load | One image | Peak memory | Download | Note |
|---|---|---|---|---|---|
| `pnasnet_large_halfPrecision` | 55 s | answered | 1.7 GB | 0.35 GB | the full `MajajHong2015public.IT-pls` is then refused by the memory check (estimate 39.6 GB) |
| [`qwen2.5-vl-3b`](../../brainscore/models/qwen25_vl_3b/README.md) | 84 s | answered in 27 s | 11.9 GB | 7.5 GB | |
| `blip2-opt-2.7b` | 6.4 min | answered, 38.6 s for each image | 15.6 GB | 15.0 GB, and a 9.8 GB ImageNet file for its 1,024-image pass | not usable on a CPU: the pass did not end in 150 min |

## Larger benchmarks

`Gifford2022-EEG-things-3000`, the small form of the THINGS EEG2 benchmark, needs 11.4 to 11.9 GB of host memory
for `alexnet` and `pixels` on a large machine. For `random-vit-b-32` it needs 94.6 GB with the activation store on.
The benchmark turns the store off when the response comes in parts of layers, and keeps it on for one part only when
5 copies of the response fit in memory. On this machine (16 GB, no GPU): `random-vit-b-32` 0.044640 in 12 parts with
the store off, 127 min, 12.6 GB peak; `alexnet` 0.237667 with the store on, 78 min, 13.1 GB peak. A later run of the
same model and stimuli in parts computes the model passes again. See
[its README](../../brainscore/benchmarks/gifford2022/README.md#the-small-form).
It reads the data of the full form. Brain-Score hosts them for its organization only; without that access, build
them first with `python -m brainscore.data package things-images --accept-licence` (the THINGS images), then
`python -m brainscore.data package things-eeg2` (the EEG files). The
[data README](../../brainscore/data/things_eeg2/README.md#rebuild) states the source, the terms and the disk space.

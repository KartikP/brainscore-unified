# lfm3-omni-2b

`LiquidAI/LFM3-Omni-2B` at revision `c01718a568e53ae936e6b5e1ff5ab2de7d7f388b` (2.17B parameters, bf16; not
gated). Licence: LFM Open License v1.0. It is used here for research. The model runs its own code from the same
revision (`trust_remote_code`): a vision encoder (14 layers), an audio encoder (17 layers) and a language model of
24 layers (width 2048) that mixes short convolutions and attention. Its processor also loads the speech codec of
the same revision (`audio_tokenizer/`); no speech is generated here.

## Environment (its own; the install guide, "A model with its own environment")

The model code needs transformers 5.20.2 or later (the model card). Version 5.20.2 is inside the packages' bound
(`transformers>=4.57,<6`), so no bound changes. transformers 5 imports torchaudio for every model, so torchaudio
must be the build of the environment's torch (2.6.0); the processor imports `torchcodec` (0.2.1, the release for
torch 2.6).

`requirements.txt` states these three; the load checks them and refuses another version before any download, with
the command below. `requirements.lock` holds transformers at one version (5.20.2) and the rest of the environment
it ran in, each version with the sha256 of every file PyPI holds for it; the last step installs only torchaudio and
torchcodec, which are builds for one torch build and are stated with one exact version, so nothing the lock holds
is resolved again. From the coordinated environment, one command makes the
environment on top of it:

```bash
python -m venv --system-site-packages ~/.brain-score/environments/lfm3_omni && \
  ~/.brain-score/environments/lfm3_omni/bin/python -m pip install --no-deps --require-hashes -r brainscore/models/lfm3_omni/requirements.lock && \
  ~/.brain-score/environments/lfm3_omni/bin/python -m pip install --no-deps torchaudio==2.6.0 \
    --index-url https://download.pytorch.org/whl/cu124 && \
  ~/.brain-score/environments/lfm3_omni/bin/python -m pip install --no-deps torchcodec==0.2.1 \
    --index-url https://download.pytorch.org/whl/cu124     # cu124: the build of your torch (cu124, cpu, ...)
~/.brain-score/environments/lfm3_omni/bin/python <your script>      # the coordinated environment is not changed
```

- The last two steps take the builds from the PyTorch index of your torch's build (the load's refusal names it: the
  tag after `+` of the installed torch, for example `cu124` or `cpu`); on macOS, where torch has no tag, leave out
  `--index-url` (PyPI). The load refuses a torchaudio of another build than torch.
- Where each build is (the index listings, read on 2026-12-03, Python 3.11): `whl/cu124` holds torchaudio
  2.6.0+cu124 (Linux x86_64, Windows) and torchcodec 0.2.1+cu124 (Linux x86_64 only); `whl/cpu` holds torchaudio
  2.6.0+cpu (Linux x86_64, Windows) and torchcodec 0.2.1 (Linux x86_64, macOS arm64); PyPI holds torchaudio 2.6.0
  and torchcodec 0.2.1 for macOS arm64 and Linux x86_64. So the command works on Linux with CUDA 12.4 or CPU and
  on macOS; on Windows no torchcodec 0.2.1 build exists, and its step fails by name. The run of 2026-11-28 took
  torchcodec 0.2.1 from PyPI (no build tag); the plugin passes decoded frames, so torchcodec decodes nothing.
- This environment is used only for this plugin: score other models from the coordinated environment.
- If transformers 5.x needs a newer torch than the environment has, stop: that is a larger change.
- Each score states the stated environment in its registration (`stated_environment`: the plugin, the lines of
  `requirements.txt`, the installed version of every package of the two files and of the scoring stack, and
  `differs_from_lock`, each installed version that is not the locked one) and the environment fingerprint in
  `software`. Scores from this environment sit outside the bit-for-bit reference table.
- Run on 2026-11-28 in such an environment on top of the reference environment (transformers 5.20.2, torchcodec
  0.2.1, and torchaudio 2.6.0+cu124 from the PyTorch index, because the reference environment's own torchaudio
  does not load with its torch); the reference environment was not changed. torchcodec finds no FFmpeg libraries
  there; the plugin passes decoded frames, so it is not used. A scan gives 196 picture tokens (4 groups of 2
  frames) and 19 sound tokens; 0.095 s a scan at batch 1 on an L40S, peak 4.5 GB.

## Inputs and declarations

- Inputs: `vision:video`, `audio`, `text`, `vision:image` and `instruction`. None is required.
- A clip gives 8 frames, evenly spaced, passed as decoded frames with their metadata (`fps = 8 / 1.49`,
  `do_sample_frames=False`), so the processor does not sample again (its default is 2 frames a second, at least 4).
  The frames go in groups of two, each with its time stamp. With the sound (`use_audio_in_video=True`), the sound of
  each group follows it.
- Without a sound, the row is the clip alone; without a clip, the sound alone.
- Sound: a mono 16 kHz WAV. Another rate is refused.
- Text of a recording: `<|startoftext|><|im_start|>user\n<|video|><|audio|><|im_end|>\n<|im_start|>assistant\n<think></think>`,
  with no system turn. The empty thinking block is what the model's template writes.
- Regions: `V1`, `V4`, `IT` and `A1` are all language-model layers after the point where the clip and the sound
  meet, so each states both inputs (rule 2.5). `A1` reads the sound tokens: a request for `A1` without sound is
  refused before any pass. A session with a sound alone records `A1`; one that asks for `V1`, `V4` or `IT` is refused when it starts.
- Written answers: `behavior:choice`, `behavior:rating`, `behavior:text` from the reply, through the model's own
  `generate` (`generation_mode='text'`) on the inputs of the shared chat parts, greedy unless the task states its
  settings; the log probability of each option, `behavior:probabilities` (softmax) and `behavior:rt` from the
  likelihood of the shared chat parts. Each answer lists text, pictures and clips as its inputs, so a sound-only
  request for an answer is N/A in pre-flight.

## Recorded layers (one pass a row)

- Language-model states `embed` and `layers.0` to `layers.23`. Each is pooled three ways: `/picture`, `/sound`,
  `/last`.
- Encoder layers `vision_tower.layers.{0,4,9,13}/mean` and `audio_encoder.lfm.layers.{0,5,11,16}/mean`.
- Token counts of each row: `tokens/picture`, `tokens/sound`.

## Layer rule (fixed before any run)

The rule of `qwen2_5_omni` (README there), with N=24: `V1` the 4 vision-encoder layers, `embed` and layers 0-7;
`V4` 8-15; `IT` 16-23; `A1` the 4 audio-encoder layers, `embed` and all layers (sound pool). If the rule picks an
encoder layer for `A1`, `A1` states `audio` alone.

Selection result (2026-11-28; median r, one band each; `embed/last` and `layers.0/last` are constant and were
skipped): `V1` `layers.5/last` 0.163, `V4` `layers.12/last` 0.166, `IT` `layers.16/last` 0.163, `A1`
`layers.8/sound` 0.145 (a language-model layer, so `A1` states both inputs). The best encoder layers:
`vision_tower.layers.9/mean` 0.121, `audio_encoder.lfm.layers.11/mean` 0.114.

## Scores (2026-11-28; one participant, 10 films, raw median r, exploratory)

- Algonauts2025-friends-sub01-video-audio 0.14261; Algonauts2025-friends-sub01-video 0.12476. The bands from the saved
  layers through `score_banded` equal both values bit for bit.
- Geirhos2021edge-top1 0.8563 (chance-baseline 0.0625); Futrell2018-pearsonr 0.3013.

## Limits

- The frames of every clip are placed in time as if the clip lasted 1.49 s (`CLIP_SECONDS`, one Friends scan, the
  clips the region map was chosen on); a clip of another length gets the same time positions.
- Its scores come from its own environment, so they are outside the bit-for-bit reference table (the `Limit:`
  sentence of `stated_environment`, `brainscore/model_helpers/provenance.py`).
- A session with a sound alone that asks for `V1`, `V4` or `IT` is refused when it starts, before any pass: an
  error, not N/A. These regions state the clip and the sound (rule 2.5), so pre-flight lets it through.
- One row a pass: the batch test of this model has not run.
- No context: a row has no context from the rows before it.
- Pooled layer names are recording addresses only.
- No speech output: the catalog has no speech output channel.

## Not wired (stated limits)

- A written answer with sound: the shared chat parts refuse a sound part.
- A picture alone to the regions: the layers are chosen on films; a picture map needs its own selection.
- The `language_system` region: no layer was chosen on language data.
- The intervention part: the pooled names are not module addresses.
- Screen acts: the coordinate grid of this model is not measured.

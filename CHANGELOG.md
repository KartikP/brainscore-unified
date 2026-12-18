# Changes

This file lists each change of a public name, of behavior, of a score or of an installed version after the first
beta version. The pull request that makes the change adds its line here.

During the beta, the features under "Experimental" in
[Features](docs/reference/features.md#experimental-usable-but-interfaces-may-change) and the name "UMI" can still change.
Any other change of a public name, of behavior or of the score of an existing pair is a bug, unless it is listed here.

## Unreleased

- Algonauts 2027: one model score on the released data is verified for `Algonauts2027-fMRI-shinobi-cortex` (0.25037, against
  0.25032 from an independent run of the development kit's code). The scores of the two Mario benchmarks can still change.
  See the [benchmark page](brainscore/benchmarks/algonauts2027/README.md#verified-model-score).

## 0.3.0rc1 (2026-12-16)

The first beta version. It installs with the commits of [`install/peer-revisions.json`](install/peer-revisions.json)
(core `e99adb55`, vision `172a0e3b`, language `1b83b499`) and transformers 5.27.1.

Known limits:

- The scores of the [Algonauts 2027 benchmarks](brainscore/benchmarks/algonauts2027/README.md) can still change until
  a model score on the released data is verified.
- The vision models `efficientnet-b7` (a layer that it names is absent) and `convnext_tiny_imagenet1k_HAND` (its weights
  are no longer at their address) do not work.
- The wrapper of vision-language models for video gives wrong time labels to the recorded regions of a clip that is
  shorter than its sampling interval ([issue 149](https://github.com/KartikP/brainscore-unified/issues/149)).

# V-JEPA v1 backbone

This directory contains code adapted from Meta's
[facebookresearch/jepa](https://github.com/facebookresearch/jepa).
Copyright (c) Meta Platforms, Inc. and affiliates.

The upstream code is licensed under **CC BY-NC 4.0**. See LICENSE in this
directory. It is not covered by a prospective MIT license for UMI-owned code.

The license text was retrieved from upstream revision
`51c59d518fc63c08464af6de585f78ac0c7ed4d5`. This identifies the license source,
not a verified match for every vendored source file.

UMI introduced this subset in commit `78fa044`. Exact upstream source revision
and a complete list of local modifications still need verification under
brain-score/unified-model-interface#67. Checkpoint terms are reviewed separately.

Local modifications recorded in this directory:
- Rewrote upstream imports to package-relative imports.
- Pruned unreachable definitions not used by the ViT-L/16 encoder:
  `CrossAttention` and `CrossAttentionBlock` (`modules.py`),
  `get_1d_sincos_pos_embed` (`pos_embs.py`),
  `repeat_interleave_batch` (`tensors.py`), and
  `vit_tiny`, `vit_small`, `vit_base`, `vit_huge`, `vit_giant`, `vit_gigantic`
  (`vision_transformer.py`, along with the `vit_huge`/`vit_giant` re-exports in `__init__.py`).

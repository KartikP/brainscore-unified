"""
Qwen2.5-VL-3B registered as a BrainScoreModel -- a true VLM where the vision
encoder feeds into a causal language model.

Uses VLMVisionWrapper for the vision path (it handles Qwen's flattened-patch
layout with image_grid_thw metadata) and TextWrapper for the text path
(causal mode with last aggregation). Both are class-based, cached via
@store_xarray, and symmetric in their calling convention.

Architecture:
  model.visual.blocks.{0-31}          -- 32 vision transformer blocks
  model.language_model.layers.{0-35}  -- 36 decoder layers

Region layer paths are relative to each wrapper's sub-model root:
  vision paths    → relative to qwen_model.model.visual
  language paths  → relative to qwen_model.model.language_model
"""

import hashlib
import json
from pathlib import Path
from typing import List, Optional

import torch
from PIL import Image

from brainscore import BrainScoreModel, CompositeSelector
from brainscore_core.contract import Subject
from brainscore_core.responses import Choice
from brainscore_core.hf_compat import pin_image_processor


REGION_LAYER_MAP = {
    # Vision regions -- relative to model.visual (VLMVisionWrapper root)
    'V1': 'blocks.2',
    'V2': 'blocks.6',
    'V4': 'blocks.14',
    'IT': 'blocks.28',
    # Language region -- relative to model.language_model (TextWrapper root)
    'language_system': 'layers.28',
}

# The region cortex: every k-th block of the vision part, at most 12 (the rule of the study models);
# of the 32 blocks of the vision tower (the same in every size), every 3rd. No layer of the merger
# or of the decoder. Each band is the MLP hidden layer of its block (owner, 2026-12-08): the MLP is
# gated, and its hidden layer is the product of the two branches, the input of ``down_proj``; a module
# ``mlp.hidden`` holds it (``add_mlp_hidden_modules``).
CORTEX_LAYERS = tuple(f'blocks.{i}.mlp.hidden' for i in range(2, 32, 3))
CORTEX = CompositeSelector(tuple((layer, None) for layer in CORTEX_LAYERS), modality='vision')

# A declared search population, not an independently validated brain mapping.
# Unit selectivity is determined by the benchmark's real/pseudo localizer.
VWFA_LAYER = 'blocks.28'
ABLATION_VARIANT = 'qwen2.5-vl-3b-vwfa'

# Sizes share the vision tower (32 blocks, so the vision regions are the same)
# and differ in the decoder. The 7B language layer is provisional: ~2/3 of its
# 28 decoder layers, as layers.28 is for the 3B's 36.
SIZES = {
    'qwen2.5-vl-3b': ('Qwen/Qwen2.5-VL-3B-Instruct', 7.6, 'layers.28'),
    'qwen2.5-vl-7b': ('Qwen/Qwen2.5-VL-7B-Instruct', 16.6, 'layers.18'),
}
VARIANTS = {f'{size}-vwfa': size for size in SIZES}
BF16_IDENTIFIER = 'qwen2.5-vl-3b-bf16'
# The statement of behavior:probabilities for each choice of the builder: the readout gives
# them natively; the likelihood derives them by softmax.
PROBABILITY_PARTS = {'readout': 'readout', 'likelihood': ('likelihood', 'softmax')}
BF16_REVISION = '66285546d2b821cf421d4f5eb2576359d3770cd3'


def _bf16_provenance(model, processor, download):
    import transformers
    from transformers.utils.hub import cached_file

    hf_id = SIZES['qwen2.5-vl-3b'][0]
    def cached(filename):
        return Path(cached_file(hf_id, filename, revision=BF16_REVISION,
                    cache_dir=download.get('cache_dir'), local_files_only=True))

    index = json.loads(cached('model.safetensors.index.json').read_text())
    hashes = {}
    for filename in sorted(set(index['weight_map'].values())):
        digest = hashlib.sha256()
        with cached(filename).open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(block)
        hashes[filename] = digest.hexdigest()
    return {
        'identifier': BF16_IDENTIFIER, 'checkpoint': hf_id, 'revision': BF16_REVISION,
        'weights_sha256': hashes, 'dtype': str(model.dtype), 'device': str(model.device),
        'torch': torch.__version__, 'transformers': transformers.__version__,
        'image_processor': processor.image_processor.to_dict(),
        'generation_config': model.generation_config.to_dict(),
        'reply_generation': {'max_new_tokens': 64, 'do_sample': False},
    }


def _make_answer(qwen_model, qwen_processor, max_new_tokens: int = 8):
    """Create a generation callable for instruction-following behavioral
    tasks. Used by BrainScoreModel when TaskContext carries an
    ``instruction`` (not just fitting_stimuli).

    Signature (the ``answer`` part of BrainScoreModel):
        fn(stimulus_row, instruction, label_set) -> the generated text
    """
    from brainscore.model_helpers.api_behavioral import row_parts
    device = next(qwen_model.parameters()).device

    def generate(stimulus_row, instruction: str, label_set: List[str]) -> str:
        # The row's picture, then its text (before the instruction and the directive).
        image_column, text_column = row_parts(stimulus_row, 'Qwen2.5-VL answer')
        text = (f'{instruction} ' if instruction else '') + Choice(label_set).directive()
        if text_column:
            text = f'{stimulus_row[text_column]}\n\n{text}'
        content, images = [], None
        if image_column:
            images = [Image.open(stimulus_row[image_column]).convert('RGB')]
            content.append({'type': 'image', 'image': images[0]})
        content.append({'type': 'text', 'text': text})
        messages = [{'role': 'user', 'content': content}]
        prompt = qwen_processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        inputs = qwen_processor(
            text=[prompt], images=images, return_tensors='pt', padding=True,
        ).to(device)

        with torch.no_grad():
            generated = qwen_model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )

        # Strip the prompt tokens, decode the tail
        input_len = inputs['input_ids'].shape[1]
        response_ids = generated[0, input_len:]
        # The generated text, exactly: BrainScoreModel parses it with core's Choice.parse.
        return qwen_processor.tokenizer.decode(response_ids, skip_special_tokens=True)

    return generate


def load_qwen(identifier: str, size: str):
    """A Qwen2.5-VL of ``size`` (``SIZES``), on one device, and its processor (image part pinned).

    The one load of the family: float16, or bfloat16 at ``BF16_REVISION`` for
    ``BF16_IDENTIFIER``. ``identifier`` names the registration in the download
    check. Returns the model, the processor and the download settings.
    """
    bf16 = identifier == BF16_IDENTIFIER
    hf_id, download_gb, _ = SIZES[size]
    from brainscore.model_helpers.downloads import hf_preflight
    selection = {'revision': BF16_REVISION} if bf16 else {}
    download = hf_preflight(identifier, hf_id, download_gb, **selection)
    if bf16:
        download = {**download, 'revision': BF16_REVISION}

    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    qwen_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        hf_id,
        torch_dtype=torch.bfloat16 if bf16 else torch.float16,
        **download,
    )
    # Pin the image-processor implementation: transformers 5 rebinds the class
    # names, moving the default from PIL to torchvision and shifting pixels.
    # The whole model on one device: the 7B's output head is not tied to its
    # input embeddings, so moving the towers alone would leave it behind.
    from brainscore.model_helpers.device import select_device
    qwen_model = qwen_model.to(select_device())
    add_mlp_hidden_modules(qwen_model.model.visual)
    qwen_processor = AutoProcessor.from_pretrained(hf_id, **download)
    qwen_processor = pin_image_processor(qwen_processor, hf_id, **download)
    return qwen_model, qwen_processor, download


def add_mlp_hidden_modules(visual) -> None:
    """Give the gated MLP of each vision block its hidden layer as a module ``hidden``: the forward becomes
    ``down_proj(hidden(act_fn(gate_proj(x)) * up_proj(x)))``, with ``hidden`` an identity, so every value of the model
    stays the same (a test compares the outputs) and a hook can record the product of the two branches. The forward is
    a method bound to its module (``types.MethodType``), so a deep copy computes with its own modules."""
    import types
    for block in visual.blocks:
        block.mlp.hidden = torch.nn.Identity()
        block.mlp.forward = types.MethodType(_gated_mlp, block.mlp)


def _gated_mlp(self, x):
    """The forward of a gated MLP with its hidden layer as a module."""
    return self.down_proj(self.hidden(self.act_fn(self.gate_proj(x)) * self.up_proj(x)))


def picture_extractor(qwen_model, qwen_processor, identifier: str):
    """The picture extractor of every Qwen2.5-VL registration: the visual tower, ``<identifier>-vision``."""
    from brainscore.model_helpers.vlm_vision_wrapper import VLMVisionWrapper
    # VLMVisionWrapper handles Qwen's flattened-patch layout by default
    # (image_grid_thw segments the patches back to images).
    return VLMVisionWrapper(model=qwen_model.model.visual, processor=qwen_processor,
                            identifier=f'{identifier}-vision')


def text_extractor(qwen_model, qwen_processor, identifier: str):
    """The text extractor of every Qwen2.5-VL registration: the language model (causal; the last token, with the
    attention mask for padded batches), ``<identifier>-text``."""
    from brainscore.model_helpers.text_wrapper import TextWrapper
    return TextWrapper(model=qwen_model.model.language_model, tokenizer=qwen_processor.tokenizer,
                       identifier=f'{identifier}-text')


def answering_parts(qwen_model, qwen_processor) -> dict:
    """The answering parts of every Qwen2.5-VL registration: ``answer`` (its generate() for a plain Choice, as
    for ROAR), ``reply`` and ``likelihood`` (ratings, written answers, implied probabilities)."""
    from brainscore.model_helpers.replies import chat_parts
    reply, likelihood = chat_parts(qwen_model, qwen_processor)
    return {'answer': _make_answer(qwen_model, qwen_processor), 'reply': reply, 'likelihood': likelihood}


def get_model(identifier: str, *, probabilities: Optional[str] = None) -> Subject:
    """The registration ``identifier``. ``probabilities`` is the part that gives
    ``behavior:probabilities`` (and, by the link, ``behavior:rt``): ``'readout'`` (fitted on
    the task's fitting stimuli) or ``'likelihood'`` (the softmax of the option likelihoods).
    The registry passes it for each registration; ``None`` takes the same choice: the
    likelihood for a variant with the word-form region, else the readout.

    Limit: the model imports NodeKit's act policy from its harness
    (``brainscore.harnesses.nodekit.policy``), against Contract Rules 3.8; the redesign of the act
    outputs removes this import."""
    if probabilities is None:
        probabilities = 'likelihood' if identifier in VARIANTS else 'readout'
    bf16 = identifier == BF16_IDENTIFIER
    size = 'qwen2.5-vl-3b' if bf16 else VARIANTS.get(identifier, identifier)
    assert size in SIZES, identifier
    language_layer = SIZES[size][2]

    qwen_model, qwen_processor, download = load_qwen(identifier, size)
    vision_wrapper = picture_extractor(qwen_model, qwen_processor, identifier)

    text_wrapper = text_extractor(qwen_model, qwen_processor, identifier)
    # The format a session requests selects the part that answers it (the statement below); there is no
    # fallback to another part.
    answering = answering_parts(qwen_model, qwen_processor)
    # Acts: a task on a screen through NodeKit's act policy, the grid game through build_api_policy, both by the reply.
    # The model takes no clips (above), so a screen task gives it the last screen only.
    from brainscore.harnesses.nodekit.policy import act_policy
    from brainscore.model_helpers.screen import screen_and_grid_parts
    from brainscore.model_helpers.api_behavioral import build_api_policy, reply_client
    reply = answering['reply']
    acts = screen_and_grid_parts(act_policy(reply), build_api_policy(reply_client(reply), identifier), clips=False)

    # The picture tokens enter the language model, so its layer is reached from text and from a
    # picture in an answering pass (rule 2.5); the text extractor records it.
    from brainscore.selection import LayerSelector
    layers = dict(REGION_LAYER_MAP, language_system=LayerSelector(name=language_layer, modality=('text', 'vision')),
                  cortex=CORTEX)
    variant_kwargs = {}
    if identifier in VARIANTS:
        from brainscore.model_helpers.intervention import build_pytorch_intervention
        layers['VWFA'] = VWFA_LAYER
        # One root per tower, named as the region map names their layers (blocks.N, layers.N), so every
        # region layer is reachable. The same modules are used by the full model's generate().
        variant_kwargs = dict(intervention=dict.fromkeys(('lesion', 'stimulation'), build_pytorch_intervention(
            {'blocks': qwen_model.model.visual.blocks, 'layers': qwen_model.model.language_model.layers})))
    subject = BrainScoreModel(
        identifier=identifier,
        model=qwen_model,
        region_layer_map=layers,
        # Limit: clips (vision:video) are left out, though the network takes them (the study registrations
        # qwen2.5-vl-*_UMI-dev wire them). A clip extractor is chosen before the picture extractor when a table
        # brings both, so wiring it would change what IT records on benchmarks that offer pictures and clips
        # (the Lahner2024-fMRI-naturalistic-multimodal variants); the owner decides that change.
        extractor={
            'vision': vision_wrapper,
            'text': text_wrapper,
        },
        answer=answering['answer'],
        reply=answering['reply'],
        likelihood=answering['likelihood'],
        # Also enable the readout path so Qwen can be compared on the same
        # behavioral benchmark both ways. Uses the same vision layer as 'IT'.
        behavioral_readout_layer='blocks.28',
        # Generation answers the rating (reply and readout both give it natively). Bare
        # behavior carries the requested format's answer and takes no statement. The
        # probabilities come from the part the registration states.
        behavior_map={
            'behavior:rating': 'generation',
            'behavior:probabilities': PROBABILITY_PARTS[probabilities]},
        **acts,
        **variant_kwargs,
    )
    if not bf16:
        return subject

    # The checkpoint's BF16 range avoids the reproduced final-visual-block
    # FP16 overflow. Keep this scientific setting explicit in every response.
    from brainscore.model_helpers.provenance import ProvenanceSubject
    return ProvenanceSubject(subject, _bf16_provenance(qwen_model, qwen_processor, download))

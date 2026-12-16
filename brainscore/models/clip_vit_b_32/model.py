"""
CLIP ViT-B/32 registered as a BrainScoreModel -- the first VLM in Brain-Score.

Uses PytorchWrapper wrapping clip_model.vision_model for vision extraction,
and TextWrapper wrapping clip_model.text_model for text extraction. Both
share the same underlying CLIPModel.

PytorchWrapper wraps vision_model (not full CLIPModel) because CLIPModel.forward()
unconditionally invokes the text encoder, which fails without input_ids.
Similarly, TextWrapper wraps text_model directly. All region_layer_map paths
are therefore relative to the respective sub-module root.
"""

from typing import List

import torch
from PIL import Image
from transformers import CLIPConfig, CLIPModel, CLIPProcessor

from brainscore.model_helpers.text_wrapper import TextWrapper
from brainscore import BrainScoreModel, CompositeSelector, LayerSelector
from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper
from brainscore_core.hf_compat import pin_image_processor
from brainscore.models._hf_image import hf_image_preprocessing


REGION_LAYER_MAP = {
    # Vision regions -- relative to vision_model (PytorchWrapper root)
    'V1': 'encoder.layers.1',
    'V2': 'encoder.layers.3',
    'V4': 'encoder.layers.6',
    'IT': 'encoder.layers.10',
    # Language region -- relative to text_model (TextWrapper root)
    'language_system': 'encoder.layers.10',
}
# The region cortex: every k-th vision block, at most 12 (the rule of the study models); of 12 blocks, all. Each band is
# the MLP hidden layer of its block (``mlp.activation_fn``: the output of the activation of the block's feed-forward
# part; owner, 2026-12-08).
CORTEX_LAYERS = tuple(f'encoder.layers.{i}.mlp.activation_fn' for i in range(12))


def region_layers() -> dict:
    """The region map of the CLIP registrations: ``REGION_LAYER_MAP`` from its towers, and ``cortex``."""
    layers = {region: LayerSelector(name=layer, modality='text' if region == 'language_system' else 'vision')
              for region, layer in REGION_LAYER_MAP.items()}
    layers['cortex'] = CompositeSelector(tuple((layer, None) for layer in CORTEX_LAYERS), modality='vision')
    return layers

# The zero-shot registration matches each image against the text of each label of the task.
ZERO_SHOT_IDENTIFIER = 'clip-vit-b-32-zero-shot'
ZERO_SHOT_PROMPT = 'a photo of a {label}.'


def load_clip(random_init: bool = False):
    """CLIP ViT-B/32 and its processor (image part pinned): the one load of the family.

    ``random_init`` gives the untrained null: the same architecture from the
    checkpoint's config, with the weights of ``_random_clip_state`` (torch seed 0).
    """
    # Pin the image-processor implementation: transformers 5 rebinds the class
    # names, moving the default from PIL to torchvision and shifting pixels.
    clip_processor = CLIPProcessor.from_pretrained('openai/clip-vit-base-patch32')
    clip_processor = pin_image_processor(clip_processor, 'openai/clip-vit-base-patch32')
    if random_init:
        config = CLIPConfig.from_pretrained('openai/clip-vit-base-patch32')
        clip_model = CLIPModel(config)
        clip_model.load_state_dict(_random_clip_state(config))
        return clip_model, clip_processor
    # float32 named: transformers 5 loads the checkpoint dtype by default, 4.57 loads float32.
    return CLIPModel.from_pretrained('openai/clip-vit-base-patch32', dtype=torch.float32), clip_processor


def _random_clip_state(config: CLIPConfig, seed: int = 0) -> dict:
    """The untrained CLIP weights, made here so that they do not depend on the transformers release.

    The draws are those of ``CLIPModel(config)`` after ``torch.manual_seed(seed)`` on
    transformers 4.57.6, in the same order: each tower is built (the torch default draws
    of its layers) and then initialised (the normal draws of CLIP's ``_init_weights``),
    text tower first, then the two projections. Transformers 5 initialises the whole model
    once after it is built, so the same seed gives other weights there.
    """
    torch.manual_seed(seed)
    state = {}
    factor = config.initializer_factor

    def built(name, module):
        state.update({f'{name}.{key}': value for key, value in module.state_dict().items()})

    def norm(name, width):
        built(name, torch.nn.LayerNorm(width))

    def tower(prefix, tower_config, embeddings, init_embeddings, final_norms):
        width, layers = tower_config.hidden_size, tower_config.num_hidden_layers
        embeddings()
        for layer in range(layers):
            block = f'{prefix}.encoder.layers.{layer}'
            for projection in ('k_proj', 'v_proj', 'q_proj', 'out_proj'):
                built(f'{block}.self_attn.{projection}', torch.nn.Linear(width, width))
            norm(f'{block}.layer_norm1', width)
            built(f'{block}.mlp.fc1', torch.nn.Linear(width, tower_config.intermediate_size))
            built(f'{block}.mlp.fc2', torch.nn.Linear(tower_config.intermediate_size, width))
            norm(f'{block}.layer_norm2', width)
        for name in final_norms:
            norm(f'{prefix}.{name}', width)
        init_embeddings()
        in_std = width ** -0.5 * (2 * layers) ** -0.5 * factor
        for layer in range(layers):
            block = f'{prefix}.encoder.layers.{layer}'
            for projection, std in (('q_proj', in_std), ('k_proj', in_std), ('v_proj', in_std),
                                    ('out_proj', width ** -0.5 * factor)):
                torch.nn.init.normal_(state[f'{block}.self_attn.{projection}.weight'], std=std)
            torch.nn.init.normal_(state[f'{block}.mlp.fc1.weight'], std=(2 * width) ** -0.5 * factor)
            torch.nn.init.normal_(state[f'{block}.mlp.fc2.weight'], std=in_std)
        for name, value in state.items():
            if name.startswith(f'{prefix}.encoder.') and name.endswith('.bias'):
                value.zero_()   # the layer biases (the norm biases are zero already)

    text, vision = config.text_config, config.vision_config
    text_embeddings = 'text_model.embeddings'
    vision_embeddings = 'vision_model.embeddings'

    def build_text_embeddings():
        built(f'{text_embeddings}.token_embedding', torch.nn.Embedding(text.vocab_size, text.hidden_size))
        built(f'{text_embeddings}.position_embedding',
              torch.nn.Embedding(text.max_position_embeddings, text.hidden_size))

    def init_text_embeddings():
        for name in ('token_embedding', 'position_embedding'):
            torch.nn.init.normal_(state[f'{text_embeddings}.{name}.weight'], std=factor * 0.02)

    def build_vision_embeddings():
        state[f'{vision_embeddings}.class_embedding'] = torch.randn(vision.hidden_size)
        built(f'{vision_embeddings}.patch_embedding', torch.nn.Conv2d(
            vision.num_channels, vision.hidden_size, vision.patch_size, vision.patch_size, bias=False))
        positions = (vision.image_size // vision.patch_size) ** 2 + 1
        built(f'{vision_embeddings}.position_embedding', torch.nn.Embedding(positions, vision.hidden_size))
        norm('vision_model.pre_layrnorm', vision.hidden_size)

    def init_vision_embeddings():
        torch.nn.init.normal_(state[f'{vision_embeddings}.class_embedding'], std=vision.hidden_size ** -0.5 * factor)
        for name in ('patch_embedding', 'position_embedding'):
            torch.nn.init.normal_(state[f'{vision_embeddings}.{name}.weight'], std=vision.initializer_range * factor)

    tower('text_model', text, build_text_embeddings, init_text_embeddings, ('final_layer_norm',))
    tower('vision_model', vision, build_vision_embeddings, init_vision_embeddings, ('post_layernorm',))
    built('visual_projection', torch.nn.Linear(vision.hidden_size, config.projection_dim, bias=False))
    built('text_projection', torch.nn.Linear(text.hidden_size, config.projection_dim, bias=False))
    torch.nn.init.normal_(state['text_projection.weight'], std=text.hidden_size ** -0.5 * factor)
    torch.nn.init.normal_(state['visual_projection.weight'], std=vision.hidden_size ** -0.5 * factor)
    state['logit_scale'] = torch.tensor(config.logit_scale_init_value)
    return state


def picture_extractor(clip_model, clip_processor, identifier: str, backbone_id=None) -> PytorchWrapper:
    """The picture extractor of every CLIP registration: the vision model with the image loader.

    ``identifier`` labels the activations; ``backbone_id`` names the stored
    path of the legacy wrapper (its ``identifier`` when None).
    """
    wrapper = PytorchWrapper(
        identifier=identifier,
        backbone_id=backbone_id,
        model=clip_model.vision_model,
        preprocessing=hf_image_preprocessing(clip_processor),
    )
    wrapper.independent_layers = True
    return wrapper


def text_extractor(clip_model, clip_processor, identifier: str) -> TextWrapper:
    """The text extractor of every CLIP registration: the text model with the tokenizer.

    CLIP's text encoder is bidirectional (BERT-like), so the tokens of a layer are averaged.
    ``identifier`` labels the activations and names the stored entries.
    """
    return TextWrapper(
        model=clip_model.text_model,
        tokenizer=clip_processor.tokenizer,
        identifier=identifier,
        layer_aggregation='mean',
        max_length=77,
    )


def zero_shot_answer(clip_model, clip_processor):
    """The ``answer`` part of the zero-shot registration: CLIP's own zero-shot method.

    The image and the prompt of each label (``ZERO_SHOT_PROMPT``) go through the
    network; its ``logits_per_image`` (the cosine similarity of the projections
    scaled by ``logit_scale``) gives one logit per label, and the label with the
    largest softmax probability is the answer. The labels are the task's own; a label that is not text is refused.
    The registration states the method ``similarity``: the part declares no instruction
    input, so a session never gives it one (``instruction`` is always None here).
    """
    from brainscore.model_helpers.replies import row_parts
    from brainscore.model_helpers.device import select_device

    # The complete network (projection heads included) and its inputs go to the
    # device the wrappers select.
    device = select_device()
    clip_model.to(device)
    # A prompt longer than the checkpoint's text positions is cut at that limit.
    limit = clip_model.config.text_config.max_position_embeddings

    def answer(stimulus_row, instruction, label_set: List[str]) -> str:
        if not label_set or not all(isinstance(label, str) for label in label_set):
            raise ValueError(f'{ZERO_SHOT_IDENTIFIER}: a Choice needs its labels as text; '
                             f'got {label_set!r}.')
        image_column, _ = row_parts(stimulus_row, f'{ZERO_SHOT_IDENTIFIER} answer')
        if image_column is None:
            raise ValueError(f'{ZERO_SHOT_IDENTIFIER}: the stimulus row has no image.')
        with Image.open(stimulus_row[image_column]) as image:
            image = image.convert('RGB')
        pixels = clip_processor(images=[image], return_tensors='pt')['pixel_values']
        tokens = clip_processor.tokenizer([ZERO_SHOT_PROMPT.format(label=label) for label in label_set],
                                          padding=True, truncation=True, max_length=limit,
                                          return_tensors='pt')
        with torch.no_grad():
            # CLIP's own image-text logits (cosine times logit_scale) in transformers 4 and 5.
            probabilities = clip_model(
                pixel_values=pixels.to(device), input_ids=tokens['input_ids'].to(device),
                attention_mask=tokens['attention_mask'].to(device)).logits_per_image.softmax(dim=-1)
        return label_set[int(probabilities[0].argmax())]

    return answer


def get_model(identifier: str) -> BrainScoreModel:
    assert identifier in ('clip-vit-b-32', ZERO_SHOT_IDENTIFIER)
    clip_model, clip_processor = load_clip()
    zero_shot = identifier == ZERO_SHOT_IDENTIFIER
    # Both registrations name their extractors 'clip-vit-b-32': one activation cache.
    identifier_of_network = 'clip-vit-b-32'
    vision_wrapper = picture_extractor(clip_model, clip_processor, identifier_of_network)

    text_wrapper = text_extractor(clip_model, clip_processor, f'{identifier_of_network}-text')

    region_layer_map = region_layers()
    extractor = {
        'vision': vision_wrapper,
        'text': text_wrapper,
    }
    # Behavioral readout uses the final vision encoder block (matches
    # the 'IT' layer convention). Behavioral benchmarks like Ferguson2024
    # will fit a logistic readout on top of this layer's features.
    if zero_shot:
        # The answer part owns the choice; the readout keeps the probabilities. The
        # choice needs a picture, so a choice task with no picture is N/A at pre-flight.
        return BrainScoreModel(
            identifier=identifier,
            model=clip_model,
            region_layer_map=region_layer_map,
            extractor=extractor,
            behavioral_readout_layer='encoder.layers.10',
            answer=zero_shot_answer(clip_model, clip_processor),
            behavior_map={'behavior:choice': 'similarity'},
            output_inputs={'behavior:choice': {'vision:image'}},
        )
    # Limit: no part gives behavior:choice; the fitted readout gives only probabilities and ratings. The
    # registration clip-vit-b-32-zero-shot gives a choice by similarity, and the _readout variants of a choice
    # benchmark read the model's layer for the region that the benchmark names.
    return BrainScoreModel(
        identifier=identifier,
        model=clip_model,
        region_layer_map=region_layer_map,
        extractor=extractor,
        behavioral_readout_layer='encoder.layers.10',
    )

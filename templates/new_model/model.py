"""TODO: one-line description of the model and what it can be scored on.

A model is ONE BrainScoreModel construction. The optional parts you fill decide which
channels the subject declares, and so which sessions it can take part in (see
https://brain-score.github.io/public/UMI/architecture.html for the full map):
  - extractor     -> neural:<region> outputs (+ behavioral readout with behavioral_readout_layer; a choice from it needs behavior_map)
  - answer, reply -> behavioral answers in words (instruction-following)
  - policy        -> closed loop (a row of channel -> payload)
  - intervention  -> lesion/perturbation (StateChange)
Leave a slot as None if the model doesn't support that capability.

**This file runs as-is.** It registers a small randomly-initialised CNN, so the whole
path — load, record, process, get an assembly back — works offline the moment you copy
the folder. Swap in your real backbone a piece at a time and keep the tests green.
The random weights are scaffolding, not a scientific claim: a real registration loads
pretrained weights here.
"""
from brainscore import BrainScoreModel

IDENTIFIER = 'your-model'


def get_model() -> BrainScoreModel:
    # Heavy imports stay inside get_model: __init__.py imports this file, and a registration loads none.
    import torch.nn as nn
    from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper, load_preprocess_images

    # TODO: load your backbone (nn.Module). Use None for an output-only / API model.
    # Layer names matter: whatever you put in region_layer_map below has to resolve
    # against this module tree, so give the layers you intend to record real names.
    backbone = nn.Sequential(
        nn.Conv2d(3, 8, kernel_size=7, stride=4, padding=3),   # '0'
        nn.ReLU(),                                             # '1'
        nn.Conv2d(8, 16, kernel_size=3, stride=2, padding=1),  # '2'  <- recorded below
        nn.ReLU(),                                             # '3'
        nn.AdaptiveAvgPool2d((4, 4)),                          # '4'
    ).eval()

    # TODO: pick the wrapper that matches your model. One of:
    #   PytorchWrapper (images) · VLMVisionWrapper (images in a VLM with flattened patches)
    #   VideoWrapper (video clips) · TextWrapper (LM) · AudioWrapper (HF audio encoder)
    # Configure input preparation on the wrapper; the subject routes each input
    # kind (vision, text, audio) to the extractor registered for it.
    vision_extractor = PytorchWrapper(
        identifier=IDENTIFIER,
        model=backbone,
        preprocessing=lambda paths: load_preprocess_images(paths, image_size=64),
    )
    vision_extractor.independent_layers = True

    return BrainScoreModel(
        identifier=IDENTIFIER,
        model=backbone,
        region_layer_map={'IT': '2'},   # brain region -> layer to record. TODO: yours.
        extractor={'vision': vision_extractor},
        # --- optional capability slots (see templates/new_capability/) ---
        # answer=build_answer(...),
        # policy=build_policy(...),
        # intervention={'lesion': build_pytorch_intervention(backbone)},   # from brainscore.model_helpers.intervention
        # behavioral_readout_layer='TODO.layer',
        # The readout gives probabilities. For a model that must answer a choice task, also state
        # that its choice is the most probable option:
        # behavior_map={'behavior:choice': ('readout', 'argmax')},
        # An ImageNet classifier that answers by its own classes
        # (answer=build_imagenet_answer(vision_extractor), from brainscore.model_helpers.classifier)
        # states instead: behavior_map={'behavior:choice': 'classifier'},
        # output_inputs={'behavior:choice': {'vision:image'}}.
    )

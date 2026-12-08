"""Family plumbing shared by the model registrations, each part once.

- Tubelet video models (V-JEPA 1 and 2, VideoMAE): ``tubelet_spatial_mean``
  (the ``post_hook_fn``) and ``fit_frames`` (pads or subsamples a clip to the
  frame count of the model).
- Wav2Vec2-base: ``build_audio_wrapper`` and its wav loader, for the audio
  extractors and the random-init null.
- HuggingFace image processors (CLIP, BLIP-2): the image loader of their
  ``PytorchWrapper`` extractors.
- ``_one_layer_pca``: ``LayerPCA`` that fits one layer at a time (BLIP-2, the study models).

A registration then names its network, layers and real choices only.
"""
from typing import List

import numpy as np
from PIL import Image


AUDIO_HF_ID = 'facebook/wav2vec2-base'
AUDIO_LAYER = 'encoder.layers.6'


def tubelet_spatial_mean(arr: np.ndarray, temporal_steps: int, spatial_patches: int) -> np.ndarray:
    """A tubelet model's hook output ``(B, T*S, H)`` as ``(B, T, H)``: the mean over the spatial patches.

    Tokens are ordered all spatial patches at time 0, then time 1, and so on.
    ``temporal_steps`` and ``spatial_patches`` are the model's configuration;
    another sequence length is read as ``T`` steps of ``spatial_patches``, else
    ``temporal_steps`` steps.
    """
    B, seq_len, hidden = arr.shape
    if seq_len == temporal_steps * spatial_patches:
        t_steps, s_steps = temporal_steps, spatial_patches
    elif seq_len % spatial_patches == 0:
        t_steps, s_steps = seq_len // spatial_patches, spatial_patches
    elif seq_len % temporal_steps == 0:
        t_steps, s_steps = temporal_steps, seq_len // temporal_steps
    else:
        raise ValueError(f"tubelet post-hook: unable to infer (T, S) from seq_len={seq_len}.")
    return arr.reshape(B, t_steps, s_steps, hidden).mean(axis=2)


def fit_frames(frames, count: int) -> List[np.ndarray]:
    """Exactly ``count`` frames: the last frame repeated for a short clip, an even subsample of a long one.

    The default frame sampler gives fewer frames for a clip with fewer than
    ``num_frames`` (Lahner2024 has clips at 15 fps x 3 s), and a fixed count
    keeps one number of tubelets per clip.
    """
    frames = list(frames)
    if len(frames) == 0:
        raise ValueError("preprocess received an empty frame list")
    if len(frames) < count:
        return frames + [frames[-1]] * (count - len(frames))
    if len(frames) > count:
        return [frames[int(round(i * (len(frames) - 1) / (count - 1)))] for i in range(count)]
    return frames


def _load_preprocess_images(image_filepaths, processor):
    """The images at ``image_filepaths`` as RGB, prepared by a HuggingFace image ``processor``."""
    images = []
    for path in image_filepaths:
        with Image.open(path) as img:
            if img.mode != 'RGB':
                img = img.convert('RGB')
            images.append(img.copy())
    processed = processor(images=images, return_tensors='pt')
    return processed['pixel_values'].numpy()


def build_audio_wrapper(combo_identifier: str, random_init: bool = False):
    """Wav2Vec2-base AudioWrapper. Identical contract to the
    multimodal_av_vjepa_wav2vec2 audio path; consolidated here so all
    VLM+audio combos share a single source of truth."""
    from transformers import (
        Wav2Vec2Model, Wav2Vec2Config, Wav2Vec2FeatureExtractor)
    from brainscore.model_helpers.audio_wrapper import AudioWrapper
    from scipy.io import wavfile
    import torch

    if random_init:
        config = Wav2Vec2Config.from_pretrained(AUDIO_HF_ID)
        torch.manual_seed(0)
        model = Wav2Vec2Model(config).eval()
    else:
        model = Wav2Vec2Model.from_pretrained(AUDIO_HF_ID).eval()
    processor = Wav2Vec2FeatureExtractor.from_pretrained(AUDIO_HF_ID)

    def _wav_loader(audio_path: str, target_rate: int) -> np.ndarray:
        sr, wav = wavfile.read(audio_path)
        if sr != target_rate:
            raise ValueError(
                f"WAV at {audio_path} has sr={sr}, expected {target_rate}.")
        if wav.dtype.kind == 'i':
            wav = wav.astype(np.float32) / np.iinfo(wav.dtype).max
        else:
            wav = wav.astype(np.float32)
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        return wav

    wrapper = AudioWrapper(
        model=model,
        processor=processor,
        identifier=f'{combo_identifier}-audio',
        layer_aggregation='sequence',
        audio_loader=_wav_loader,
    )
    return wrapper, model


def _one_layer_pca():
    """``LayerPCA`` that extracts and fits the corpus activations of one layer at a time, so the fit holds
    one layer in memory (four layers fitted together ended at 63 GB on a 64 GB machine). A layer's
    components depend on that layer alone (the same pictures, order, number format and random state):
    they are the same bits as a fit of several layers together.

    Limit: two processes that fit the same reduction entry of one model on an empty store at one time
    collide in the store package's temporary file name, and the second fails. Run the first pair of a
    model alone, so that it fills the store before other pairs start."""
    from brainscore_vision.model_helpers.activations.pca import LayerPCA

    class OneLayerPCA(LayerPCA):
        def _compute_pcas(self, identifier, layers, n_components, extraction_fingerprint):
            return {layer: super(OneLayerPCA, self)._compute_pcas(
                identifier, [layer], n_components, extraction_fingerprint)[layer] for layer in layers}
    return OneLayerPCA


def imagenet_classifier(identifier: str, extractor, region_layer_map, behavioral_readout_layer):
    """Build a ``BrainScoreModel`` wired with its own ImageNet classifier for ``behavior:choice``."""
    from brainscore import BrainScoreModel
    from brainscore.model_helpers.classifier import imagenet_answer

    return BrainScoreModel(
        identifier=identifier,
        extractor={'vision': extractor},
        region_layer_map=region_layer_map,
        behavioral_readout_layer=behavioral_readout_layer,
        # The network's own ImageNet classifier answers a choice (as LabelBehavior of brainscore_vision).
        # Limit: the classifier answers every choice, also in a task with fitting stimuli. It declares
        # choice:imagenet_labels only, so a benchmark that lists choice:any_labels is N/A for it; on another
        # benchmark it refuses labels with no ImageNet classes (see brainscore/model_helpers/classifier.py).
        answer=imagenet_answer(extractor),
        behavior_map={'behavior:choice': 'classifier'},
        output_inputs={'behavior:choice': {'vision:image'}})


class ClipAndSoundExtractor:
    """One extractor for the clip (``vision:video``) and the sound (``audio``) of each row: both towers.

    A ``BrainScoreModel`` region takes its layers from one extractor, so a region made of video blocks and audio
    layers needs one extractor that runs both towers. A layer path is ``<tower>/<layer of that tower>``. Each tower
    runs on its own column of the table; its response is averaged over its time bins (the per-row form of a
    benchmark that takes one value per row, as ``Paugam2025-fMRI-mario-cortex`` does), and the towers' layers are
    joined on ``neuroid`` in the order asked.
    Limit: the time steps inside a row are averaged, so a benchmark that reads the time course inside a row gets
    one step. The audio tower pads the sounds of one call to the longest; a shorter sound's mean includes the
    padding.
    Limit: this extractor exists because a region cannot yet take its layers from several extractors; it goes when
    that is possible.
    """

    def __init__(self, identifier: str, towers: dict) -> None:
        self.identifier = identifier
        self._towers = dict(towers)

    def layer_names(self) -> list:
        return [f'{tower}/{layer}' for tower, extractor in self._towers.items() for layer in extractor.layer_names()]

    def __call__(self, stimuli, layers):
        from brainscore_core.assembly_builder import make_assembly, make_layer_neuroid_coords
        layers = list(layers)
        unknown = [layer for layer in layers if layer.partition('/')[0] not in self._towers]
        if unknown:
            raise ValueError(f'{unknown} name no tower; a layer path is <tower>/<layer>, with a tower of '
                             f'{sorted(self._towers)}.')
        rows = [str(i) for i in stimuli['stimulus_id']]
        per_layer = {}
        for tower, extractor in self._towers.items():
            asked = [layer.partition('/')[2] for layer in layers if layer.partition('/')[0] == tower]
            if not asked:
                continue
            response = extractor(stimuli, layers=asked)
            steps = [dim for dim in response.dims if dim not in ('presentation', 'neuroid')]
            if steps not in ([], ['time_bin']):
                raise ValueError(f'the {tower} tower answered dims {response.dims}; a tower answers presentation, '
                                 f'neuroid and at most time_bin.')
            if [str(i) for i in response['stimulus_id'].values] != rows:
                raise ValueError(f'the {tower} tower did not answer the rows of the table in their order.')
            values = np.asarray(response.transpose('presentation', *steps, 'neuroid').values)
            if steps:
                values = values.mean(axis=1)
            labels = np.asarray(response['layer'].values).astype(str)
            for layer in asked:
                per_layer[f'{tower}/{layer}'] = values[:, labels == layer]
        neuroid = {}
        for layer in layers:
            for name, (_, values) in make_layer_neuroid_coords(self.identifier, layer,
                                                                per_layer[layer].shape[1]).items():
                neuroid.setdefault(name, []).extend(values)
        values = np.concatenate([per_layer[layer] for layer in layers], axis=1)
        presentation = {column: ('presentation', list(stimuli[column])) for column in stimuli.columns}
        return make_assembly(values, coords={**presentation,
                                             **{name: ('neuroid', v) for name, v in neuroid.items()}},
                             dims=['presentation', 'neuroid'])


def _load_preprocess_timm_images(image_filepaths, transforms):
    images = [transforms(Image.open(path).convert('RGB')) for path in image_filepaths]
    return np.stack([np.array(image) for image in images])


def build_timm_wrapper(identifier: str, timm_name: str):
    """Build a ``PytorchWrapper`` for a pretrained ``timm`` model with its evaluation transform."""
    import functools
    import timm
    import timm.data
    from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper

    # As the legacy plugin timm_models: the pretrained timm weights and the evaluation transform of timm.
    model = timm.create_model(timm_name, pretrained=True)
    data_config = timm.data.resolve_model_data_config(model)
    transforms = timm.data.create_transform(**data_config, is_training=False)
    preprocessing = functools.partial(_load_preprocess_timm_images, transforms=transforms)
    wrapper = PytorchWrapper(identifier=identifier, model=model, preprocessing=preprocessing)
    wrapper.independent_layers = True
    return wrapper


def _load_preprocess_scaling_images(image_filepaths, resize_size, crop_size):
    import albumentations as A
    from albumentations.pytorch import ToTensorV2

    # interpolation=1 (bilinear) for every model: the legacy helper get_interpolation_mode returns 1 for any
    # name (its test `"linear" or ...` is always true), so the scaling checkpoints were scored this way.
    transforms = A.Compose([
        A.Resize(resize_size, resize_size, p=1.0, interpolation=1),
        A.CenterCrop(crop_size, crop_size, p=1.0),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])
    images = [np.array(Image.open(path).convert('RGB')) for path in image_filepaths]
    return np.stack([transforms(image=image)['image'] for image in images])


def _build_scaling_wrapper(identifier: str, model, url: str, file_name: str, state_key: str,
                           resize_size: int, crop_size: int):
    """Build a ``PytorchWrapper`` for a scaling-study checkpoint from its seven per-model values."""
    import functools
    import torch
    from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper

    # As the legacy plugin scaling_models: no pretrained weights, then the checkpoint of the scaling study.
    state_dict = torch.hub.load_state_dict_from_url(
        url,
        check_hash=True,
        file_name=file_name,
        map_location='cpu',
    )
    state_dict = state_dict['state'][state_key]
    state_dict = {key.replace('module.', ''): value for key, value in state_dict.items()}
    model.load_state_dict(state_dict, strict=True)
    preprocessing = functools.partial(_load_preprocess_scaling_images,
                                      resize_size=resize_size, crop_size=crop_size)
    wrapper = PytorchWrapper(identifier=identifier, model=model, preprocessing=preprocessing)
    wrapper.independent_layers = True
    return wrapper


def _torchvision_normalize(images, resize_steps, normalize_mean=(0.485, 0.456, 0.406),
                           normalize_std=(0.229, 0.224, 0.225)):
    """Run each model's ``resize_steps`` followed by ToTensor, ImageNet Normalize, and batch concatenation."""
    from torchvision import transforms

    preprocess = transforms.Compose([
        *resize_steps,
        transforms.ToTensor(),
        transforms.Normalize(mean=normalize_mean, std=normalize_std),
        lambda img: img.unsqueeze(0),
    ])
    return np.concatenate([preprocess(image) for image in images])

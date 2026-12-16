import numpy as np
import os
import tempfile

import pandas as pd
import pytest
from PIL import Image

from brainscore import BrainScoreModel
from brainscore_core.legacy_facade import LegacyBenchmarkFacade
from brainscore_core.contract import Subject
from brainscore_core.streaming_helpers import neural_response
from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet


@pytest.fixture(scope='module')
def model():
    from .model import get_model
    return get_model('clip-vit-b-32')


_img_counter = 0

def _make_image_stimuli(n=3):
    """Create a fresh image stimulus set with a unique identifier."""
    global _img_counter
    _img_counter += 1
    tmpdir = tempfile.mkdtemp()
    paths = {}
    for i in range(n):
        img = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
        img_path = os.path.join(tmpdir, f'img{i}.png')
        img.save(img_path)
        paths[f'img{i}'] = img_path

    stimuli = StimulusSet(pd.DataFrame({
        'stimulus_id': list(paths.keys()),
        'image_file_name': list(paths.values()),
    }))
    stimuli.identifier = f'test_images_{_img_counter}'
    stimuli.stimulus_paths = paths
    return stimuli, tmpdir


@pytest.fixture
def image_stimuli():
    stimuli, tmpdir = _make_image_stimuli()
    yield stimuli
    import shutil
    shutil.rmtree(tmpdir)


@pytest.fixture
def text_stimuli():
    stimuli = StimulusSet(pd.DataFrame({
        'sentence': ['the quick brown fox', 'a dog runs fast', 'neurons fire together'],
        'stimulus_id': ['s0', 's1', 's2'],
    }))
    stimuli.identifier = 'test_text'
    return stimuli


class TestModelIdentity:
    def test_is_unified_model(self, model):
        assert isinstance(model, Subject)

    def test_is_brainscore_model(self, model):
        assert isinstance(model, BrainScoreModel)

    def test_identifier(self, model):
        assert model.identifier == 'clip-vit-b-32'

    def test_in_channels(self, model):
        assert {'vision:image', 'text'} <= model.in_channels

    def test_region_layer_map(self, model):
        rlm = model.region_layer_map
        assert 'V1' in rlm
        assert 'IT' in rlm
        assert 'language_system' in rlm

    def test_visual_degrees(self, model):
        assert model.visual_degrees() == 8


class TestVisionPath:
    def test_look_at_returns_assembly(self, model, image_stimuli):
        # A legacy vision benchmark reaches the model through the facade.
        facade = LegacyBenchmarkFacade(model, visual_degrees=model.visual_degrees())
        facade.start_recording('IT', time_bins=[(70, 170)])
        result = facade.look_at(image_stimuli)
        assert result.dims == ('presentation', 'neuroid')
        assert result.shape[0] == 3

    def test_different_layers(self, model):
        # Use separate stimulus sets to avoid caching conflicts
        tmpdir = tempfile.mkdtemp()
        try:
            paths = {}
            for i in range(2):
                img = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
                img_path = os.path.join(tmpdir, f'layer_test_{i}.png')
                img.save(img_path)
                paths[f'lt{i}'] = img_path

            stim_v1 = StimulusSet(pd.DataFrame({
                'stimulus_id': list(paths.keys()),
                'image_file_name': list(paths.values()),
            }))
            stim_v1.identifier = 'layer_test_v1'
            stim_v1.stimulus_paths = dict(paths)

            stim_it = StimulusSet(pd.DataFrame({
                'stimulus_id': list(paths.keys()),
                'image_file_name': list(paths.values()),
            }))
            stim_it.identifier = 'layer_test_it'
            stim_it.stimulus_paths = dict(paths)

            facade = LegacyBenchmarkFacade(model, visual_degrees=model.visual_degrees())
            facade.start_recording('V1', time_bins=[(70, 170)])
            v1 = facade.look_at(stim_v1)

            facade.start_recording('IT', time_bins=[(70, 170)])
            it = facade.look_at(stim_it)

            assert v1.shape[0] == it.shape[0] == 2
        finally:
            import shutil
            shutil.rmtree(tmpdir)

    def test_a_session_detects_vision(self, model):
        stimuli, tmpdir = _make_image_stimuli(2)
        try:
            result = neural_response(model, stimuli, ['neural:IT'], time_bins=[(70, 170)])
            assert result.dims == ('presentation', 'neuroid')
            assert result.shape[0] == 2
        finally:
            import shutil
            shutil.rmtree(tmpdir)


class TestTextPath:
    def test_a_session_detects_text(self, model, text_stimuli):
        result = neural_response(model, text_stimuli, ['neural:language_system'], time_bins=[(70, 170)])
        assert result.dims == ('presentation', 'neuroid')
        assert result.shape[0] == 3

    def test_digest_text_compat(self, model, text_stimuli):
        # A legacy language benchmark reaches the model through the facade.
        facade = LegacyBenchmarkFacade(model)
        facade.start_neural_recording('language_system', 'fMRI')
        result = facade.digest_text(list(text_stimuli['sentence'].values))
        assert 'neural' in result
        assert result['neural'].shape[0] == 3


class TestModalities:
    def test_vision_and_text_different_features(self, model, text_stimuli):
        stimuli, tmpdir = _make_image_stimuli(3)
        try:
            vision_result = neural_response(model, stimuli, ['neural:IT'], time_bins=[(70, 170)])

            text_result = neural_response(model, text_stimuli, ['neural:language_system'], time_bins=[(70, 170)])

            # Vision and text produce different feature dimensions
            assert vision_result.shape[1] != text_result.shape[1]
        finally:
            import shutil
            shutil.rmtree(tmpdir)


# --- the zero-shot registration, with stand-ins (no weights) ---------------------

from pathlib import Path

from brainscore_core.contract import TaskContext
from brainscore_core.responses import Choice


class _StandInExtractor:
    """Stands in for a wrapper: two features from the parity of the stimulus number."""

    def __init__(self, *args, **kwargs):
        self.identifier = kwargs.get('identifier')

    def __call__(self, stimuli, layers, **kwargs):
        from brainscore_core.supported_data_standards.brainio.assemblies import NeuroidAssembly
        ids = list(stimuli['stimulus_id'])
        values = np.array([[2.0, 0.0] if int(i[-1]) % 2 == 0 else [0.0, 2.0] for i in ids])
        return NeuroidAssembly(values, dims=['presentation', 'neuroid'], coords={
            'stimulus_id': ('presentation', ids),
            'neuroid_id': ('neuroid', ['n0', 'n1']), 'layer': ('neuroid', [layers[0]] * 2)})


class _StandInProcessor:
    """A CLIP processor for an 8-pixel network: pixels from the image, one token id per character."""

    def __call__(self, images, return_tensors='pt', **kwargs):
        import torch
        pixels = [torch.tensor(np.asarray(image.resize((8, 8)), dtype=np.float32) / 255).permute(2, 0, 1)
                  for image in images]
        return {'pixel_values': torch.stack(pixels)}

    def tokenizer(self, texts, padding=False, truncation=False, max_length=None, return_tensors='pt',
                  **kwargs):
        import torch
        ids = [[3 + (ord(c) % 28) for c in text] for text in texts]
        if truncation:
            ids = [row[:max_length] for row in ids]
        width = max(len(row) for row in ids)
        mask = torch.tensor([[1] * len(row) + [0] * (width - len(row)) for row in ids])
        return {'input_ids': torch.tensor([row + [1] * (width - len(row)) for row in ids]),
                'attention_mask': mask}


def _tiny_clip():
    import torch
    from transformers import CLIPConfig
    from transformers import CLIPModel as _Network
    config = CLIPConfig(
        text_config=dict(vocab_size=32, hidden_size=8, intermediate_size=16, num_hidden_layers=1,
                         num_attention_heads=2, max_position_embeddings=32),
        vision_config=dict(image_size=8, patch_size=4, hidden_size=8, intermediate_size=16,
                           num_hidden_layers=1, num_attention_heads=2),
        projection_dim=4)
    torch.manual_seed(0)
    return _Network(config).eval()


@pytest.fixture
def stand_ins(monkeypatch):
    from . import model as family
    network = _tiny_clip()
    monkeypatch.setattr(family, 'load_clip', lambda random_init=False: (network, _StandInProcessor()))
    monkeypatch.setattr(family, 'PytorchWrapper', _StandInExtractor)
    monkeypatch.setattr(family, 'TextWrapper', _StandInExtractor)
    return family


def _pictures(tmp_path, name, n, labels=None):
    rows, paths = [], {}
    for index in range(n):
        path = tmp_path / f'{name}{index}.png'
        Image.fromarray(np.random.RandomState(index).randint(0, 255, (8, 8, 3), dtype=np.uint8)).save(path)
        row = {'stimulus_id': f'{name}{index}', 'image_file_name': str(path)}
        if labels is not None:
            row['image_label'] = labels[index % len(labels)]
        rows.append(row)
        paths[f'{name}{index}'] = str(path)
    stimuli = StimulusSet(pd.DataFrame(rows))
    stimuli.identifier, stimuli.stimulus_paths = f'clip-zero-shot-{name}', paths
    return stimuli


def _choice(subject, stimuli, task, output='behavior:choice'):
    from brainscore_core.streaming_helpers import stimulus_session
    session = stimulus_session(stimuli, [output], task)
    subject.participate(session)
    return session.collect(output)


LABELS = ['dog', 'cat', 'car']


def test_both_identifiers_are_registered():
    from brainscore_core.plugin_management.parse_plugin_changes import get_plugin_ids
    found = get_plugin_ids('models', ['clip_vit_b_32'], str(Path(__file__).parents[2]))
    assert {'clip-vit-b-32', 'clip-vit-b-32-zero-shot'} <= set(found)


def test_the_first_registration_keeps_its_declaration(stand_ins):
    subject = stand_ins.get_model('clip-vit-b-32')
    assert subject.identifier == 'clip-vit-b-32'
    assert subject._answer is None
    assert 'behavior:choice' not in subject._behavioral.owners     # a stated limit (ADR-0088)
    assert subject._behavioral.owners['behavior:probabilities'] == 'readout'
    assert subject._behavioral_readout_layer == 'encoder.layers.10'
    assert 'instruction' not in subject.in_channels
    assert subject.extractor['vision'].identifier == 'clip-vit-b-32'
    assert subject.extractor['text'].identifier == 'clip-vit-b-32-text'


def test_the_zero_shot_registration_shares_the_network_and_its_cache_names(stand_ins):
    first, zero_shot = stand_ins.get_model('clip-vit-b-32'), stand_ins.get_model('clip-vit-b-32-zero-shot')
    assert zero_shot.identifier == 'clip-vit-b-32-zero-shot'
    assert type(zero_shot) is BrainScoreModel     # a plain subject (rule 2.3): no subclass
    for key in ('vision', 'text'):
        assert zero_shot.extractor[key].identifier == first.extractor[key].identifier
    assert {r: _layer(zero_shot.region_layer_map[r]) for r in stand_ins.REGION_LAYER_MAP} == stand_ins.REGION_LAYER_MAP
    assert zero_shot.region_layer_map['cortex'].layer_paths == stand_ins.CORTEX_LAYERS
    assert {'neural:IT', 'behavior:choice'} <= zero_shot.out_channels


def test_zero_shot_answers_a_choice_without_fitting_stimuli(stand_ins, tmp_path):
    subject = stand_ins.get_model('clip-vit-b-32-zero-shot')
    choice = _choice(subject, _pictures(tmp_path, 'zs', 4), TaskContext(response=Choice(LABELS)))
    assert choice.shape[0] == 4
    assert list(choice['answer_valid'].values) == [True] * 4
    np.testing.assert_array_equal(np.nansum(choice.values, axis=1), [1] * 4)
    record = choice.attrs['response']
    # ADR-0081 decision 2: a choice by the similarity of the picture to each label text.
    assert record['method'] == 'similarity'


def test_zero_shot_follows_clips_own_image_text_logits(stand_ins, tmp_path):
    import torch
    network, processor = stand_ins.load_clip()
    answer = stand_ins.zero_shot_answer(network, processor)
    for stimulus_id, path in _pictures(tmp_path, 'logits', 3).stimulus_paths.items():
        with Image.open(path) as image:
            pixels = processor(images=[image.convert('RGB')], return_tensors='pt')['pixel_values']
        tokens = processor.tokenizer([stand_ins.ZERO_SHOT_PROMPT.format(label=label) for label in LABELS],
                                     padding=True, return_tensors='pt')
        device = network.device
        with torch.no_grad():
            logits = network(pixel_values=pixels.to(device),
                             **{key: value.to(device) for key, value in tokens.items()}).logits_per_image[0]
        expected = LABELS[int(logits.argmax())]
        assert answer({'stimulus_id': stimulus_id, 'image_file_name': path}, None, LABELS) == expected


def test_zero_shot_refuses_labels_that_are_not_text(stand_ins, tmp_path):
    network, processor = stand_ins.load_clip()
    answer = stand_ins.zero_shot_answer(network, processor)
    path = next(iter(_pictures(tmp_path, 'bad', 1).stimulus_paths.values()))
    with pytest.raises(ValueError):
        answer({'stimulus_id': 'bad0', 'image_file_name': path}, None, [1, 2])


def test_the_readout_answers_probabilities_when_the_task_gives_fitting_stimuli(stand_ins, tmp_path):
    subject = stand_ins.get_model('clip-vit-b-32')
    task = TaskContext(response=Choice(['dog', 'cat']),
                       fitting_stimuli=_pictures(tmp_path, 'fit', 6, labels=['dog', 'cat']))
    probabilities = _choice(subject, _pictures(tmp_path, 'score', 3), task, output='behavior:probabilities')
    np.testing.assert_array_equal(probabilities.values.argmax(axis=1), [0, 1, 0])
    assert probabilities.attrs['response']['method'] == 'readout'


def test_a_format_the_registrations_cannot_give_stays_refused(stand_ins, tmp_path):
    from brainscore_core.compatibility import ExecutionNotFeasibleError
    from brainscore_core.responses import Scale
    stimuli = _pictures(tmp_path, 'refused', 2)
    with pytest.raises(ExecutionNotFeasibleError):
        _choice(stand_ins.get_model('clip-vit-b-32'), stimuli, TaskContext(response=Choice(LABELS)))
    with pytest.raises(ExecutionNotFeasibleError):
        _choice(stand_ins.get_model('clip-vit-b-32-zero-shot'), stimuli,
                TaskContext(response=Scale(1, 5)), output='behavior:rating')


class _Placed:
    """A tensor with the device it was sent to: a stand-in for an accelerator."""

    def __init__(self, values, device='cpu'):
        self.values, self.device = values, device

    def to(self, device, **kwargs):
        return _Placed(self.values, str(device))


class _ScoringNetwork:
    """Stands in for CLIPModel: fails when the network and its inputs are not on one device.

    The logit of a label is the sum of its token ids, so the answer is known in advance.
    """

    def __init__(self, max_positions=77):
        from types import SimpleNamespace
        self.device, self.calls = 'cpu', []
        self.vision_model = self.text_model = None     # the stand-in extractors do not read them
        self.config = SimpleNamespace(text_config=SimpleNamespace(max_position_embeddings=max_positions))

    def to(self, device, **kwargs):
        self.device = str(device)
        return self

    def __call__(self, pixel_values, input_ids, attention_mask, **kwargs):
        from types import SimpleNamespace
        for name, tensor in (('pixel_values', pixel_values), ('input_ids', input_ids),
                             ('attention_mask', attention_mask)):
            if getattr(tensor, 'device', None) != self.device:
                raise RuntimeError(f'{name} on {getattr(tensor, "device", None)}, network on {self.device}')
        self.calls.append(input_ids.values)
        logits = (input_ids.values * attention_mask.values).sum(dim=1, keepdim=True).T.float()
        return SimpleNamespace(logits_per_image=logits)


class _PlacedProcessor(_StandInProcessor):
    def __call__(self, images, return_tensors='pt', **kwargs):
        return {'pixel_values': _Placed(super().__call__(images, return_tensors)['pixel_values'])}

    def tokenizer(self, texts, **kwargs):
        return {key: _Placed(value) for key, value in super().tokenizer(texts, **kwargs).items()}


def test_zero_shot_puts_the_network_and_its_inputs_on_the_wrappers_device(monkeypatch, tmp_path):
    from brainscore.model_helpers import device
    from . import model as family
    monkeypatch.setattr(device, 'select_device', lambda device=None: 'accelerator')
    network = _ScoringNetwork()
    answer = family.zero_shot_answer(network, _PlacedProcessor())
    assert network.device == 'accelerator'
    path = next(iter(_pictures(tmp_path, 'device', 1).stimulus_paths.values()))
    # 'zebra' has the largest token sum of the three: a label after the first one.
    assert answer({'stimulus_id': 'device0', 'image_file_name': path}, None, ['ant', 'zebra', 'cow']) == 'zebra'
    first, second, third = network.calls[0].tolist()
    assert first != second and second != third and first != third


def test_zero_shot_cuts_a_label_longer_than_the_text_positions(stand_ins, tmp_path):
    network, processor = stand_ins.load_clip()
    answer = stand_ins.zero_shot_answer(network, processor)
    path = next(iter(_pictures(tmp_path, 'long', 1).stimulus_paths.values()))
    long_label = 'very ' * 20 + 'long label'
    assert len(stand_ins.ZERO_SHOT_PROMPT.format(label=long_label)) > network.config.text_config.max_position_embeddings
    assert answer({'stimulus_id': 'long0', 'image_file_name': path}, None, ['dog', long_label]) in ('dog', long_label)


def _scoring_subject(monkeypatch, stand_ins):
    network = _ScoringNetwork()
    monkeypatch.setattr(stand_ins, 'load_clip', lambda random_init=False: (network, _PlacedProcessor()))
    return stand_ins.get_model('clip-vit-b-32-zero-shot'), network


def test_zero_shot_session_answers_a_later_label(monkeypatch, stand_ins, tmp_path):
    subject, _ = _scoring_subject(monkeypatch, stand_ins)
    choice = _choice(subject, _pictures(tmp_path, 'later', 2), TaskContext(response=Choice(['ant', 'zebra', 'cow'])))
    np.testing.assert_array_equal(choice.values, [[0, 1, 0], [0, 1, 0]])


def test_zero_shot_session_refuses_labels_that_are_not_text_before_inference(monkeypatch, stand_ins, tmp_path):
    subject, network = _scoring_subject(monkeypatch, stand_ins)
    # The session's prompt refuses them before the part is called; the part refuses them too
    # (test_zero_shot_refuses_labels_that_are_not_text).
    with pytest.raises((ValueError, TypeError)):
        _choice(subject, _pictures(tmp_path, 'numbers', 2), TaskContext(response=Choice([1, 2])))
    assert network.calls == []


def test_a_text_choice_benchmark_is_not_applicable_before_inference(monkeypatch, stand_ins, text_stimuli):
    """The choice needs a picture (rule 4.11): a choice benchmark that shows only text is N/A
    at pre-flight (the Yeatman2021 text form), with no call of the network."""
    from brainscore import score
    subject, network = _scoring_subject(monkeypatch, stand_ins)

    class TextChoice:
        identifier, trial_memory = 'text-choice', 'none'
        required_input_channels, requested_output_channels = {'text'}, {'behavior:choice'}

        def __call__(self, subject):
            _choice(subject, text_stimuli, TaskContext(response=Choice(['real', 'pseudo'])))

    result = score(subject, TextChoice(), check_mem=False)
    assert result.attrs['status'] == 'N/A'
    assert network.calls == []


def test_the_regions_of_zero_shot_keep_their_inputs(stand_ins):
    """Only the choice needs a picture: the language region is still answered from text."""
    subject = stand_ins.get_model('clip-vit-b-32-zero-shot')
    assert subject.output_inputs['neural:language_system'] == {'text'}
    assert subject.output_inputs['behavior:choice'] == {'vision:image'}


def test_zero_shot_receives_no_instruction(monkeypatch, stand_ins, tmp_path):
    """The similarity part declares no instruction input (rule 4.9), so a session never gives it
    one: an instruction of the task does not reach the answer to be ignored there."""
    from . import model as family
    received = []
    make = family.zero_shot_answer

    def recording(*args):
        answer = make(*args)
        return lambda stimulus_row, instruction, label_set: (
            received.append(instruction), answer(stimulus_row, instruction, label_set))[1]
    monkeypatch.setattr(family, 'zero_shot_answer', recording)
    subject = stand_ins.get_model('clip-vit-b-32-zero-shot')
    assert 'instruction' not in subject.in_channels
    _choice(subject, _pictures(tmp_path, 'told', 2),
            TaskContext(response=Choice(LABELS), instruction='Name the animal.'))
    assert received == [None, None]


def _layer(value):
    """The layer of a ``region_layer_map`` entry: a layer name, or a selector's ``layer_path``."""
    return value if isinstance(value, str) else value.layer_path


def test_each_cortex_layer_is_the_mlp_hidden_layer_of_a_vision_block_with_no_weights():
    transformers = pytest.importorskip('transformers')
    import torch
    from brainscore.models.clip_vit_b_32.model import CORTEX_LAYERS
    with torch.device('meta'):
        network = transformers.CLIPVisionModel(transformers.CLIPVisionConfig()).vision_model   # ViT-B/32
    modules = dict(network.named_modules())
    assert all(layer.endswith('.mlp.activation_fn') and layer in modules for layer in CORTEX_LAYERS)



def _random_tiny_clip(monkeypatch):
    """``load_clip(random_init=True)`` with a tiny config (two blocks per tower, so the order of the layers
    counts) in place of the checkpoint's; nothing is downloaded."""
    from transformers import CLIPConfig
    from . import model as family
    config = CLIPConfig(
        text_config=dict(vocab_size=32, hidden_size=8, intermediate_size=16, num_hidden_layers=2,
                         num_attention_heads=2, max_position_embeddings=32),
        vision_config=dict(image_size=8, patch_size=4, hidden_size=8, intermediate_size=16,
                           num_hidden_layers=2, num_attention_heads=2),
        projection_dim=4)
    monkeypatch.setattr(family.CLIPConfig, 'from_pretrained', classmethod(lambda cls, *a, **k: config))
    monkeypatch.setattr(family.CLIPProcessor, 'from_pretrained', classmethod(lambda cls, *a, **k: object()))
    monkeypatch.setattr(family, 'pin_image_processor', lambda processor, name: processor)
    network, _ = family.load_clip(random_init=True)
    return config, network


def test_the_random_weights_do_not_depend_on_the_transformers_release(monkeypatch):
    """The untrained weights are those of ``CLIPModel(config)`` on transformers 4.57.6 with seed 0.

    The digest was taken from that release's own initialisation; the plugin makes the weights
    itself, so the digest holds on every release that loads the state.
    """
    import hashlib
    _, network = _random_tiny_clip(monkeypatch)
    state = network.state_dict()
    digest = hashlib.sha256()
    for key in sorted(state):
        digest.update(key.encode())
        digest.update(state[key].detach().cpu().contiguous().numpy().tobytes())
    assert digest.hexdigest()[:16] == '1f894985e89c9f04'


def test_the_random_weights_are_those_of_the_4_57_initialisation(monkeypatch):
    """On transformers 4 the plugin's weights equal the release's own draws, tensor for tensor."""
    import torch
    import transformers
    if int(transformers.__version__.split('.')[0]) >= 5:
        pytest.skip('the reference draws are those of transformers 4')
    config, network = _random_tiny_clip(monkeypatch)
    state = network.state_dict()
    torch.manual_seed(0)
    reference = transformers.CLIPModel(config).state_dict()
    assert state.keys() == reference.keys()
    assert all(torch.equal(state[key], reference[key]) for key in reference)

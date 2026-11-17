"""build_vlm_subject on a tiny stand-in: the depth table, the declarations, sessions
through participate, and the provenance entry on a score.

No weights: the checkpoint class is a stand-in set on ``transformers``, the processor,
the download check and the processor pin are replaced, and every real
``from_pretrained`` raises, so no test can download or load a checkpoint.
"""
import sys
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip('torch')
transformers = pytest.importorskip('transformers')

import brainscore
from brainscore import model_registry
from brainscore.model_helpers import vlm
from brainscore_core.benchmarks import BenchmarkBase
from brainscore_core.contract import TaskContext
from brainscore_core.responses import Choice
from brainscore_core.streaming_helpers import stimulus_session
from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet

pytestmark = pytest.mark.unit

WORDS = ['[PAD]', '[UNK]', 'system', 'user', 'assistant', ':', '<image>', 'cat', 'dog', 'the', 'sat', 'Action', '1', '9']
REPLY = ['dog']    # the words every stand-in writes; a test may set another reply
VISION_BLOCKS, LANGUAGE_LAYERS = 12, 4


def _tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers
    raw = Tokenizer(models.WordLevel(vocab={w: i for i, w in enumerate(WORDS)}, unk_token='[UNK]'))
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    return transformers.PreTrainedTokenizerFast(tokenizer_object=raw, unk_token='[UNK]', pad_token='[PAD]',
                                                eos_token='[PAD]', model_max_length=64)


class _Vision(torch.nn.Module):
    """A vision part in the flattened-patch layout: one input row per picture."""

    def __init__(self):
        super().__init__()
        self.blocks = torch.nn.ModuleList(torch.nn.Linear(4, 4) for _ in range(VISION_BLOCKS))

    def forward(self, pixel_values, grid_thw=None):
        pixel_values = pixel_values.reshape(len(pixel_values), -1)[:, :4]    # (B, C, H, W) too
        for block in self.blocks:
            pixel_values = torch.tanh(block(pixel_values))
        return pixel_values


class TinyVLM(torch.nn.Module):
    """Qwen-VL layout: model.visual.blocks, model.language_model.layers, a head; it always writes 'dog'."""
    loads = []

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.model = torch.nn.Module()
        self.model.visual = _Vision()
        self.model.language_model = transformers.Qwen2Model(transformers.Qwen2Config(
            vocab_size=len(WORDS), hidden_size=16, intermediate_size=24, num_hidden_layers=LANGUAGE_LAYERS,
            num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=64))
        self.lm_head = torch.nn.Linear(16, len(WORDS))

    @classmethod
    def from_pretrained(cls, hf_id, **settings):
        cls.loads.append((hf_id, settings))
        return cls().to(settings['dtype'])

    @property
    def device(self):
        return next(self.parameters()).device

    def forward(self, input_ids, attention_mask=None, pixel_values=None, image_grid_thw=None, **_):
        if pixel_values is not None:       # the pictures go through the vision part, as in a real model
            self.model.visual(pixel_values, grid_thw=image_grid_thw)
        hidden = self.model.language_model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return SimpleNamespace(logits=self.lm_head(hidden))

    def generate(self, input_ids, attention_mask=None, pixel_values=None, image_grid_thw=None, **_):
        # The prompt pass a recording keeps, then the fixed reply.
        self(input_ids=input_ids, attention_mask=attention_mask, pixel_values=pixel_values,
             image_grid_thw=image_grid_thw)
        return torch.cat([input_ids, torch.tensor([[WORDS.index(word) for word in REPLY]])], dim=1)


def _image_pixels(images, return_tensors='pt', **settings):
    """Each picture as (3, 2, 2): its mean colour in every pixel."""
    return {'pixel_values': torch.stack([torch.tensor(np.asarray(image, np.float32).mean((0, 1)) / 255)
                                         [:, None, None].expand(3, 2, 2) for image in images])}


def _clip_patches(videos, video_metadata=None, return_tensors='pt'):
    """A clip as flattened patches: two frames per time step, one patch per step."""
    frames = torch.tensor(np.asarray(videos[0], np.float32)) / 255
    steps = len(frames) // 2
    patches = torch.stack([torch.cat([frames[2 * k:2 * k + 2].mean((0, 1, 2)), torch.ones(1)])
                           for k in range(steps)])
    return {'pixel_values_videos': patches, 'video_grid_thw': torch.tensor([[steps, 1, 1]])}


_clip_patches.temporal_patch_size, _clip_patches.fps = 2, 2


def _expected(module, rows, block):
    """The output of ``blocks[block]`` for input rows, computed here, not by an extractor."""
    x = torch.as_tensor(rows, dtype=torch.float32)
    with torch.no_grad():
        for index in range(block):
            x = torch.tanh(module.blocks[index](x))
        return module.blocks[block](x).numpy()    # a block's own output, before the next tanh


def _mean_colours(stimuli):
    from PIL import Image
    return [[*(np.asarray(Image.open(path).convert('RGB'), np.float32).mean((0, 1)) / 255), 1.0]
            for path in stimuli['image_file_name']]


class FakeProcessor:
    """A chat processor in the flattened-patch layout: word tokens, and one patch of four numbers
    per picture (its mean colour and 1)."""

    def __init__(self):
        self.tokenizer = _tokenizer()
        self.image_processor = _image_pixels
        self.video_processor = _clip_patches

    def apply_chat_template(self, messages, add_generation_prompt=False, **_):
        def words(content):
            return content if isinstance(content, str) else ' '.join(
                '<image>' if part['type'] in ('image', 'video') else part.get('text', '') for part in content)
        return ' '.join(f"{m['role']} : {words(m['content'])}" for m in messages) + (
            ' assistant :' if add_generation_prompt else '')

    def __call__(self, text, images=None, videos=None, return_tensors='pt', padding=True, **_):
        # The keys of the Qwen3-VL processor: input_ids and attention_mask; with pictures also
        # pixel_values and image_grid_thw; with clips pixel_values_videos and video_grid_thw.
        inputs = dict(self.tokenizer(text, return_tensors='pt', padding=True, add_special_tokens=False))
        if videos:
            inputs.update(_clip_patches(videos))
        if images:
            inputs['pixel_values'] = torch.tensor(          # one flattened patch for each picture
                [[*(np.asarray(image, np.float32).mean((0, 1)) / 255), 1.0] for image in images])
            inputs['image_grid_thw'] = torch.tensor([[1, 1, 1]] * len(images))
        return transformers.BatchFeature(inputs)


@pytest.fixture(autouse=True)
def no_checkpoint(monkeypatch):
    """Every real load refuses; the stand-in class and processor take their place."""
    import brainscore.models._downloads as downloads
    import brainscore_core.hf_compat as hf_compat

    def refuse(*args, **kwargs):
        raise AssertionError('a test must not load a checkpoint')
    monkeypatch.setattr(transformers.PreTrainedModel, 'from_pretrained', classmethod(refuse))
    monkeypatch.setattr(transformers.AutoProcessor, 'from_pretrained', lambda *a, **k: FakeProcessor())
    # The first lazy loads above can put another module object under the name; the
    # builder imports the one there now.
    monkeypatch.setattr(sys.modules['transformers'], 'TinyVLMForConditionalGeneration', TinyVLM, raising=False)
    monkeypatch.setattr(downloads, 'hf_preflight', lambda *a, revision=None, **k: {'local_files_only': True})
    monkeypatch.setattr(hf_compat, 'pin_image_processor', lambda processor, *a, **k: processor)
    monkeypatch.setattr('brainscore.model_helpers._device.select_device', lambda device=None: 'cpu')
    monkeypatch.setenv('RESULTCACHING_DISABLE', '1')
    TinyVLM.loads.clear()


def _build(**settings):
    return vlm.build_vlm_subject('tiny-vlm', 'Org/Tiny-VLM', 'TinyVLMForConditionalGeneration',
                                 vision=('model.visual', 'blocks'), language=('model.language_model', 'layers'),
                                 dtype='float32', download_gb=0.1, **settings)


def _pictures(tmp_path, n=2):
    from PIL import Image
    paths = []
    for index in range(n):
        paths.append(str(tmp_path / f'picture{index}.png'))
        Image.new('RGB', (8, 8), (40 * index, 90, 200)).save(paths[-1])
    stimuli = StimulusSet({'stimulus_id': [f'p{i}' for i in range(n)], 'image_file_name': paths})
    stimuli.identifier = 'vlm-builder-pictures'
    return stimuli


def test_regions_are_the_stated_depths_of_each_part():
    subject = _build()
    layers = subject.region_layer_map
    # 12 vision blocks: index f * 11 rounded half up; 4 language layers: 0.67 * 3 -> 2.
    assert {region: layers[region] for region in ('V1', 'V2', 'V4', 'IT', 'VWFA')} == {
        'V1': 'blocks.1', 'V2': 'blocks.3', 'V4': 'blocks.6', 'IT': 'blocks.10', 'VWFA': 'blocks.10'}
    assert layers['language_system'].name == 'layers.2'
    assert layers['language_system'].modality == ('text', 'vision')


def test_declarations_follow_from_the_parts():
    subject = _build()
    assert {'vision:image', 'text'} <= subject.in_channels and 'vision:video' not in subject.in_channels
    assert {'neural:V1', 'neural:IT', 'neural:language_system', 'behavior:choice', 'behavior:text',
            'behavior:rating', 'behavior:probabilities'} <= subject.out_channels
    assert 'neural:A1' not in subject.out_channels
    assert 'vision:video' in _build(video=True).in_channels


def test_the_registration_states_the_part_for_probabilities():
    inner = _build(probabilities=('likelihood', 'softmax'))._subject
    assert inner.capability_config['behavior-sessions']['behavior:probabilities'] == ('likelihood', 'softmax')
    assert _build()._subject.capability_config['behavior-sessions']['behavior:probabilities'] == 'readout'


def test_image_processor_kwargs_record_the_vision_part_with_pca():
    from brainscore_vision.model_helpers.activations.pca import LayerPCA
    from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper
    image = _build(image_processor_kwargs={'do_image_splitting': False})._subject.extractor['vision']
    assert isinstance(image, PytorchWrapper) and LayerPCA.is_hooked(image)
    with pytest.raises(ValueError, match='video'):
        _build(image_processor_kwargs={}, video=True)


def test_image_processor_kwargs_give_the_vision_part_whole_pictures(tmp_path, monkeypatch):
    from brainscore_vision.model_helpers.activations.pca import LayerPCA
    monkeypatch.setattr(LayerPCA, 'hook', classmethod(lambda cls, extractor, n_components: None))  # no ImageNet fit
    subject = _build(image_processor_kwargs={})
    pictures = _pictures(tmp_path)
    pictures.stimulus_paths = dict(zip(pictures['stimulus_id'], pictures['image_file_name']))
    session = stimulus_session(pictures, ['neural:IT'], TaskContext(task_type='passive'))
    subject.participate(session)
    # The stand-in image processor gives each picture its mean colour; the vision part reads its first four values.
    colours = [[row[0]] * 4 for row in _mean_colours(pictures)]     # (3, 2, 2) of one colour: red first
    expected = _expected(subject._subject._model.model.visual, colours, 10)
    assert np.allclose(session.collect('neural:IT').values, expected, atol=1e-6)


def test_precision_and_device_map_reach_the_load():
    vlm.build_vlm_subject('tiny-vlm', 'Org/Tiny-VLM', 'TinyVLMForConditionalGeneration',
                          vision=('model.visual', 'blocks'), language=('model.language_model', 'layers'),
                          dtype='bfloat16', download_gb=0.1, device_map='auto')
    hf_id, settings = TinyVLM.loads[-1]
    assert (hf_id, settings['dtype'], settings['device_map']) == ('Org/Tiny-VLM', torch.bfloat16, 'auto')
    assert 'max_memory' in settings and settings['local_files_only'] is True


def test_every_extractor_keeps_the_loaded_placement(monkeypatch):
    """A device map decides where each part is: no extractor moves a part to its own default device."""
    monkeypatch.setattr('brainscore.model_helpers._device.select_device',
                        lambda device=None: torch.device(device) if device else torch.device('meta'))
    for settings in ({}, {'image_processor_kwargs': {}}):
        inner = _build(device_map='auto', **settings)._subject
        for key in ('vision', 'text'):
            module = inner.extractor[key]._model
            assert {p.device.type for p in module.parameters()} == {'cpu'}, (settings, key)


class _PlacedVLM(TinyVLM):
    """A checkpoint loaded with a device map: ``PLACES`` is its map; ``'meta'`` leaves its weights
    on meta (offloaded between calls)."""
    PLACES = {}

    @classmethod
    def from_pretrained(cls, hf_id, **settings):
        network = cls()
        if cls.PLACES == 'meta':
            return network.to('meta')
        network.hf_device_map = dict(cls.PLACES)
        return network


@pytest.mark.parametrize('places, refused', [
    ('meta', True),
    ({'model.visual': 0, 'model.language_model': 'cpu', 'lm_head': 'cpu'}, True),
    ({'model.visual': 0, 'model.language_model': 'disk', 'lm_head': 0}, True),
    ({'model.visual': 0, 'model.language_model': 1, 'lm_head': 1}, False),      # several accelerators
    ({'': 'cpu'}, False),                                                        # the CPU alone
])
def test_a_device_map_that_offloads_is_refused_before_any_session(monkeypatch, places, refused):
    monkeypatch.setattr(_PlacedVLM, 'PLACES', places)
    monkeypatch.setattr(sys.modules['transformers'], 'PlacedVLMForConditionalGeneration', _PlacedVLM, raising=False)

    def build():
        return vlm.build_vlm_subject('placed-vlm', 'Org/Placed-VLM', 'PlacedVLMForConditionalGeneration',
                                     vision=('model.visual', 'blocks'), language=('model.language_model', 'layers'),
                                     dtype='float32', download_gb=0.1, device_map='auto')
    if refused:
        with pytest.raises(ValueError, match='offloads'):
            build()
    else:
        assert 'neural:IT' in build().out_channels


def test_a_bfloat16_pixel_part_records_float32_activity(tmp_path, monkeypatch):
    """The registered precision of a pixel-input vision part: it computes in bfloat16 and its
    activity is exported as float32 (NumPy has no bfloat16)."""
    from brainscore_vision.model_helpers.activations.pca import LayerPCA
    monkeypatch.setattr(LayerPCA, 'hook', classmethod(lambda cls, extractor, n_components: None))
    subject = vlm.build_vlm_subject('tiny-vlm', 'Org/Tiny-VLM', 'TinyVLMForConditionalGeneration',
                                    vision=('model.visual', 'blocks'), language=('model.language_model', 'layers'),
                                    dtype='bfloat16', download_gb=0.1, image_processor_kwargs={})
    assert {p.dtype for p in subject._subject._model.model.visual.parameters()} == {torch.bfloat16}
    pictures = _pictures(tmp_path)
    pictures.stimulus_paths = dict(zip(pictures['stimulus_id'], pictures['image_file_name']))
    session = stimulus_session(pictures, ['neural:IT'], TaskContext(task_type='passive'))
    subject.participate(session)
    values = session.collect('neural:IT').values
    assert values.dtype == np.float32 and values.shape == (2, 4) and np.isfinite(values).all()


@pytest.mark.parametrize('dtype', [torch.float32, torch.float16])
def test_other_dtypes_export_as_the_legacy_wrapper_exports_them(dtype):
    from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper
    torch.manual_seed(0)
    network = torch.nn.Sequential(torch.nn.Linear(4, 4)).to(dtype)
    images = [np.random.RandomState(i).rand(4).astype(np.float32) for i in range(3)]
    legacy = PytorchWrapper(model=network, preprocessing=None, identifier='legacy', device='cpu')
    ours = vlm._pixel_extractor()(model=network, preprocessing=None, identifier='ours', device='cpu')
    expected, got = legacy.get_activations(images, ['0'])['0'], ours.get_activations(images, ['0'])['0']
    assert got.dtype == expected.dtype and np.array_equal(got, expected)


def test_a_pixel_part_recorded_through_pca_takes_no_lesion():
    """PCA components are not the units a lesion addresses: no intervention part, no
    perturbation, and induced dyslexia is N/A, with the reason in the provenance."""
    from brainscore.benchmarks.induced_dyslexia.benchmark import InducedDyslexia
    from brainscore_core.compatibility import CompatibilityError, check_compatibility
    subject = _build(image_processor_kwargs={})
    assert 'perturbation' not in subject.out_channels and 'lesion' not in subject.in_channels
    assert 'LayerPCA' in subject._provenance['intervention']
    with pytest.raises(CompatibilityError, match='perturbation'):
        check_compatibility(subject, InducedDyslexia(reading_benchmark=object(), localizer_stimuli=None,
                                                     identifier='induced-dyslexia-stand-in'))
    assert _build()._provenance['intervention'] == 'on'


def test_a_stated_package_that_is_missing_is_named_before_any_load(monkeypatch):
    """A processor that imports a package beyond the reference environment: the registration
    states it with its extra, and a load without it says what to install, before any download."""
    import importlib.util
    from brainscore import LoadError, model_registry
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, 'find_spec',
                        lambda name, *a, **k: None if name == 'num2words' else real(name, *a, **k))
    with pytest.raises(LoadError, match=r"'smolvlm2-256m' needs the package 'num2words', which is not "
                                        r"installed\. Next step: .*\[smolvlm\]"):
        model_registry['smolvlm2-256m']()
    assert TinyVLM.loads == []
    import tomllib
    from pathlib import Path
    extras = tomllib.loads((Path(__file__).parents[1] / 'pyproject.toml').read_text())['project']['optional-dependencies']
    assert any(requirement.startswith('num2words') for requirement in extras['smolvlm'])


def test_a_missing_class_is_named_before_the_download_check(monkeypatch):
    import brainscore.models._downloads as downloads

    def download_needed(*args, **kwargs):
        raise RuntimeError('download the checkpoint first')
    monkeypatch.setattr(downloads, 'hf_preflight', download_needed)
    with pytest.raises(ImportError, match='NoSuchVLMForConditionalGeneration'):
        vlm.build_vlm_subject('tiny-vlm', 'Org/Tiny-VLM', 'NoSuchVLMForConditionalGeneration',
                              vision=('model.visual', 'blocks'), language=('model.language_model', 'layers'),
                              dtype='float32', download_gb=0.1)


def test_a_neural_session_records_the_vision_part(tmp_path):
    subject = _build()
    session = stimulus_session(_pictures(tmp_path), ['neural:IT', 'neural:V1'], TaskContext(task_type='passive'))
    subject.participate(session)
    responses = {event.channel: event.payload for event in session.emitted}
    visual = subject._subject._model.model.visual
    pictures = _pictures(tmp_path)
    assert np.allclose(responses['neural:IT'].values, _expected(visual, _mean_colours(pictures), 10), atol=1e-6)
    assert np.allclose(responses['neural:V1'].values, _expected(visual, _mean_colours(pictures), 1), atol=1e-6)
    assert responses['neural:IT'].attrs['provenance']['region_layer_map_status'].startswith(vlm.DEPTH_HYPOTHESIS)


def _clip(folder, text=None):
    import cv2
    path = str(folder / 'clip.mp4')
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), 4, (8, 8))
    for frame in range(4):
        writer.write(np.full((8, 8, 3), 60 * frame, np.uint8))
    writer.release()
    stimuli = StimulusSet({'stimulus_id': ['c0'], 'video_path': [path],
                           **({'sentence': [text]} if text else {})})
    stimuli.identifier = 'vlm-builder-clip' + ('-text' if text else '')
    return stimuli


def test_with_video_the_language_layer_is_recorded_during_an_answer_to_a_clip(tmp_path):
    from brainscore_core.compatibility import check_compatibility
    from brainscore_core.responses import Text
    subject = _build(video=True)
    assert 'vision:video' in subject.output_inputs['neural:language_system']
    assert 'vision:video' not in _build().output_inputs['neural:language_system']
    clip_language = SimpleNamespace(required_input_channels=frozenset({'vision:video'}),
                                    requested_output_channels=frozenset({'neural:language_system'}),
                                    trial_memory='none', identifier='clip-language')
    assert check_compatibility(subject, clip_language).kind == 'full'
    session = stimulus_session(_clip(tmp_path, text='the cat sat'), ['behavior:text', 'neural:language_system'],
                               TaskContext(response=Text(max_tokens=2), present=('video', 'text')))
    subject.participate(session)
    assert session.collect('neural:language_system').shape[0] == 1
    assert list(session.collect('behavior:text').values) == ['dog']


def test_a_choice_session_is_answered_by_the_reply(tmp_path):
    subject = _build()
    pictures = _pictures(tmp_path)
    session = stimulus_session(pictures, ['behavior:choice', 'neural:IT'], TaskContext(response=Choice(['cat', 'dog'])))
    subject.participate(session)
    choices = session.collect('behavior:choice')
    assert list(choices.coords['choice'].values[choices.values.argmax(1)]) == ['dog', 'dog']
    # IT is recorded during the answer, from the pictures the reply was shown.
    expected = _expected(subject._subject._model.model.visual, _mean_colours(pictures), 10)
    assert np.allclose(session.collect('neural:IT').values.reshape(2, -1), expected, atol=1e-6)


def test_a_lesion_reaches_the_named_part_and_is_undone(tmp_path):
    from brainscore_core.events import Perturbation, Selection, StateChange
    from brainscore_core.streaming_helpers import apply_state_change
    subject = _build()
    assert {'lesion', 'stimulation', 'pharmacological'} <= subject.in_channels
    assert 'perturbation' in subject.out_channels
    block = subject._subject._model.model.visual.blocks[10]
    x = torch.ones(1, 4)
    before = block(x).abs().sum()
    record = apply_state_change(subject, StateChange(kind='ablation', target=Selection(layer='blocks.10'),
                                                     perturbation=Perturbation(kind='zero')))
    assert block(x).abs().sum() == 0
    apply_state_change(subject, StateChange(kind='reset', handle_id=record.handle_id))
    assert block(x).abs().sum() == before


@pytest.fixture
def replies(monkeypatch):
    """Set the words the stand-ins write for this test."""
    def set_reply(*words):
        monkeypatch.setattr(sys.modules[__name__], 'REPLY', list(words))
    return set_reply


def _one_game(subject, seed=1, steps=3):
    from brainscore.harnesses.grid_game import GridGameEnv, play_game
    return play_game(subject, GridGameEnv(size=5, seed=seed, max_steps=steps))


def test_the_model_plays_the_grid_game_with_a_legal_action_each_step(replies, monkeypatch):
    from brainscore.harnesses.grid_game import ACTIONS
    replies('Action', ':', '1')
    shown = []
    original = FakeProcessor.apply_chat_template

    def record(self, messages, **settings):
        shown.append(messages)
        return original(self, messages, **settings)
    monkeypatch.setattr(FakeProcessor, 'apply_chat_template', record)
    subject = _build()
    assert 'motor' in subject.out_channels
    assert {'observation', 'instruction', 'reward'} <= subject.in_channels
    game = _one_game(subject)
    assert game['actions'] and set(game['actions']) == {1} and all(a in ACTIONS for a in game['actions'])
    trace = subject._subject._policy.trace
    assert [step['fallback'] for step in trace] == [False] * len(game['actions'])
    # Asked as an API model is: one user turn, the api_policy text, then the frame.
    turn = shown[-1][-1]['content']
    assert [part['type'] for part in turn] == ['text', 'image']
    assert turn[0]['text'].startswith('You control an agent in a grid world') and 'Action: <number>' in turn[0]['text']
    subject.reset()
    assert trace == []


def test_an_unusable_reply_takes_a_seeded_random_legal_action(replies):
    from brainscore.harnesses.grid_game import ACTIONS
    replies('dog')
    first, second = _one_game(_build()), _one_game(_build())
    assert all(a in ACTIONS for a in first['actions']) and first['actions'] == second['actions']


def test_the_grid_game_is_compatible_and_scores_through_participate(replies):
    from brainscore import benchmark_registry
    from brainscore_core.compatibility import check_compatibility
    replies('Action', ':', '1')
    benchmark = benchmark_registry['GridGame-reach-5x5']()
    assert check_compatibility(_build(), benchmark).kind == 'full'
    assert 'motor' not in _build(policy=False).out_channels
    score = brainscore.score(_build(), benchmark, check_mem=False)
    assert 0 <= float(score.attrs['success_rate']) <= 1


def test_a_motor_benchmark_without_an_observation_is_not_applicable():
    """The policy acts on the observation's frame: motor is answered from an observation only, so
    a motor task from text alone is N/A before any compute; images and text keep their outputs."""
    from brainscore_core.compatibility import CompatibilityError, check_compatibility
    subject = _build()
    assert subject.output_inputs['motor'] == {'observation'}

    def benchmark(inputs, outputs):
        return SimpleNamespace(required_input_channels=frozenset(inputs), identifier='declarations',
                               requested_output_channels=frozenset(outputs), trial_memory='none')
    with pytest.raises(CompatibilityError, match='motor'):
        check_compatibility(subject, benchmark({'text'}, {'motor'}))
    assert check_compatibility(subject, benchmark({'vision:image'}, {'neural:IT'})).kind == 'full'
    assert 'motor' not in _build(policy=False).output_inputs


def test_the_induced_dyslexia_benchmarks_are_compatible():
    from brainscore.benchmarks.induced_dyslexia.benchmark import InducedDyslexia
    from brainscore_core.compatibility import check_compatibility
    benchmark = InducedDyslexia(reading_benchmark=object(), localizer_stimuli=None,
                                identifier='induced-dyslexia-stand-in')
    assert check_compatibility(_build(), benchmark).kind == 'full'
    assert 'perturbation' not in _build(intervention=False).out_channels


class _MeanIT(BenchmarkBase):
    """The mean IT response to two pictures."""

    def __init__(self, stimuli):
        self.stimulus_set = stimuli
        self.required_input_channels = frozenset({'vision:image'})
        self.requested_output_channels = frozenset({'neural:IT'})
        super().__init__(identifier='vlm-builder-mean-it', version=1, parent='neural', ceiling=None)

    def __call__(self, subject):
        from brainscore.benchmarks import benchmark_score, not_estimated
        session = stimulus_session(self.stimulus_set, ['neural:IT'], TaskContext(task_type='passive'))
        subject.participate(session)
        self._ceiling = not_estimated()
        return benchmark_score(self, raw=float(session.collect('neural:IT').values.mean()), metric='mean')


def test_the_depth_hypothesis_reaches_the_score(tmp_path):
    score = brainscore.score(_build(), _MeanIT(_pictures(tmp_path)), check_mem=False)
    registration = [entry['registration'] for entry in score.attrs['provenance'] if 'registration' in entry]
    status = registration[0]['region_layer_map_status']
    assert status.startswith(vlm.DEPTH_HYPOTHESIS) and status.endswith('no layer search')
    assert all(f'{region} {depth:.2f}' in status for region, depth in vlm.DEPTH_TABLE['vision'].items())
    assert (registration[0]['checkpoint'], registration[0]['dtype']) == ('Org/Tiny-VLM', 'float32')


# --- every registration made with the builder -------------------------------------

class _Part(torch.nn.Module):
    """A model part with four blocks at the stated block path; it runs them in order."""

    def __init__(self, blocks, words=False):
        super().__init__()
        parent = self
        *names, last = blocks.split('.')
        for name in names:
            parent.add_module(name, torch.nn.Module())
            parent = getattr(parent, name)
        parent.add_module(last, torch.nn.ModuleList(torch.nn.Linear(4, 4) for _ in range(4)))
        self._path = blocks
        self.embed = torch.nn.Embedding(len(WORDS), 4) if words else None

    def embed_dtype(self):
        return next(self.parameters()).dtype

    def forward(self, pixel_values=None, input_ids=None, attention_mask=None, grid_thw=None,
                visual_pos_masks=None, **_):
        x = self.embed(input_ids) if self.embed is not None else (
            pixel_values.reshape(len(pixel_values), -1)[:, :4].to(self.embed_dtype()))
        for block in self.get_submodule(self._path):
            x = torch.tanh(block(x))
        return SimpleNamespace(last_hidden_state=x)


class _StatedLayout(torch.nn.Module):
    """A stand-in with its parts at the paths a registration states (a typo in a path fails
    here, as it would on the real class); it shows pictures to its vision part and writes 'dog'."""

    def __init__(self, vision, language, position_masks=()):
        super().__init__()
        torch.manual_seed(0)
        self._position_masks = tuple(position_masks)
        for (root, blocks), words in ((vision, False), (language, True)):
            *names, last = root.split('.')
            parent = self
            for name in names:
                if name not in parent._modules:
                    parent.add_module(name, torch.nn.Module())
                parent = parent._modules[name]
            parent.add_module(last, _Part(blocks, words))
        self._vision, self._language = vision[0], language[0]
        self.head = torch.nn.Linear(4, len(WORDS))

    @property
    def device(self):
        return self.head.weight.device

    def forward(self, input_ids, attention_mask=None, pixel_values=None, image_grid_thw=None,
                pixel_values_videos=None, video_grid_thw=None, **_):
        # The pictures and clips go through the vision part. A model whose registration states
        # position masks (Qwen3-VL: visual_pos_masks) also gives its language part the positions
        # of their tokens under those names, as Qwen3VLModel.forward does.
        visual = None
        for shown, grid in ((pixel_values, image_grid_thw), (pixel_values_videos, video_grid_thw)):
            if shown is not None:
                self.get_submodule(self._vision)(pixel_values=shown, grid_thw=grid)
                visual = input_ids == WORDS.index('<image>')
        positions = {name: visual for name in self._position_masks} if visual is not None else {}
        hidden = self.get_submodule(self._language)(
            input_ids=input_ids, attention_mask=attention_mask, **positions).last_hidden_state
        return SimpleNamespace(logits=self.head(hidden))

    def generate(self, input_ids, **inputs):
        self(input_ids=input_ids, **inputs)
        return torch.cat([input_ids, torch.tensor([[WORDS.index(word) for word in REPLY]])], dim=1)


def _builder_registrations():
    """The registrations whose plugin folder calls the builder (in its __init__.py or model.py)."""
    from pathlib import Path
    found = []
    for identifier, loader in sorted(model_registry.items()):
        module = sys.modules.get(getattr(loader, '__module__', ''))
        if module is None or not getattr(module, '__file__', None):
            continue
        folder = Path(module.__file__).parent
        sources = [folder / name for name in ('__init__.py', 'model.py') if (folder / name).exists()]
        if any('build_vlm_subject' in source.read_text(encoding='utf-8') for source in sources):
            found.append(identifier)
    return found


WORKED = {'qwen3-vl-2b', 'smolvlm2-256m'}


def _on_stand_ins(monkeypatch, folder):
    """Each registration made with the builder, built on a stand-in with its stated paths, in the
    registered precision. A pixel part's LayerPCA fits for real, with two components on four
    pictures in place of the ImageNet corpus."""
    import importlib
    from brainscore_vision.model_helpers.activations import pca
    corpus = list(_pictures(folder, n=4)['image_file_name'])
    monkeypatch.setattr(pca, '_get_imagenet_val', lambda num_images: corpus)
    hook = pca.LayerPCA.hook.__func__
    monkeypatch.setattr(pca.LayerPCA, 'hook', classmethod(
        lambda cls, extractor, n_components: hook(cls, extractor, n_components=2)))
    real = vlm.build_vlm_subject
    monkeypatch.setattr(vlm, '_refuse_missing', lambda identifier, requires: None)  # the stand-in has them

    def on_stand_in(*args, **kwargs):
        layout = _StatedLayout(kwargs['vision'], kwargs['language'],
                               kwargs.get('position_masks', ())).to(getattr(torch, kwargs['dtype']))
        monkeypatch.setattr(vlm, '_load', lambda *a: (layout, FakeProcessor()))
        return real(*args, **kwargs)
    identifiers = _builder_registrations()
    assert WORKED <= set(identifiers)
    for identifier in identifiers:
        package = model_registry[identifier].__module__
        for name in (package, f'{package}.model'):
            try:
                module = importlib.import_module(name)
            except ImportError:
                continue
            if hasattr(module, 'build_vlm_subject'):
                monkeypatch.setattr(module, 'build_vlm_subject', on_stand_in)
        yield identifier, model_registry[identifier]()


def _given(subject, channel, folder):
    """The rows one small session gives on ``channel``; for an input, a session that uses it."""
    from brainscore_core.events import Perturbation, Selection, StateChange
    from brainscore_core.responses import Scale, Text
    from brainscore_core.streaming_helpers import apply_state_change
    pictures = _pictures(folder, n=4)
    pictures.stimulus_paths = dict(zip(pictures['stimulus_id'], pictures['image_file_name']))
    fitting = StimulusSet({'stimulus_id': list(pictures['stimulus_id']),
                           'image_file_name': list(pictures['image_file_name']),
                           'image_label': ['cat', 'dog', 'cat', 'dog']})
    fitting.identifier = 'vlm-builder-fitting'
    fitting.stimulus_paths = dict(pictures.stimulus_paths)
    sentences = StimulusSet({'stimulus_id': ['t0', 't1'], 'sentence': ['the cat sat', 'the dog sat']})
    sentences.identifier = 'vlm-builder-sentences'
    continuations = StimulusSet({'stimulus_id': ['t0', 't1'], 'sentence': ['the cat sat', 'the dog sat'],
                                 'options': [('cat', 'dog')] * 2})
    continuations.identifier = 'vlm-builder-continuations'
    choice = Choice(['cat', 'dog'])
    tasks = {
        'behavior': (pictures, TaskContext(response=choice)),
        'behavior:choice': (pictures, TaskContext(response=choice)),
        'behavior:probabilities': (pictures, TaskContext(response=choice, fitting_stimuli=fitting)),
        'behavior:rt': (pictures, TaskContext(response=Choice(['cat', 'dog'], reaction_time='surprisal'),
                                              fitting_stimuli=fitting)),
        'behavior:rating': (sentences, TaskContext(response=Scale(1, 7, 1))),
        'behavior:text': (sentences, TaskContext(response=Text(max_tokens=4))),
        'behavior:log_probabilities': (continuations, TaskContext(response=Choice(labels='options', verbatim=True))),
    }
    def record(stimuli, output):
        session = stimulus_session(stimuli, [output], TaskContext(task_type='passive'))
        subject.participate(session)
        return session.collect(output).values.copy()

    if channel == 'perturbation':
        # The lesion changes exactly the selected units of the recorded layer, leaves the other
        # units and the other part as they were, and is gone after its undo and after reset().
        intact, language = record(pictures, 'neural:IT'), record(sentences, 'neural:language_system')
        target = Selection(layer=subject.region_layer_map['IT'], indices=[0, 1])
        lesion = apply_state_change(subject, StateChange(kind='ablation', target=target,
                                                         perturbation=Perturbation(kind='zero')))
        lesioned = record(pictures, 'neural:IT')
        assert (lesioned[:, :2] == 0).all() and np.array_equal(lesioned[:, 2:], intact[:, 2:])
        assert (intact[:, :2] != 0).any()
        assert np.array_equal(record(sentences, 'neural:language_system'), language)
        apply_state_change(subject, StateChange(kind='reset', handle_id=lesion.handle_id))
        assert np.array_equal(record(pictures, 'neural:IT'), intact)
        apply_state_change(subject, StateChange(kind='ablation', target=target,
                                                perturbation=Perturbation(kind='drive', amount=2.0)))
        assert not np.array_equal(record(pictures, 'neural:IT'), intact)
        subject.reset()
        assert np.array_equal(record(pictures, 'neural:IT'), intact)
        return 1
    if channel == 'behavior:rating':
        # A rating on the scale is taken; one outside it is caught as invalid.
        global REPLY
        given, REPLY = REPLY, ['1']
        try:
            session = stimulus_session(sentences, [channel], tasks[channel][1])
            subject.participate(session)
            valid = session.collect(channel)
            REPLY = ['9']
            session = stimulus_session(sentences, [channel], tasks[channel][1])
            subject.participate(session)
            outside = session.collect(channel)
        finally:
            REPLY = given
        assert list(valid.values) == [1.0, 1.0] and set(valid['response_state'].values) == {'valid'}
        assert set(outside['response_state'].values) == {'invalid'}
        return len(valid)
    if channel == 'neural:A1':
        raise AssertionError('no small sound session yet: add one to _given for a registration with audio')
    if channel == 'motor':
        return len(_one_game(subject)['actions'])
    if channel == 'vision:video':
        stimuli, task, channel = _clip(folder), TaskContext(task_type='passive'), 'neural:IT'
    elif channel == 'neural:language_system':
        # Passive on text, then recorded during written answers to what else reaches the layer.
        answered = {'vision:image': pictures, 'vision:video': _clip(folder)}
        for shown in sorted(set(subject.output_inputs[channel]) & set(answered)):
            session = stimulus_session(answered[shown], ['behavior:text', channel],
                                       TaskContext(response=Text(max_tokens=2)))
            subject.participate(session)
            recorded = session.collect(channel)
            assert recorded.shape[0] == len(answered[shown]) and np.isfinite(recorded.values).all(), shown
        stimuli, task = sentences, TaskContext(task_type='passive')
    elif channel.startswith('neural:'):
        # A passive session presents what the recording extractor takes: text for the language layer.
        stimuli = sentences if 'text' in subject.output_inputs[channel] else pictures
        task = TaskContext(task_type='passive')
    else:
        assert channel in tasks, f'no small session for {channel}: add one to _given'
        stimuli, task = tasks[channel]
    session = stimulus_session(stimuli, [channel], task)
    subject.participate(session)
    answer = session.collect(channel)
    if channel.startswith('neural:') or channel in ('behavior:probabilities', 'behavior:log_probabilities'):
        assert np.isfinite(np.asarray(answer.values, dtype=float)).all(), channel
    if channel.startswith('neural:') and stimuli is pictures:
        _check_pixel_reduction(subject, channel, stimuli, answer)
    return answer.shape[0]


def _check_pixel_reduction(subject, channel, stimuli, answer):
    """A pixel-input vision part records its fitted LayerPCA components: the recorded values are
    the fitted reduction of the raw layer values, with one value per component."""
    from brainscore_vision.model_helpers.activations.pca import LayerPCA
    from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper
    image = subject._subject.extractor['vision']
    if not isinstance(image, PytorchWrapper):
        return
    hooks = [hook for hook in image._extractor._batch_activations_hooks.values() if isinstance(hook, LayerPCA)]
    assert len(hooks) == 1, f'the pixel path of {subject.identifier} applies no LayerPCA'
    layer = subject.region_layer_map[channel.split(':', 1)[1]]
    pca = hooks[0]._layer_pcas[layer]
    hooks[0].handle.disable()
    try:
        raw = image(list(stimuli['image_file_name']), layers=[layer]).values
    finally:
        hooks[0].handle.enable()
    assert answer.shape[1] == pca.n_components_ < raw.shape[1]
    assert np.allclose(answer.values, pca.transform(raw), atol=1e-5)


def test_every_builder_registration_gives_what_it_declares(monkeypatch, tmp_path):
    """Every output a registration made with the builder declares (and clips, when it takes
    them) comes out of one small session on its stand-in."""
    channel_of = {'vision': 'vision:image', 'video': 'vision:video', 'text': 'text', 'audio': 'audio'}
    for identifier, subject in _on_stand_ins(monkeypatch, tmp_path):
        inner = subject._subject
        assert subject.identifier == identifier
        assert subject._provenance['region_layer_map_status'].startswith(vlm.DEPTH_HYPOTHESIS), identifier
        assert {channel_of[key] for key in inner.extractor} <= subject.in_channels, identifier
        assert {f'neural:{region}' for region in inner.region_layer_map} <= subject.out_channels, identifier
        assert {'behavior:choice', 'behavior:probabilities', 'behavior:log_probabilities', 'behavior:rating',
                'behavior:rt', 'behavior:text', 'neural:VWFA'} <= subject.out_channels, identifier
        # motor and the policy's inputs come with the policy part, and only with it.
        if inner._policy is not None:
            assert 'motor' in subject.out_channels, identifier
            assert {'observation', 'instruction', 'reward'} <= subject.in_channels, identifier
        else:
            assert 'motor' not in subject.out_channels, identifier
            assert not {'observation', 'reward'} & subject.in_channels, identifier
        # The lesion inputs and their record come with the intervention part, and only with it.
        lesions = {'lesion', 'stimulation', 'pharmacological'}
        if inner._intervention is not None:
            assert lesions <= subject.in_channels and 'perturbation' in subject.out_channels, identifier
        else:
            assert not lesions & subject.in_channels and 'perturbation' not in subject.out_channels, identifier
        # The registered precision is the stand-in's precision.
        assert {str(p.dtype) for p in inner._model.parameters()} == {
            f"torch.{subject._provenance['dtype']}"}, identifier
        for channel in sorted(subject.out_channels) + sorted({'vision:video'} & subject.in_channels):
            assert _given(subject, channel, tmp_path) > 0, (identifier, channel)
        subject.reset()


@pytest.mark.parametrize('model_class, vision, language, config', [
    ('Qwen3VLForConditionalGeneration', 'model.visual.blocks', 'model.language_model.layers', lambda t: t.Qwen3VLConfig(
        text_config=dict(num_hidden_layers=2, hidden_size=64, intermediate_size=64, num_attention_heads=2,
                         num_key_value_heads=1, head_dim=32, rope_scaling={'rope_type': 'default', 'mrope_section': [8, 4, 4]}),
        vision_config=dict(depth=3, hidden_size=32, num_heads=2, intermediate_size=32, out_hidden_size=64,
                           deepstack_visual_indexes=[0, 1]))),
    ('SmolVLMForConditionalGeneration', 'model.vision_model.encoder.layers', 'model.text_model.layers', lambda t: t.SmolVLMConfig(
        text_config=dict(vocab_size=1000, pad_token_id=2, num_hidden_layers=3, hidden_size=64, intermediate_size=64,
                         num_attention_heads=2, num_key_value_heads=1),
        vision_config=dict(num_hidden_layers=2, hidden_size=32, intermediate_size=32, num_attention_heads=2))),
])
def test_the_worked_registrations_name_paths_of_their_real_classes(model_class, vision, language, config):
    """The real class, built from a small config on the meta device (no weights): each stated path
    is a list of blocks."""
    live = sys.modules['transformers']
    with torch.device('meta'):
        network = getattr(live, model_class)(config(live))
    for path in (vision, language):
        assert isinstance(network.get_submodule(path), torch.nn.ModuleList) and len(network.get_submodule(path)) > 1


def _wide_pictures(folder, n=2):
    """Pictures three times wider than high: a processor that tiles them gives crops."""
    from PIL import Image
    paths = []
    for index in range(n):
        paths.append(str(folder / f'wide{index}.png'))
        Image.new('RGB', (96, 32), (40 * index, 90, 200)).save(paths[-1])
    return paths


@pytest.mark.parametrize('processor, whole, tiled', [
    ('SmolVLMImageProcessor', {'do_image_splitting': False}, {'do_image_splitting': True}),
    ('Gemma3ImageProcessor', {'do_pan_and_scan': False}, {'do_pan_and_scan': True, 'pan_and_scan_min_crop_size': 8,
                                                           'pan_and_scan_max_num_crops': 4,
                                                           'pan_and_scan_min_ratio_to_activate': 1.0}),
    ('GotOcr2ImageProcessor', {'crop_to_patches': False}, {'crop_to_patches': True, 'min_patches': 2, 'max_patches': 6}),
])
def test_one_whole_image_per_picture_or_a_refusal(tmp_path, processor, whole, tiled):
    """The installed processors of the families: the stated settings give one whole image for
    each picture; settings that give tiles or crops are refused with the setting to state."""
    small = {'SmolVLMImageProcessor': dict(size={'longest_edge': 96}, max_image_size={'longest_edge': 32}),
             'Gemma3ImageProcessor': dict(size={'height': 32, 'width': 32}),
             'GotOcr2ImageProcessor': dict(size={'height': 32, 'width': 32})}
    image_processor = getattr(sys.modules['transformers'], processor)(**small[processor])
    paths = _wide_pictures(tmp_path)
    pixels = vlm._whole_images(paths, image_processor, whole)
    assert pixels.shape == (2, 3, 32, 32)
    with pytest.raises(ValueError, match='not one whole image'):
        vlm._whole_images(paths, image_processor, tiled)


class _BuiltMasks(torch.nn.Module):
    """A language part that receives the causal masks its parent built, as Gemma 3's does: a
    mapping of 4-D masks under ``attention_mask``, with the prompt as ``inputs_embeds``."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.layers = torch.nn.ModuleList(torch.nn.Linear(4, 4) for _ in range(2))

    def forward(self, input_ids=None, inputs_embeds=None, attention_mask=None, **_):
        x = inputs_embeds
        for layer in self.layers:
            x = torch.tanh(layer(x))
        return SimpleNamespace(last_hidden_state=x)


def test_a_pass_with_causal_masks_built_by_the_parent_is_recorded_at_its_last_token():
    """One prompt, so the 4-D causal masks hold no padding: the recorded token is the last one."""
    from brainscore.model_helpers.text_wrapper import TextWrapper
    network = _BuiltMasks()
    wrapper = TextWrapper(network, None, identifier='built-masks', device='cpu')
    embeds = torch.randn(1, 5, 4)
    masks = {'full_attention': torch.zeros(1, 1, 5, 5), 'sliding_attention': torch.zeros(1, 1, 5, 5)}
    with wrapper.record(['layers.1']) as recording:
        network(inputs_embeds=embeds, attention_mask=masks)
        recorded = recording.take()['layers.1'].values
    with torch.no_grad():
        expected = network.layers[1](torch.tanh(network.layers[0](embeds)))[0, -1].numpy()
    assert np.allclose(recorded[0], expected, atol=1e-6)


@pytest.mark.parametrize('stated', [True, False])
def test_a_position_mask_is_recorded_only_when_the_registration_states_it(monkeypatch, tmp_path, stated):
    """A language part that also gets the positions of the visual tokens: with the mask stated the
    answering pass is recorded; without it the same pass is refused, as every unnamed mask is."""
    from brainscore_core.responses import Text
    layout = _StatedLayout(('model.visual', 'blocks'), ('model.language_model', 'layers'), ('visual_pos_masks',))
    monkeypatch.setattr(vlm, '_load', lambda *a: (layout, FakeProcessor()))
    subject = vlm.build_vlm_subject('tiny-vlm', 'Org/Tiny-VLM', 'TinyVLMForConditionalGeneration',
                                    vision=('model.visual', 'blocks'), language=('model.language_model', 'layers'),
                                    dtype='float32', download_gb=0.1,
                                    position_masks=('visual_pos_masks',) if stated else ())
    session = stimulus_session(_pictures(tmp_path), ['behavior:text', 'neural:language_system'],
                               TaskContext(response=Text(max_tokens=2)))
    if stated:
        subject.participate(session)
        assert session.collect('neural:language_system').shape[0] == 2
    else:
        with pytest.raises(ValueError, match="visual_pos_masks"):
            subject.participate(session)

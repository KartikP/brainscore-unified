"""A recording during a task of the same input equals the passive recording, or is refused before any pass.

Each wrapper of ``brainscore.model_helpers`` records a task through the same
reduction and packaging functions as its passive call. The answering part here
shows each stimulus to the network as the wrapper does, so the network receives
the same input on both paths. Every cell of the grid below then ends in one of
two outcomes: the task recording has the values, dtype and coordinates of the
passive recording, or the session is refused before any forward pass
completes. A model whose answering part prepares the stimulus in its own way (a
chat processor) records what the network received during the task; these tests
do not cover that case. Forward passes are counted after they complete.
"""
import functools

import numpy as np
import pytest
import torch

from brainscore import BrainScoreModel, LayerSelector
from brainscore_core.contract import TaskContext
from brainscore_core.responses import Choice
from brainscore_core.streaming import Session
from brainscore_core.streaming_helpers import EnvironmentSource, stimulus_session
from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet

from tests.brainscore_model import tiny_wrappers

pytestmark = pytest.mark.unit
pytest.importorskip('cv2')

PLAN = 'BRAINSCORE_REGIONS_PER_PASS'
TASK = TaskContext(instruction='Is it there?', response=Choice(['yes', 'no']))


def _names(assembly, dim):
    index = assembly.indexes.get(dim)
    names = [name for name in getattr(index, 'names', ()) if name and name != dim]
    return names + [name for name, coord in assembly.coords.items()
                    if coord.dims == (dim,) and name != dim and name not in names]


def assert_equal(task, passive):
    """Values, dtype, dimensions and every coordinate of the passive recording."""
    assert task.dims == passive.dims and task.dtype == passive.dtype
    np.testing.assert_array_equal(np.asarray(task.values), np.asarray(passive.values))
    for dim in passive.dims:
        for name in _names(passive, dim):
            assert list(task[name].values) == list(passive[name].values), name


def _counted(network):
    passes = []
    network.register_forward_hook(lambda *_: passes.append(1))
    return passes


def _first(stimuli, count, tag):
    rows = StimulusSet(stimuli.iloc[:count].reset_index(drop=True))
    rows.identifier = f'{stimuli.identifier}-{count}-{tag}'
    paths = getattr(stimuli, 'stimulus_paths', None)
    if paths:
        rows.stimulus_paths = {sid: paths[sid] for sid in rows['stimulus_id']}
    return rows


def _sessions(model, stimuli, regions, monkeypatch, plan, task=TASK):
    """``(task recording, passive recording)`` per region, each from its own session."""
    monkeypatch.setenv(PLAN, plan)
    outputs = [f'neural:{region}' for region in regions]
    passive = stimulus_session(stimuli, outputs)
    model.participate(passive)
    during = stimulus_session(stimuli, ['behavior:choice', *outputs], task)
    model.participate(during)
    return {o: (during.collect(o), passive.collect(o)) for o in outputs}


# ── The common grid: five wrappers, one or two presentations, passive batch 1 or 3,
#    one or two regions, both region plans, a one-pass answer or a generated one ──
#
# A task shows one stimulus per forward pass. The claim is exact equality for the same
# batch composition, so each passive pass also holds one stimulus: batch 3 runs with one
# presentation. Two stimuli in one passive pass can differ from two single passes in the
# last float32 bit, because a BLAS library may choose another kernel for another batch
# shape (measured on Linux CI: text and vlm_vision, at most 1.2e-7).

@pytest.mark.parametrize('answer', ['one pass', 'generated'])
@pytest.mark.parametrize('plan', ['all', 'one'])
@pytest.mark.parametrize('regions', [('V4',), ('V1', 'IT')])
@pytest.mark.parametrize('count, batch', [(1, 1), (2, 1), (1, 3)])
@pytest.mark.parametrize('kind', tiny_wrappers.KINDS)
def test_a_task_recording_of_the_same_input_equals_the_passive_recording(tmp_path, monkeypatch, kind, count, batch, regions,
                                                        plan, answer):
    wrapper, stimuli, selectors, network = tiny_wrappers.FACTORIES[kind](tmp_path)
    wrapper._batch_size = batch
    stimuli = _first(stimuli, count, f'{batch}{plan}')
    layer = selectors[regions[0]].name

    def reply(prompt):
        tiny_wrappers.show(wrapper, stimuli, prompt.stimulus_id, layer)
        if answer == 'generated':           # later passes: a new token, or the same input again
            if kind == 'text':
                with torch.no_grad():
                    network(input_ids=torch.tensor([[3]]))
            else:
                tiny_wrappers.show(wrapper, stimuli, prompt.stimulus_id, layer)
        return 'yes'
    model = BrainScoreModel(f'tiny-{kind}', extractor={tiny_wrappers.MODALITY[kind]: wrapper},
                            region_layer_map={r: selectors[r] for r in regions}, reply=reply)
    for task, passive in _sessions(model, stimuli, regions, monkeypatch, plan).values():
        assert_equal(task, passive)


class _Rows:
    def __init__(self, ids):
        self.ids, self.index = list(ids), 0

    def reset(self):
        self.index = 0
        return {'observation': {'stimulus_id': self.ids[0]}}

    def step(self, outputs):
        self.index += 1
        done = self.index == len(self.ids)
        return {'observation': {'stimulus_id': self.ids[min(self.index, len(self.ids) - 1)]}}, (
            'terminal' if done else None)


@pytest.mark.parametrize('kind', tiny_wrappers.KINDS)
def test_a_policy_step_of_the_same_input_records_as_passive_or_is_refused_before_any_pass(tmp_path, kind):
    wrapper, stimuli, selectors, network = tiny_wrappers.FACTORIES[kind](tmp_path)
    passes = _counted(network)

    def policy(row):
        tiny_wrappers.show(wrapper, stimuli, row['observation']['stimulus_id'], selectors['V4'].name)
        return {'motor': 0}
    model = BrainScoreModel(f'tiny-{kind}', extractor={tiny_wrappers.MODALITY[kind]: wrapper},
                            region_layer_map={'V4': selectors['V4']}, policy=policy)
    session = Session(EnvironmentSource(_Rows(stimuli['stimulus_id'])), ('motor', 'neural:V4'))
    if kind == 'video':                     # a step presents no clip, so there is no clock
        with pytest.raises(ValueError, match='clip for its clock'):
            model.participate(session)
        assert passes == [] and not session.emitted
        return
    model.participate(session)
    passive = stimulus_session(stimuli, ['neural:V4'])
    model.participate(passive)
    recorded, expected = session.collect('neural:V4'), passive.collect('neural:V4')
    assert recorded.dtype == expected.dtype
    np.testing.assert_array_equal(recorded.values, expected.values)


# ── Text: padding on either side, and the attention mask of the pass ──

class _Ids(torch.nn.Module):
    """Token ids as values: no position term, so padding on either side keeps each token's value."""

    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Identity()

    def forward(self, input_ids, attention_mask=None):
        return self.layer(input_ids[..., None].float())


class _Tokens:
    """One token per character (``a``=1, ``b``=2, ...), padded with 0 on ``side``."""

    model_max_length = 64

    def __init__(self, side):
        self.side, self.truncation_side = side, 'left'

    def __call__(self, texts, padding=True, truncation=False, max_length=None, return_tensors='pt', **_):
        ids = [[ord(c) - 96 for c in text] for text in texts]
        width = max(map(len, ids))
        pad = lambda row, fill: (row + [fill] * (width - len(row)) if self.side == 'right'
                                 else [fill] * (width - len(row)) + row)
        return {'input_ids': torch.tensor([pad(row, 0) for row in ids]),
                'attention_mask': torch.tensor([pad([1] * len(row), 0) for row in ids])}


@pytest.mark.parametrize('batch', [1, 3])
@pytest.mark.parametrize('aggregation', ['last', 'mean'])
@pytest.mark.parametrize('side', ['left', 'right'])
def test_text_of_unequal_length_padded_on_either_side(monkeypatch, side, aggregation, batch):
    """The last real token and the mean of the real tokens, whatever the padding side and batch."""
    from brainscore.model_helpers.text_wrapper import TextWrapper
    network, tokens = _Ids(), _Tokens(side)
    wrapper = TextWrapper(network, tokens, identifier='ids', layer_aggregation=aggregation, batch_size=batch,
                          device='cpu')
    stimuli = StimulusSet({'stimulus_id': ['x', 'y', 'z'], 'sentence': ['ab', 'abc', 'e']})
    stimuli.identifier = f'ids-{side}-{aggregation}-{batch}'
    texts = dict(zip(stimuli['stimulus_id'], stimuli['sentence']))

    def reply(prompt):
        network(**tokens([texts[prompt.stimulus_id]]))
        return 'yes'
    model = BrainScoreModel('ids', extractor={'text': wrapper}, region_layer_map={'L': 'layer'}, reply=reply)
    task, passive = _sessions(model, stimuli, ['L'], monkeypatch, 'all')['neural:L']
    assert_equal(task, passive)
    expected = {'last': [2.0, 3.0, 5.0], 'mean': [1.5, 2.0, 5.0]}[aggregation]
    assert passive.values[:, 0].tolist() == expected


def test_the_mask_of_the_pass_decides_the_text_reduction():
    """Token values [1, 2, 0] with mask [1, 1, 0]: last_token 2.0, mean_tokens 1.5, as __call__ gives."""
    from brainscore.model_helpers.text_wrapper import TextWrapper
    for aggregation, expected in (('last', 2.0), ('mean', 1.5)):
        network = _Ids()
        wrapper = TextWrapper(network, _Tokens('right'), identifier='ids', layer_aggregation=aggregation,
                              device='cpu')
        assert wrapper(['ab', 'abc'], layers=['layer']).values[0, 0] == expected
        with wrapper.record(['layer']) as recording:
            network(input_ids=torch.tensor([[1, 2, 0]]), attention_mask=torch.tensor([[1, 1, 0]]))
            assert recording.take()['layer'].values[0, 0] == expected


def test_a_text_pass_of_several_prompts_is_refused_before_it_runs():
    from brainscore.model_helpers.text_wrapper import TextWrapper
    network = _Ids()
    passes = _counted(network)
    wrapper = TextWrapper(network, _Tokens('right'), identifier='ids', device='cpu')
    with wrapper.record(['layer']):
        with pytest.raises(ValueError, match='one prompt per pass'):
            network(**_Tokens('right')(['ab', 'cd']))
    assert passes == []


# ── Audio: clips of one length and one chunk, and layers of different dtypes ──

class _Sound(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.low = torch.nn.Identity()
        self.high = torch.nn.Identity()

    def forward(self, input_values, attention_mask=None):
        low = self.low(input_values.to(torch.float16)[:, :, None])
        return self.high(low.to(torch.float64))


class _Pad:
    """Pads to the longest clip of the call, with no attention mask."""
    sampling_rate = 4

    def __call__(self, waves, **_):
        width = max(map(len, waves))
        return {'input_values': torch.tensor(np.stack([np.pad(w, (0, width - len(w))) for w in waves]))}


def _sound_subject(waves, **settings):
    from brainscore.model_helpers.audio_wrapper import AudioWrapper
    network = _Sound()
    wrapper = AudioWrapper(network, _Pad(), identifier='sound', device='cpu', batch_size=2,
                           audio_loader=lambda path, rate: waves[path], **settings)

    def reply(prompt):
        network(**_Pad()([waves[prompt.stimulus_id]]))
        return 'yes'
    model = BrainScoreModel('sound', extractor={'audio': wrapper}, reply=reply,
                            region_layer_map={'low': 'low', 'high': 'high'})
    stimuli = StimulusSet({'stimulus_id': list(waves), 'audio_path': list(waves)})
    stimuli.identifier = 'sound-' + '-'.join(f'{k}{len(v)}' for k, v in waves.items())
    return model, stimuli, _counted(network)


def test_audio_clips_of_unequal_length_are_refused_before_any_pass(monkeypatch):
    """Clips [1, 1] and [3, 3, 3, 3]: __call__ pads the first to [1, 1, 0, 0] (mean 0.5); one pass
    per clip gives 1.0, so the task recording is refused."""
    waves = {'a': np.array([1, 1], np.float32), 'b': np.array([3, 3, 3, 3], np.float32)}
    model, stimuli, passes = _sound_subject(waves)
    monkeypatch.setenv(PLAN, 'all')
    passive = stimulus_session(stimuli, ['neural:low'])
    model.participate(passive)
    assert passive.collect('neural:low').values.tolist() == [[0.5], [3.0]]
    passes.clear()
    with pytest.raises(ValueError, match='different lengths'):
        model.participate(stimulus_session(stimuli, ['behavior:choice', 'neural:low'], TASK))
    assert passes == []


def test_an_audio_clip_of_several_chunks_is_refused_before_any_pass():
    waves = {'a': np.ones(8, np.float32)}
    model, stimuli, passes = _sound_subject(waves, max_duration_sec=1)
    with pytest.raises(ValueError, match='chunks'):
        model.participate(stimulus_session(stimuli, ['behavior:choice', 'neural:low'], TASK))
    assert passes == []


@pytest.mark.parametrize('plan', ['all', 'one'])
@pytest.mark.parametrize('aggregation', ['mean', 'sequence'])
def test_audio_layers_of_different_dtypes_keep_their_dtype_during_a_task(monkeypatch, plan, aggregation):
    waves = {'a': np.array([0.1, 0.2, 0.3, 0.4], np.float32), 'b': np.array([1, 2, 3, 4], np.float32)}
    model, stimuli, passes = _sound_subject(waves, layer_aggregation=aggregation)
    recorded = _sessions(model, stimuli, ['low', 'high'], monkeypatch, plan)
    for channel, dtype in (('neural:low', np.float16), ('neural:high', np.float64)):
        task, passive = recorded[channel]
        assert task.dtype == dtype
        assert_equal(task, passive)


# ── Video: clocks, frames and windows decided from the stimuli ──

class _Clips(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.block = torch.nn.Identity()
        self.unused = torch.nn.Parameter(torch.zeros(1))         # the wrapper reads the network dtype

    def forward(self, video):                  # (B, T, C, H, W) -> (B, T, 1)
        return self.block(video.mean(dim=(2, 3, 4))[..., None])


def _clip_subject(durations, frames=None, **settings):
    from brainscore.model_helpers.video_wrapper import VideoWrapper
    network = _Clips()
    wrapper = VideoWrapper(network, preprocessing=lambda f: torch.tensor(np.stack(f), dtype=torch.float32),
                           identifier='clips', num_frames=2, device='cpu', **settings)
    frames = frames or {path: [1.0, 3.0] for path in durations}
    wrapper._frame_sampler = lambda path, num_frames, **_: [np.full((1, 1, 1), v) for v in frames[path]]
    wrapper._clip_duration_ms = lambda path: (durations[path], 2, 2.0)
    wrapper._sample_window = lambda path, win, nf, total, fps: (
        [np.full((1, 1, 1), v) for v in frames[path]], [False] * nf)

    def reply(prompt):
        path = prompt.stimulus_id
        network(torch.tensor(np.stack([np.full((1, 1, 1), v) for v in frames[path]]),
                             dtype=torch.float32)[None])
        return 'yes'
    model = BrainScoreModel('clips', extractor={'video': wrapper}, reply=reply,
                            region_layer_map={'IT': LayerSelector('block', modality='video')})
    stimuli = StimulusSet({'stimulus_id': list(durations), 'video_path': list(durations)})
    stimuli.identifier = 'clips-' + '-'.join(f'{d:g}' for d in durations.values())
    return model, stimuli, _counted(network)


@pytest.mark.parametrize('durations', [{'a': 1000.0, 'b': 1000.0}, {'a': 1000.0, 'b': 1030.0}])
def test_video_clips_of_one_clock_record_with_the_first_clip_clock(monkeypatch, durations):
    model, stimuli, _ = _clip_subject(durations, frames={'a': [1.0, 3.0], 'b': [5.0, 7.0]})
    task, passive = _sessions(model, stimuli, ['IT'], monkeypatch, 'all')['neural:IT']
    assert_equal(task, passive)
    assert list(task['time_bin_center_ms'].values) == [250.0, 750.0]


def test_video_clips_of_different_clocks_are_refused_before_any_pass():
    """Two clips of two steps, 1000 and 2000 ms: __call__ refuses them; so does the task."""
    model, stimuli, passes = _clip_subject({'a': 1000.0, 'b': 2000.0})
    with pytest.raises(ValueError, match='different clocks'):
        model.participate(stimulus_session(stimuli, ['neural:IT']))
    passes.clear()
    with pytest.raises(ValueError, match='different clocks'):
        model.participate(stimulus_session(stimuli, ['behavior:choice', 'neural:IT'], TASK))
    assert passes == []


def test_video_clips_of_different_frame_counts_are_refused_before_any_pass():
    model, stimuli, passes = _clip_subject({'a': 1000.0, 'b': 1000.0},
                                           frames={'a': [1.0, 3.0], 'b': [1.0, 3.0, 5.0]})
    with pytest.raises(ValueError, match='numbers of frames'):
        model.participate(stimulus_session(stimuli, ['behavior:choice', 'neural:IT'], TASK))
    assert passes == []


@pytest.mark.parametrize('strategy', ['block', 'causal'])
def test_a_clip_shorter_than_its_window_is_one_window_and_records_the_same_input_as_passive(monkeypatch, strategy):
    model, stimuli, _ = _clip_subject({'a': 1000.0, 'b': 1000.0}, frames={'a': [1.0, 3.0], 'b': [5.0, 7.0]},
                                      context_window_ms=2000.0, context_strategy=strategy)
    task, passive = _sessions(model, stimuli, ['IT'], monkeypatch, 'all')['neural:IT']
    assert_equal(task, passive)


def test_a_clip_of_several_windows_is_refused_before_any_pass():
    model, stimuli, passes = _clip_subject({'a': 3000.0}, context_window_ms=2000.0)
    with pytest.raises(ValueError, match='windows'):
        model.participate(stimulus_session(stimuli, ['behavior:choice', 'neural:IT'], TASK))
    assert passes == []


def test_vlm_clips_of_different_time_steps_are_refused_before_any_pass(tmp_path):
    wrapper, stimuli, selectors, network = tiny_wrappers.vlm_video(tmp_path)
    import cv2
    short = str(tmp_path / 'short.avi')
    writer = cv2.VideoWriter(short, cv2.VideoWriter_fourcc(*'MJPG'), 4.0, (16, 16))
    for _ in range(4):                                     # 1 s: one time step, the others have two
        writer.write(np.zeros((16, 16, 3), np.uint8))
    writer.release()
    clips = StimulusSet({'stimulus_id': ['c0', 'short'], 'video_path': [stimuli['video_path'][0], short]})
    clips.identifier = 'vlm-clips-of-two-lengths'
    passes = _counted(network)
    model = BrainScoreModel('v', extractor={'video': wrapper}, region_layer_map={'V4': selectors['V4']},
                            reply=lambda prompt: 'yes')
    with pytest.raises(ValueError, match='numbers of time steps'):
        model.participate(stimulus_session(clips, ['behavior:choice', 'neural:V4'], TASK))
    assert passes == []


# ── VLM batches: each image of a pass, and one clip per pass ──

class _Patches(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Identity()

    def forward(self, pixel_values, grid_thw=None):
        return self.layer(pixel_values)


def test_a_vlm_pass_over_two_images_of_the_same_input_gives_each_image_as_passive():
    """Two images of two patches, batched (2, 2, 1) with means 2 and 6: one part per image."""
    from brainscore.model_helpers.vlm_vision_wrapper import VLMVisionWrapper
    network = _Patches()
    wrapper = VLMVisionWrapper(network, None, identifier='patches', device='cpu')
    images = torch.tensor([[[1.0], [3.0]], [[5.0], [7.0]]])
    with wrapper.record(['layer']) as recording:
        network(images)
        taken = recording.take()['layer']
    assert taken.dims == ('presentation', 'part', 'neuroid')
    assert taken.values[0].tolist() == [[2.0], [6.0]]
    assert wrapper._per_image({'layer': images.numpy()}, 2, None)['layer'].tolist() == [[2.0], [6.0]]


def test_a_vlm_clip_pass_over_two_clips_is_refused_before_it_runs():
    from brainscore.model_helpers.vlm_video_wrapper import VLMVideoWrapper
    network = _Patches()
    passes = _counted(network)
    wrapper = VLMVideoWrapper(network, tiny_wrappers._ClipProcessors(), identifier='clips')
    with wrapper.record(['layer']):
        with pytest.raises(ValueError, match='one grid_thw row'):
            network(torch.tensor([[2.0]] * 4 + [[6.0]] * 4), grid_thw=torch.tensor([[1, 2, 2], [1, 2, 2]]))
    assert passes == []


# ── A later pass of one presentation: the same input is recorded once, other input is refused ──

@pytest.mark.parametrize('kind', ['audio', 'video', 'vlm_vision', 'vlm_video'])
def test_an_input_changed_in_place_between_passes_is_refused_before_the_later_pass(tmp_path, kind):
    wrapper, stimuli, selectors, network = tiny_wrappers.FACTORIES[kind](tmp_path)
    shown = {}
    original = network.forward

    def keep(*args, **kwargs):
        shown.setdefault('args', (args, kwargs))
        return original(*args, **kwargs)
    network.forward = keep
    passes = _counted(network)
    with wrapper.record([selectors['V4'].name], stimuli.iloc[:1]) as recording:
        tiny_wrappers.show(wrapper, stimuli, stimuli['stimulus_id'][0], selectors['V4'].name)
        args, kwargs = shown['args']
        tensor = next(v for v in (*args, *kwargs.values()) if torch.is_tensor(v) and v.is_floating_point())
        with torch.no_grad():
            tensor.add_(1.0)                                    # the same object, other values
            with pytest.raises(ValueError, match='other input'):
                network(*args, **kwargs)
        assert len(passes) == 1
        recording.take(stimuli.iloc[0])


# ── What a pass keeps: a copy of its first output, and the mask of either call form ──

class _Reused(torch.nn.Module):
    """Returns, and gives ``inner``, one buffer that each pass adds one to."""

    def __init__(self):
        super().__init__()
        self.inner = torch.nn.Identity()
        self.buffer = torch.zeros(1, 1, 1)

    def forward(self, input_ids=None, attention_mask=None):
        self.buffer += 1
        return self.inner(self.buffer)


@pytest.mark.parametrize('layer', ['inner', 'inner:input'])
def test_a_later_pass_does_not_change_the_kept_first_pass(layer):
    from brainscore.model_helpers.text_wrapper import TextWrapper
    network = _Reused()
    wrapper = TextWrapper(network, None, identifier='reused', device='cpu')
    with wrapper.record([layer]) as recording:
        network(input_ids=torch.tensor([[1]]))
        network(input_ids=torch.tensor([[1]]))
        assert recording.take()[layer].values[0, 0] == 1.0


@pytest.mark.parametrize('aggregation, expected', [('last', 2.0), ('mean', 1.5)])
def test_a_positional_attention_mask_reduces_the_text_as_a_keyword_mask(aggregation, expected):
    from brainscore.model_helpers.text_wrapper import TextWrapper
    network = _Ids()
    wrapper = TextWrapper(network, None, identifier='ids', layer_aggregation=aggregation, device='cpu')
    with wrapper.record(['layer']) as recording:
        network(torch.tensor([[1, 2, 0]]), torch.tensor([[1, 1, 0]]))
        assert recording.take()['layer'].values[0, 0] == expected


class _Variadic(_Ids):
    def forward(self, *args, **kwargs):
        return super().forward(*args, **kwargs)


class _EncoderMask(_Ids):
    def forward(self, input_ids, encoder_attention_mask=None):
        return super().forward(input_ids)


class _Wrapped(torch.nn.Module):
    """A generic wrapper: its forward passes everything on to the network it holds."""

    def __init__(self):
        super().__init__()
        self.inner = _Ids()

    def forward(self, *args, **kwargs):
        return self.inner(*args, **kwargs)


def _passes_on(forward):
    @functools.wraps(forward)
    def call(*args, **kwargs):
        return forward(*args, **kwargs)
    return call


class _Decorated(_Ids):
    forward = _passes_on(_Ids.forward)


@pytest.mark.parametrize('aggregation, expected', [('last', 2.0), ('mean', 1.5)])
@pytest.mark.parametrize('network, layer, call, refused', [
    (_Ids, 'layer', 'positional', False),
    (_Decorated, 'layer', 'positional', False),
    (_Variadic, 'layer', 'positional', True),
    (_Wrapped, 'inner.layer', 'positional', True),
    (_EncoderMask, 'layer', 'positional', True),
    (_EncoderMask, 'layer', 'keyword', True),
])
def test_a_mask_the_recording_cannot_name_is_refused_before_the_pass(
        network, layer, call, refused, aggregation, expected):
    """The mask is read by name: a pass whose mask the recording cannot name gives no value."""
    from brainscore.model_helpers.text_wrapper import TextWrapper
    network = network()
    passes = _counted(network)
    wrapper = TextWrapper(network, None, identifier='ids', layer_aggregation=aggregation, device='cpu')
    ids, mask = torch.tensor([[1, 2, 0]]), torch.tensor([[1, 1, 0]])
    with wrapper.record([layer]) as recording:
        if not refused:
            network(ids, mask)
            assert recording.take()[layer].values[0, 0] == expected
            return
        with pytest.raises(ValueError, match='may hold a mask'):
            network(ids, mask) if call == 'positional' else network(ids, encoder_attention_mask=mask)
        assert passes == []


def test_a_positional_attention_mask_reduces_the_sound_as_a_keyword_mask():
    from brainscore.model_helpers.audio_wrapper import AudioWrapper
    network = _Sound()
    wrapper = AudioWrapper(network, None, identifier='sound', device='cpu', target_sample_rate=4)
    wave, mask = torch.tensor([[2.0, 4.0, 9.0]]), torch.tensor([[1, 1, 0]])
    taken = []
    for call in (lambda: network(wave, mask), lambda: network(input_values=wave, attention_mask=mask)):
        with wrapper.record(['high']) as recording:
            call()
            taken.append(recording.take()['high'].values[0, 0])
    assert taken == [3.0, 3.0]


class _Features(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Identity()

    def forward(self, input_features=None, input_values=None, pixel_values=None):
        return self.layer(next(v for v in (input_features, input_values, pixel_values) if v is not None))


@pytest.mark.parametrize('call, refused', [
    (dict(input_features=torch.ones(2, 4, 1)), 'one clip'),
    (dict(pixel_values=torch.ones(1, 4, 1)), 'one clip'),
    (dict(input_features=torch.ones(1, 4, 1)), None),
])
def test_an_audio_pass_is_checked_before_it_runs(call, refused):
    from brainscore.model_helpers.audio_wrapper import AudioWrapper
    network = _Features()
    passes = _counted(network)
    wrapper = AudioWrapper(network, None, identifier='features', device='cpu', target_sample_rate=4)
    with wrapper.record(['layer']) as recording:
        if refused:
            with pytest.raises(ValueError, match=refused):
                network(**call)
            assert passes == []
        else:
            network(**call)
            assert recording.take()['layer'].values.shape == (1, 1)


# ── A custom extractor's own axis coordinates ──

class _Clocked:
    """A custom extractor: a ``time_bin`` axis named by its own coordinate (``clock`` per trial)."""
    identifier = 'clocked'

    def __init__(self, clocks):
        self.clocks = list(clocks)

    @staticmethod
    def _one(stimulus_ids, clock):
        from brainscore_core.supported_data_standards.brainio.assemblies import NeuroidAssembly
        return NeuroidAssembly(np.ones((len(stimulus_ids), 2, 1)), dims=['presentation', 'time_bin', 'neuroid'],
                               coords={'stimulus_id': ('presentation', list(stimulus_ids)), 'time_bin': clock,
                                       'neuroid_id': ('neuroid', ['L.0']), 'layer': ('neuroid', ['L'])})

    def __call__(self, stimuli, layers, **kwargs):
        return self._one(stimuli['stimulus_id'], self.clocks[0])

    def record(self, layers, stimuli=None):
        clocks, one = iter(self.clocks), self._one

        class Recording:
            def __enter__(self):
                return self

            def __exit__(self, *_):
                return False

            def take(self, row=None):
                return {'L': one(['?'], next(clocks))}
        return Recording()


@pytest.mark.parametrize('clocks', [[[10.0, 20.0]] * 2, [[10.0, 20.0], [10.0, 30.0]]])
def test_a_task_recording_keeps_the_axis_coordinates_of_a_custom_extractor(monkeypatch, clocks):
    stimuli = StimulusSet({'stimulus_id': ['a', 'b'], 'sentence': ['x', 'y']})
    stimuli.identifier = 'clocked'
    model = BrainScoreModel('clocked', extractor={'text': _Clocked(clocks)}, region_layer_map={'R': 'L'},
                            reply=lambda prompt: 'yes')
    if clocks[0] == clocks[1]:
        task, passive = _sessions(model, stimuli, ['R'], monkeypatch, 'all')['neural:R']
        assert_equal(task, passive)
        assert list(task['time_bin'].values) == [10.0, 20.0]
    else:
        with pytest.raises(ValueError, match="different 'time_bin' coordinates"):
            model.participate(stimulus_session(stimuli, ['behavior:choice', 'neural:R'], TASK))


@pytest.mark.parametrize('added', [('time_bin', [1, 2]), ('presentation', [1])])
@pytest.mark.parametrize('later', [True, False])
def test_a_coordinate_of_one_trial_only_is_refused(added, later):
    from brainscore._model.recording import _trials_to_assembly
    stimuli = StimulusSet({'stimulus_id': ['a', 'b']})
    plain = _Clocked._one(['?'], [10.0, 20.0])
    marked = plain.assign_coords(phase=added)
    trials = [{'L': plain}, {'L': marked}] if later else [{'L': marked}, {'L': plain}]
    with pytest.raises(ValueError, match="different 'phase' coordinates"):
        _trials_to_assembly(trials, stimuli, 'L', 'R')


def test_a_trial_with_other_coordinates_stops_the_task_after_its_pass():
    stimuli = StimulusSet({'stimulus_id': ['a', 'b', 'c'], 'sentence': ['x', 'y', 'z']})
    stimuli.identifier = 'clocked-three'
    answered = []
    model = BrainScoreModel('clocked', extractor={'text': _Clocked([[10.0, 20.0], [10.0, 30.0], [10.0, 20.0]])},
                            region_layer_map={'R': 'L'}, reply=lambda prompt: answered.append(prompt) or 'yes')
    with pytest.raises(ValueError, match="different 'time_bin' coordinates"):
        model.participate(stimulus_session(stimuli, ['behavior:choice', 'neural:R'], TASK))
    assert len(answered) == 2


# ---------------------------------------------------------------- xarray pins of brainscore._model.recording and brainscore._model.dispatch (tests/xarray_pins.json)

from types import SimpleNamespace as _Namespace  # noqa: E402

import pandas as _pd  # noqa: E402
import xarray as _xr  # noqa: E402

from brainscore_core.supported_data_standards.brainio.assemblies import (  # noqa: E402
    NeuroidAssembly as _NeuroidAssembly)
from tests.xarray_pin_support import (  # noqa: E402
    LaterForm, check_pin, later_form_recording, neuroids, one_layer, outcome, patched, pin_names)


def xarray_pin_cases():
    from brainscore._model import recording
    from brainscore._model.dispatch import _concat_modalities_along_neuroid, _layers_of
    first, second = neuroids().isel(presentation=[0]), neuroids().isel(presentation=[1])
    other_units = neuroids(neuroid_ids=['p1', 'p2', 'p3', 'p4']).isel(presentation=[1])
    yield 'recording/same_axes_other_stimulus', outcome(recording._same_axes, first, second)
    yield 'recording/same_axes_other_units', outcome(recording._same_axes, first, other_units)
    yield 'recording/same_axes_other_sizes', outcome(recording._same_axes, first, neuroids().isel(presentation=[1, 2]))

    shared = neuroids()
    shared.attrs['description'] = 'shared'
    yield 'dispatch/layers_of_one', outcome(_layers_of, shared, ['l2'])
    yield 'dispatch/layers_of_two', outcome(_layers_of, shared, ['l1', 'l2'])
    yield 'dispatch/layers_of_other_order', outcome(_layers_of, shared, ['l2', 'l1'])

    l1, l2 = one_layer('l1', [[1., 2.], [3., 4.]]), one_layer('l2', [[5.], [6.]])
    yield 'dispatch/concat_modalities', outcome(_concat_modalities_along_neuroid, [l1, l2], _xr)

    selector = _Namespace(required_layers=['l1', 'l2'], gathers_units=True, gather_units=lambda units: units)
    with patched(recording, region_selector=lambda owner, region: selector):
        yield 'recording/gather_region', outcome(recording.gather_region, None, 'IT', [l1, l2])

    extracted = {('l1', 'l2'): neuroids(), ('l3',): neuroids(scale=5., neuroid_ids=['m.l3.0', 'm.l3.1'], layers=['l3'])}
    selectors = {'IT': _Namespace(layer_paths=['l1', 'l2'], required_layers=['l1', 'l2'],
                                  gather_units=lambda units: units.isel(neuroid=[0, 3])),
                 'V4': _Namespace(layer_paths=['l3'], required_layers=['l3'], gather_units=lambda units: units)}
    request = recording.RecordingRequest(_Namespace(_region_modality_map={}))
    request.recording_regions = ['IT', 'V4']
    with patched(recording, region_selector=lambda owner, region: selectors[region],
                 extract_for_modality=lambda owner, stimuli, modality, layers: extracted[tuple(layers)]):
        yield 'recording/composite_regions', outcome(request.process_composite_regions, None, None)


@pytest.mark.parametrize('name', pin_names('tests.brainscore_model.test_task_recording_grid'))
def test_xarray_pin_result(name):
    check_pin('tests.brainscore_model.test_task_recording_grid', xarray_pin_cases, name)


@pytest.mark.parametrize('form', [lambda assembly: assembly, LaterForm], ids=['pinned', 'later'])
def test_xarray_later_form_trials_of_other_stimuli_have_the_same_axes(form):
    from brainscore._model.recording import _same_axes
    _same_axes(form(later_form_recording(stimuli=('a',))), form(later_form_recording(stimuli=('b',))))
    with pytest.raises(ValueError, match="Trials gave different 'neuroid(_id)?' coordinates on"):
        _same_axes(form(later_form_recording(stimuli=('a',))), form(later_form_recording(stimuli=('b',), unit='1')))


@pytest.mark.parametrize('old, new', [
    (np.array([b'm', b'n']), ['longer', 'label']),
    (np.array([1, 2]), ['one', 'two']),
    (np.array([1, 2]), ['1', '2']),
    (np.array([1, 2]), [1.5, 2.]),
    (np.array([1, 2], dtype=np.int8), [1, 300]),
    (np.array([1., 2.], dtype=np.float32), [0.1, 2.]),
    (np.array(['m', 'n']), [1, 2]),
    (np.array(['m', 'n']), ['longer', 'label']),
    (np.array(['m', 'n'], dtype=object), ['longer', 'label']),
], ids=['bytes_to_text', 'numbers_to_text', 'numbers_to_digits', 'numbers_to_fractions', 'small_to_large_numbers',
        'narrow_to_wide_fractions', 'text_to_numbers', 'text_to_text', 'objects_to_text'])
def test_xarray_later_form_a_level_shows_the_labels_of_its_index(old, new):
    """A new level takes the dtype of the old one only where that dtype holds each label."""
    from brainscore._xarray_forms import with_multi_index
    units = _NeuroidAssembly(np.zeros((1, 2)), dims=['presentation', 'neuroid'], coords={
        'stimulus_id': ('presentation', ['a']), 'label': ('neuroid', old), 'neuroid_num': ('neuroid', [0, 1])})
    index = _pd.MultiIndex.from_arrays([new, [0, 1]], names=['label', 'neuroid_num'])
    result = with_multi_index(units, 'neuroid', index)
    assert result['label'].values.tolist() == new == result.indexes['neuroid'].get_level_values('label').tolist()
    assert [type(value) for value in result['label'].values.tolist()] == [type(value) for value in new]

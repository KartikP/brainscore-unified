"""Clips prepared ahead of the network in ``VideoWrapper`` when its sampler and preprocessing carry ``rowwise``.

Each case compares the values with the present loop (no mark) bit for bit; a lost or a false mark runs the present
loop in the calling thread.
"""
import dataclasses
import functools
import sys
import threading
import weakref

import numpy as np
import pytest
import torch

from brainscore import rowwise
from brainscore.model_helpers.extractors import RowwiseMarkError, cache_signature
from brainscore.model_helpers.video_wrapper import VideoWrapper, default_uniform_frame_sampler
from brainscore_core.extraction_cache import file_inputs
from tests.test_model_helpers.test_video_wrapper import _make_tiny_video
from tests.test_model_helpers.test_wrapper_cache_guard import _VideoNet, _eighths, _frames_to_tensor

LAYERS = ['block', 'head']


class ClipError(Exception):
    pass


@pytest.fixture
def clips(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('RESULTCACHING_DISABLE', '1')
    paths = []
    for i in range(5):
        paths.append(str(tmp_path / f'clip{i}.mp4'))
        _make_tiny_video(tmp_path / f'clip{i}.mp4', n_frames=12, fps=5.0)
    return paths


@pytest.fixture(params=[0, 2], ids=['0 workers', '2 workers'])
def workers(request, monkeypatch):
    monkeypatch.setattr('brainscore.model_helpers._ahead.default_workers', lambda: request.param)
    return request.param


def _threads(function, seen):
    """``function``, recording the thread of each call in ``seen``."""
    def recorded(frames):
        seen.append(threading.get_ident())
        return function(frames)
    return recorded


def _marked_copy():
    """A new marked preprocessing; the shared ``_frames_to_tensor`` of the guard stays without the mark."""
    return rowwise(lambda frames: _frames_to_tensor(frames))


def _wrapper(preprocessing, sampler=default_uniform_frame_sampler, batch_size=2, model=None):
    return VideoWrapper(model or _eighths(_VideoNet(), 4), preprocessing, identifier='ahead-video', num_frames=4,
                        frame_sampler=sampler, batch_size=batch_size, device='cpu')


def _values(wrapper, paths):
    return wrapper._from_paths(paths, LAYERS).values


@pytest.mark.parametrize('batch_size', [1, 2])
def test_marked_inputs_run_ahead_with_the_values_of_the_present_loop(clips, workers, batch_size):
    present_threads, marked_threads = [], []
    present = _values(_wrapper(_threads(_frames_to_tensor, present_threads), batch_size=batch_size), clips)
    marked = rowwise(_threads(_frames_to_tensor, marked_threads))
    values = _values(_wrapper(marked, batch_size=batch_size), clips)
    assert values.tobytes() == present.tobytes() and values.dtype == present.dtype
    assert set(present_threads) == {threading.get_ident()} and len(present_threads) == len(clips)
    assert len(marked_threads) == len(clips) + 1                       # the first clip twice: the check
    assert (set(marked_threads) - {threading.get_ident()}) != set()    # the check runs in a worker


@pytest.mark.parametrize('lost', ['partial', 'lambda', 'wraps', 'sampler'])
def test_a_lost_mark_runs_the_present_loop_in_this_thread(clips, workers, lost):
    seen = []
    marked = rowwise(_threads(_frames_to_tensor, seen))
    preprocessing, sampler = {
        'partial': (functools.partial(marked), default_uniform_frame_sampler),
        'lambda': (lambda frames: marked(frames), default_uniform_frame_sampler),
        'wraps': (functools.wraps(marked)(lambda frames: marked(frames)), default_uniform_frame_sampler),
        'sampler': (marked, lambda path, num_frames: default_uniform_frame_sampler(path, num_frames)),
    }[lost]
    values = _values(_wrapper(preprocessing, sampler), clips)
    assert values.tobytes() == _values(_wrapper(_frames_to_tensor), clips).tobytes()
    assert seen == [threading.get_ident()] * len(clips)


def test_a_subclass_that_overrides_a_marked_method_runs_the_present_loop(clips, workers):
    class Inputs:
        @rowwise
        def frames(self, frames):
            return _frames_to_tensor(frames)

    class Override(Inputs):
        seen = []

        def frames(self, frames):
            self.seen.append(threading.get_ident())
            return super().frames(frames)
    values = _values(_wrapper(Override().frames), clips)
    assert values.tobytes() == _values(_wrapper(_frames_to_tensor), clips).tobytes()
    assert Override.seen == [threading.get_ident()] * len(clips)


@pytest.mark.parametrize('false', ['thread', 'state', 'worker error'])
def test_a_false_mark_raises_an_error_that_names_the_function(clips, workers, false):
    main, calls = threading.get_ident(), []

    @rowwise
    def not_rowwise(frames):
        calls.append(None)
        tensor = _frames_to_tensor(frames)
        if false == 'state':
            return tensor + len(calls)
        if threading.get_ident() == main:
            return tensor
        if false == 'worker error':
            raise ClipError('not in this thread')
        return tensor + 1
    with pytest.raises(RowwiseMarkError, match=r"not_rowwise'.*Remove the mark") as raised:
        _wrapper(not_rowwise)._from_paths(clips, LAYERS)
    assert len(calls) == 2                                  # the two calls of the check, nothing after them
    assert isinstance(raised.value.__cause__, ClipError) == (false == 'worker error')


@pytest.mark.parametrize('failing', [0, 3])
def test_an_error_of_a_clip_is_raised_at_its_batch_with_its_type(clips, workers, failing):
    forwards = []

    class Counted(_VideoNet):
        def forward(self, video):
            forwards.append(video.shape[0])
            return super().forward(video)

    @rowwise
    def sampler(path, num_frames):
        if path == clips[failing]:
            raise ClipError(f'clip {failing}')
        return default_uniform_frame_sampler(path, num_frames)
    with pytest.raises(ClipError, match=f'clip {failing}'):
        _wrapper(_marked_copy(), sampler, model=_eighths(Counted(), 4))._from_paths(clips, LAYERS)
    assert forwards == [2] * (failing // 2)                 # the batches before the failing one ran


def test_a_nested_call_builds_its_own_inputs(clips, workers):
    """A post hook that calls its extractor again during the loop, as a batch hook of a picture model does."""
    inner = []

    def nesting(output):
        if not inner:
            inner.append(None)
            inner[0] = wrapper._from_paths(clips[3:], LAYERS).values
        return output
    wrapper = _wrapper(_marked_copy())
    wrapper._post_hook_fn = nesting
    values = _values(wrapper, clips[:4])
    plain = _wrapper(_frames_to_tensor)
    assert values.tobytes() == _values(plain, clips[:4]).tobytes()
    assert inner[0].tobytes() == _values(plain, clips[3:]).tobytes()


def test_marked_and_unmarked_inputs_have_the_same_store_key(clips, monkeypatch):
    monkeypatch.setenv('RESULTCACHING_DISABLE', '0')

    def preprocessing(frames):
        return _frames_to_tensor(frames)
    wrapper = _wrapper(preprocessing)

    def key():
        return cache_signature(wrapper, '_from_paths_stored', file_inputs(clips), 'clips')
    marked = key()
    (mark,) = [name for name, value in vars(default_uniform_frame_sampler).items()
               if value is default_uniform_frame_sampler]
    monkeypatch.delattr(default_uniform_frame_sampler, mark)            # the default sampler without its mark
    unmarked = key()
    rowwise(preprocessing)
    assert key() == unmarked == marked


def test_a_stop_iteration_of_the_first_input_is_raised_as_a_runtime_error(clips, workers):
    @rowwise
    def stops(frames):
        raise StopIteration('no frame')
    with pytest.raises(RuntimeError) as raised:
        _wrapper(stops)._from_paths(clips, LAYERS)
    assert isinstance(raised.value.__cause__, StopIteration)


def test_functions_whose_probe_passed_are_not_probed_again(clips, workers):
    seen = []
    wrapper = _wrapper(rowwise(_threads(_frames_to_tensor, seen)))
    first = _values(wrapper, clips)
    assert len(seen) == len(clips) + 1                      # the first use: the first clip twice
    assert _values(wrapper, clips).tobytes() == first.tobytes()
    assert len(seen) == 2 * len(clips) + 1                  # the second use: each clip once


@dataclasses.dataclass(unsafe_hash=True)
class ByThread:
    """Equal for every ``delta`` (and equal hashes); in a worker ``prepare`` adds ``delta``: rowwise only for
    ``delta=0``. The registry of probed functions keeps a bound method by its function and its owner."""
    delta: int = dataclasses.field(compare=False)

    @rowwise
    def prepare(self, frames):
        worker = threading.current_thread() is not threading.main_thread()
        return _frames_to_tensor(frames) + self.delta * worker


def test_the_methods_of_two_equal_owners_are_probed_each_by_its_identity(clips, workers):
    first, second = ByThread(0), ByThread(1)
    assert first == second and hash(first) == hash(second)
    _values(_wrapper(first.prepare), clips)
    with pytest.raises(RowwiseMarkError, match='ByThread'):
        _values(_wrapper(second.prepare), clips)


def test_a_method_whose_owner_raises_in_its_equality_runs_ahead(clips, workers):
    class Strict:
        def __eq__(self, other):
            raise AssertionError('compared')
        __hash__ = object.__hash__

        @rowwise
        def prepare(self, frames):
            return _frames_to_tensor(frames)
    marked = Strict().prepare
    assert _values(_wrapper(marked), clips).tobytes() == _values(_wrapper(_frames_to_tensor), clips).tobytes()
    assert _values(_wrapper(marked), clips).tobytes() == _values(_wrapper(_frames_to_tensor), clips).tobytes()


def test_a_method_of_an_unhashable_owner_is_not_probed_again_from_a_hook(clips, workers):
    @dataclasses.dataclass
    class Counted:
        calls: list

        @rowwise
        def prepare(self, frames):
            self.calls.append(1)
            return _frames_to_tensor(frames)
    owner = Counted([])
    with pytest.raises(TypeError):
        hash(owner)
    inner = []

    def nesting(output):
        if not inner:
            inner.append(None)
            inner[0] = wrapper._from_paths(clips[3:], LAYERS).values
        return output
    wrapper = _wrapper(owner.prepare)
    wrapper._post_hook_fn = nesting
    values = _values(wrapper, clips[:4])
    assert len(owner.calls) == 4 + 1 + 2                         # the outer probe once, the nested call not probed
    plain = _wrapper(_frames_to_tensor)
    assert values.tobytes() == _values(plain, clips[:4]).tobytes()
    assert inner[0].tobytes() == _values(plain, clips[3:]).tobytes()


def test_a_method_of_an_owner_without_weak_references_runs_the_present_loop(clips, workers):
    seen = []

    class Slotted:
        __slots__ = ()

        @rowwise
        def prepare(self, frames):
            seen.append(threading.get_ident())
            return _frames_to_tensor(frames)
    owner = Slotted()
    with pytest.raises(TypeError):
        weakref.ref(owner)
    values = _values(_wrapper(owner.prepare), clips)
    assert values.tobytes() == _values(_wrapper(_frames_to_tensor), clips).tobytes()
    assert seen == [threading.get_ident()] * len(clips)          # no probe, no worker



def test_a_new_method_of_a_live_owner_does_not_take_the_probe_of_a_dead_function():
    """100 methods of one owner, each of a new marked function, are remembered and dropped; 100 new methods of the
    same owner are not verified, also when a new function takes the address of a dead one."""
    import gc
    import types
    extractors = sys.modules['brainscore.model_helpers.extractors']

    class Owner:
        pass
    owner = Owner()

    def method():
        @rowwise
        def prepare(self, frames):
            return frames
        return types.MethodType(prepare, owner)
    methods = [method() for _ in range(100)]
    for marked in methods:
        extractors._remember(marked)
    assert all(extractors._verified(marked) for marked in methods)
    del methods, marked
    gc.collect()
    fresh = [method() for _ in range(100)]
    assert sum(extractors._verified(marked) for marked in fresh) == 0


def test_every_clip_is_read_by_the_default_sampler_itself(clips, workers, monkeypatch):
    """``_sample`` gives the frames of ``default_uniform_frame_sampler`` bit for bit, and a whole-clip run ahead
    reads each clip only through the capture calls of that sampler (its seeks) and of the duration of the clip: one
    time for each clip, and one more for the first clip (the probe of the mark)."""
    import cv2
    wrapper = _wrapper(_marked_copy(), batch_size=2)
    for path in clips:
        frames, expected = wrapper._sample(path), default_uniform_frame_sampler(path, num_frames=4)
        assert len(frames) == len(expected) == 4
        assert all(a.dtype == b.dtype and a.tobytes() == b.tobytes() for a, b in zip(frames, expected))
    calls, lock, Capture = [], threading.Lock(), cv2.VideoCapture

    class Recorded:
        def __init__(self, path, *args):
            self._capture = Capture(path, *args)

        def __getattr__(self, name):
            def call(*args):
                with lock:
                    calls.append(name if name not in ('get', 'set') else (name, args[0]))
                return getattr(self._capture, name)(*args)
            return call
    monkeypatch.setattr(cv2, 'VideoCapture', Recorded)
    _values(wrapper, clips)
    run = list(calls)
    calls.clear()
    for path in clips + clips[:1]:
        default_uniform_frame_sampler(path, num_frames=4)
        wrapper._clip_duration_ms(path)
    assert sorted(map(str, run)) == sorted(map(str, calls))
    assert 'grab' not in run and 'retrieve' not in run


def test_path_objects_in_the_first_batch_pass_the_probe(clips, workers):
    """The probe of the first use compares only what the preparation returns (the input tensor and the duration),
    so a first batch of ``pathlib.Path`` objects runs ahead, with the values of text paths in the present loop."""
    from pathlib import Path
    seen = []
    marked = rowwise(_threads(_frames_to_tensor, seen))
    values = _values(_wrapper(marked), [Path(path) for path in clips])
    assert values.tobytes() == _values(_wrapper(_frames_to_tensor), clips).tobytes()
    assert len(seen) == len(clips) + 1                               # the first clip twice: the probe
    if workers:
        assert set(seen) != {threading.get_ident()}


def test_no_attribute_of_the_extractor_changes_during_the_loop(clips, workers):
    """In each forward pass of a run ahead, every attribute of the extractor is the object it was before the run."""
    wrapper = _wrapper(_marked_copy())
    before, checked = dict(vars(wrapper)), []

    def compare(output):
        checked.append({name: value is before.get(name) for name, value in vars(wrapper).items()} ==
                       dict.fromkeys(before, True))
        return output
    wrapper._post_hook_fn = compare
    before['_post_hook_fn'] = compare
    _values(wrapper, clips)
    assert checked and all(checked)
    assert all(vars(wrapper)[name] is value for name, value in before.items()) and vars(wrapper).keys() == before.keys()

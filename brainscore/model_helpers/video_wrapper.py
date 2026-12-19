"""
VideoWrapper — extractor for native-temporal video models.

Fourth wrapper class in the unified interface, alongside:
    - PytorchWrapper      (standard image models, batch x C x H x W)
    - TextWrapper         (sequence models, batch x seq_len)
    - VLMVisionWrapper    (VLMs with flattened-patch vision input)
    - VideoWrapper        (this file: video-native models)

A native-temporal video model consumes a ``(batch, T, C, H, W)`` tensor
(or a similar layout) and produces activations that span time — e.g., a
transformer that attends across frames. Examples: VideoMAE, V-JEPA,
TimeSformer, VideoMAEv2.

Unlike the frame-aggregation path used by image models on the Lahner2024
benchmark, this wrapper preserves temporal structure end-to-end:

    raw video (MP4)
       ↓ sample T frames at target fps
       ↓ preprocess → tensor (T, C, H, W)
       ↓ stack B videos → (B, T, C, H, W)
       ↓ model forward, hook layer outputs (B, T_hook, features) or similar
       ↓ map T_hook → video time (ms) via target fps + hook-output rate
       ↓ NeuroidAssembly with dims (presentation, time_bin, neuroid)

The output assembly already has a ``time_bin`` dimension; downstream code
(e.g., ``temporal_bin`` for further aggregation, or a benchmark that
matches against fMRI TRs) consumes it directly.

Design symmetry with other wrappers:
    - An explicit key (weights, settings, inputs) keys the @store_xarray cache
    - Accepts a StimulusSet (or list of paths): the first column the core
      catalog binds to ``vision:video`` (``video_path``, ``video_file_name``,
      ``video``, in that order), else ``stimulus_paths``
    - Takes ``layers`` kwarg; returns NeuroidAssembly

Design asymmetry (video-specific):
    - Accepts a configurable ``frame_sampler`` to extract T frames per video
      at a target fps; the default implementation uses OpenCV.
    - Requires a callable ``preprocessing`` that takes a list of T frames
      (as numpy HxWx3 arrays) and returns a model-ready tensor.
    - Configurable ``t_to_time_ms_fn`` maps hook-output time index to
      absolute ms within the video, for layers that downsample time
      (e.g., a transformer with patch-wise temporal compression).

Cache key: ``VideoWrapper._VERSION`` is part of the activation cache key. The module
functions ``_window_features``, ``_shared_clock``, ``_edges_from_centers`` and
``_default_time_mapping``, and ``brainscore.temporal.window_plan`` and
``brainscore_core.assembly_builder``, shape the values this wrapper returns but
are not hashed: a change there that moves values needs a raise of ``_VERSION``.

Memory: videos are processed one-at-a-time by default (batch_size=1)
because video models have large T×C×H×W tensors. Batch size can be
increased if memory permits.

Inputs ahead: when the ``frame_sampler`` and the ``preprocessing`` both carry
the mark ``brainscore.rowwise``, the whole-clip path prepares each clip
(frames, duration check, preprocessing) in worker threads while the network
runs, at most a few clips ahead (``extractors.inputs_ahead``); the network,
the clocks and the values are those of the present loop. Without both marks
the present loop runs.
"""

import logging
from collections import OrderedDict
from functools import partial
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Union

import numpy as np
from tqdm.auto import tqdm

from brainscore_core.assembly_builder import (
    make_assembly,
    make_layer_neuroid_coords,
    replace_presentation_coord,
)
from brainscore_core.supported_data_standards.brainio.assemblies import (
    NeuroidAssembly,
)
from brainscore._marks import rowwise
from brainscore.temporal import window_plan
from brainscore_core.extraction_cache import store_xarray
from brainscore.model_helpers.extractors import (
    CachingExtractor, LiveRecording, as_array, catalog_columns, catalog_paths, inputs_ahead,
)


__all__ = ['tubelet_spatial_mean', 'fit_frames', 'VideoWrapper']

logger = logging.getLogger(__name__)

def pad_out_of_bound(frames: List[Optional[np.ndarray]], oob_mask: List[bool],
                     strategy: str = 'repeat') -> List[np.ndarray]:
    """Fill out-of-bound frames (``oob_mask[i]`` True; ``frames[i]`` may be None)
    for a window that extends past the clip. ``repeat`` = nearest in-bound frame,
    ``black`` = zeros, ``gray`` = mid-grey. Raises if no in-bound frame exists."""
    valid = [i for i, m in enumerate(oob_mask) if not m]
    if not valid:
        raise ValueError("window has no in-bound frames")
    ref = frames[valid[0]]
    out = list(frames)
    for i, oob in enumerate(oob_mask):
        if not oob:
            continue
        if strategy == 'repeat':
            out[i] = frames[min(valid, key=lambda k: abs(k - i))]
        elif strategy == 'black':
            out[i] = np.zeros_like(ref)
        elif strategy == 'gray':
            out[i] = np.full_like(ref, 128)
        else:
            raise ValueError(f"unknown out_of_bound {strategy!r}; use repeat/black/gray")
    return out


@rowwise
def default_uniform_frame_sampler(
    video_path: Union[str, Path],
    num_frames: int,
    target_fps: Optional[float] = None,
) -> List[np.ndarray]:
    """Sample ``num_frames`` frames uniformly across a video's duration.

    Uses OpenCV (cv2). If ``target_fps`` is provided, sampling is at that
    rate starting from t=0, giving frames at [0, 1/fps, 2/fps, ...]; in
    that mode ``num_frames`` is ignored. If ``target_fps`` is None,
    ``num_frames`` frames are sampled evenly across the full duration.

    Returns a list of HxWx3 RGB numpy arrays.
    """
    import cv2
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"cv2 could not open {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    if target_fps is not None and target_fps > 0:
        # Sample at target_fps — evenly spaced timestamps
        duration_s = total / fps
        n_target = max(1, int(duration_s * target_fps))
        indices = [int(round(i / target_fps * fps)) for i in range(n_target)]
    else:
        # num_frames evenly spaced across the clip
        if total <= num_frames:
            indices = list(range(total))
        else:
            indices = [int(round(i * (total - 1) / (num_frames - 1)))
                       for i in range(num_frames)]

    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            raise IOError(f"cv2 failed to read frame {idx} from {video_path}")
        # BGR → RGB
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames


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


class VideoWrapper(CachingExtractor):
    """Wraps a video-native model for use as a BrainScoreModel extractor.

    Args:
        model: PyTorch module that accepts a video tensor and returns
            activations. Hook-compatible (has named children layers).
        preprocessing: Callable ``(list_of_frames: List[np.ndarray]) -> torch.Tensor``
            producing a tensor appropriate for the model. Typical layouts:
            ``(T, C, H, W)`` for a single video, or already batched
            ``(1, T, C, H, W)``. The wrapper normalizes to ``(B, T, C, H, W)``.
        identifier: Model identifier for the ``model`` coordinate; not part
            of the cache key.
        target_fps: Frame sampling rate, in Hz. Default 5.
        num_frames: If set, sample exactly this many frames per video
            (overrides target_fps behavior). Defaults to None.
        frame_sampler: Callable used to extract frames. Defaults to
            ``default_uniform_frame_sampler`` (cv2-based).
        forward_kwargs: Extra kwargs passed to the model's forward call
            for every batch (static only — no per-batch dynamic kwargs
            in this version).
        post_hook_fn: Optional callable applied to raw hook output before
            the wrapper assumes a ``(B, T, features)`` layout. Use this for
            models whose hook output interleaves time and space in the
            sequence dim — e.g., VideoMAE's ``(B, T_tubelets * spatial, H)``
            needs to be reshaped to ``(B, T_tubelets, H)`` with
            mean-over-spatial. Signature:
            ``(raw_hook_output: np.ndarray) -> np.ndarray of shape (B, T, F)``.
        t_to_time_ms_fn: Callable ``(n_time_steps_out, video_duration_ms) -> list[float]``
            returning the absolute timestamp (ms) for each output time step.
            Default: evenly spread across the video duration.
        batch_size: Number of videos per forward pass. Default 1 — most
            video models have large T×C×H×W tensors.
        context_window_ms: If set, process long clips in windows of this
            duration instead of one whole-clip forward pass.
        context_strategy: Window placement strategy passed to
            ``window_plan``. Defaults to ``'block'``.
        out_of_bound: Padding for windows outside the clip: ``'repeat'``,
            ``'black'``, or ``'gray'``.
        max_clip_ms: Optional whole-clip duration guard. Over-long clips raise
            and should be handled with ``context_window_ms``.
    """

    # The version of what this class extracts: a part of the activation cache key
    # (``CachingExtractor.cache_config``), read from this class body only. Raise it by
    # hand when a change can move the extracted values, also through code it calls.
    _VERSION = 1

    # Recording several layers in one call gives, for each layer, exactly what a
    # call for that layer alone gives, so the regions of one session share one
    # call (brainscore._model.channels).
    independent_layers = True

    def __init__(
        self,
        model,
        preprocessing: Callable[[List[np.ndarray]], 'torch.Tensor'],  # noqa: F821
        identifier: Optional[str] = None,
        target_fps: float = 5.0,
        num_frames: Optional[int] = None,
        frame_sampler: Optional[Callable] = None,
        forward_kwargs: Optional[Dict] = None,
        post_hook_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        t_to_time_ms_fn: Optional[Callable[[int, float], List[float]]] = None,
        batch_size: int = 1,
        context_window_ms: Optional[float] = None,
        context_strategy: str = 'block',
        out_of_bound: str = 'repeat',
        max_clip_ms: Optional[float] = None,
        device: Optional[str] = None,
    ):
        import torch
        self._model = model
        self._preprocessing = preprocessing
        self._target_fps = target_fps
        self._num_frames = num_frames
        self._frame_sampler = frame_sampler or default_uniform_frame_sampler
        self._forward_kwargs = dict(forward_kwargs or {})
        self._post_hook_fn = post_hook_fn
        self._t_to_time_ms_fn = t_to_time_ms_fn or _default_time_mapping
        self._batch_size = batch_size
        # Long-clip temporal context (additive; None = current whole-clip path).
        self._context_window_ms = context_window_ms
        self._context_strategy = context_strategy
        self._out_of_bound = out_of_bound
        self._max_clip_ms = max_clip_ms

        from brainscore.model_helpers.device import place_model
        self._model, self._device = place_model(self._model, device)

        self._identifier = identifier or model.__class__.__name__

    def _table_inputs(self, stimuli) -> List[str]:
        if 'stimulus_id' not in stimuli.columns:     # it labels the clips; refuse before any pass
            raise ValueError(f'A clip table needs a stimulus_id column; got {list(stimuli.columns)}.')
        return self._extract_video_paths(stimuli)

    def _columns(self, assembly, stimuli):
        """Replace the stimulus_ids that ``_package`` made from the file names with those of the stimulus set,
        then attach its remaining columns as presentation coords.

        A column that cannot be attached raises, as in the other extractors.
        """
        # Because gather_indexes MultiIndexes the presentation dim, we
        # need to reset and rebuild. Simpler: construct a fresh assembly
        # with the right stimulus_ids.
        assembly = replace_presentation_coord(assembly, 'stimulus_id', list(stimuli['stimulus_id'].values))
        for column in stimuli.columns:
            if column == 'stimulus_id':
                continue
            # Don't overwrite columns we already set (video_path)
            try:
                _ = assembly[column]
                continue
            except (KeyError, AttributeError):
                pass
            assembly = assembly.assign_coords(
                {column: ('presentation', list(stimuli[column].values))})
        return assembly

    @staticmethod
    def _extract_video_paths(stimuli) -> List[str]:
        paths = catalog_paths(stimuli, 'vision:video')
        if paths is not None:
            return [str(p) for p in paths]
        if hasattr(stimuli, 'stimulus_paths'):
            return [str(stimuli.stimulus_paths[sid])
                    for sid in stimuli['stimulus_id']]
        raise ValueError(f"Could not find video paths in stimulus set: expected one of "
                         f"{catalog_columns('vision:video')} (or stimulus_paths); "
                         f"got {list(stimuli.columns)}.")

    CACHE_FIELDS = (
        '_preprocessing',
        '_target_fps',
        '_num_frames',
        '_frame_sampler',
        '_forward_kwargs',
        '_post_hook_fn',
        '_t_to_time_ms_fn',
        '_batch_size',
        '_context_window_ms',
        '_context_strategy',
        '_out_of_bound',
        '_max_clip_ms',
    )

    @store_xarray(identifier_ignore=['paths', 'layers'],
                  combine_fields={'layers': 'layer'})
    def _from_paths_stored(self, layers, stimuli_identifier, paths, extraction_fingerprint):
        return self._from_paths(paths, layers, stimuli_identifier)

    def _from_paths(self, paths: List[str], layers: List[str],
                    stimuli_identifier=None) -> NeuroidAssembly:

        logger.info(f"Running {len(paths)} videos through video model")
        per_video_activations: OrderedDict = OrderedDict((ln, []) for ln in layers)
        per_video_time_ms: List[List[float]] = []

        if self._context_window_ms is not None:
            # Chunked path: tile each clip into native-window pieces and stitch the
            # per-window time-resolved features into one clip-time sequence (the
            # M12-full continuous-movie case). ponytail: clips must share T_total
            # for _package's np.stack — fine for uniform-duration clips (Lahner /
            # fixed segments); variable lengths raise there, per-clip processing
            # is the upgrade path.
            for path in tqdm(paths, desc='video activations (chunked)'):
                feats, times = self._extract_video_windowed(path, layers)
                for layer_name in layers:
                    per_video_activations[layer_name].append(feats[layer_name])
                per_video_time_ms.append(times)
            return self._package(per_video_activations, per_video_time_ms, paths)

        with inputs_ahead(self._prepare_clip, paths, (self._frame_sampler, self._preprocessing)) as ahead:
            for batch_start in tqdm(range(0, len(paths), self._batch_size),
                                    unit_scale=self._batch_size,
                                    desc='video activations'):
                batch_end = min(batch_start + self._batch_size, len(paths))
                batch_paths = paths[batch_start:batch_end]
                if ahead is None:
                    batch_outputs, batch_time_ms = self._extract_batch(batch_paths, layers)
                else:
                    batch_outputs, batch_time_ms = self._extract_prepared(
                        [ahead.next() for _ in batch_paths], layers)
                for i in range(len(batch_paths)):
                    for layer_name in layers:
                        per_video_activations[layer_name].append(
                            batch_outputs[layer_name][i])
                    per_video_time_ms.append(batch_time_ms[i])

        return self._package(
            per_video_activations, per_video_time_ms, paths)

    def _run_model(self, per_video_frames: List[List[np.ndarray]], layers: List[str]
                   ) -> Dict[str, np.ndarray]:
        """Preprocess + stack + forward + hook + flatten → {layer: (B, T, F)}.
        Shared by the whole-clip and chunked paths."""
        import torch
        tensors = [self._preprocessed(frames) for frames in per_video_frames]
        return self._forward_clips(torch.cat(tensors, dim=0), layers)

    def _preprocessed(self, frames: List[np.ndarray]) -> 'torch.Tensor':  # noqa: F821
        """One clip's frames as a model input with a batch axis."""
        tensor = self._preprocessing(frames)
        if tensor.ndim == 4:  # (T, C, H, W) → add batch dim
            tensor = tensor.unsqueeze(0)
        return tensor

    def _forward_clips(self, video_batch, layers: List[str]) -> Dict[str, np.ndarray]:
        """The forward pass of a ``(B, T, C, H, W)`` batch: device, dtype, hooks → {layer: (B, T, F)}."""
        import torch
        video_batch = video_batch.to(self._device)
        model_dtype = next(self._model.parameters()).dtype
        if video_batch.dtype != model_dtype and video_batch.is_floating_point():
            video_batch = video_batch.to(model_dtype)

        self._model.eval()
        with LiveRecording(self._model, self._model, layers, partial(as_array, cast='all')) as recording, \
                torch.no_grad():
            self._model(video_batch, **self._forward_kwargs)
            layer_outputs, _ = recording.take()
        return {ln: self._flatten_layer_output(arr) for ln, arr in layer_outputs.items()}

    def _sample(self, path) -> List[np.ndarray]:
        """The frames of a clip for the whole-clip path."""
        if self._num_frames is not None:
            return self._frame_sampler(path, num_frames=self._num_frames)
        return self._frame_sampler(path, num_frames=0, target_fps=self._target_fps)

    def _checked_duration_ms(self, path) -> float:
        """A clip's duration for the whole-clip path, refused over ``max_clip_ms``."""
        duration_ms, _, _ = self._clip_duration_ms(path)
        if self._max_clip_ms is not None and duration_ms > self._max_clip_ms:
            raise ValueError(
                f"clip {path} is {duration_ms:.0f}ms > max_clip_ms="
                f"{self._max_clip_ms}; set context_window_ms to chunk it "
                f"(no silent downsampling).")
        return duration_ms

    def _clip_duration_ms(self, path) -> Tuple[float, int, float]:
        import cv2
        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        return (total / fps) * 1000.0, total, fps

    def _extract_batch(self, batch_paths: List[str], layers: List[str]
                       ) -> Tuple[Dict[str, np.ndarray], List[List[float]]]:
        """Whole-clip path: sample num_frames across each clip, one forward."""
        per_video_frames = []
        durations_ms: List[float] = []
        for path in batch_paths:
            frames = self._sample(path)
            duration_ms = self._checked_duration_ms(path)
            per_video_frames.append(frames)
            durations_ms.append(duration_ms)

        processed = self._run_model(per_video_frames, layers)
        return processed, self._clocks(processed, layers, durations_ms)

    def _clocks(self, processed, layers: List[str], durations_ms: List[float]) -> List[List[float]]:
        T_out = processed[layers[0]].shape[1]
        # Each clip keeps its own clock; _package checks they agree.
        return [list(self._t_to_time_ms_fn(T_out, duration_ms)) for duration_ms in durations_ms]

    def _prepare_clip(self, path) -> Tuple['torch.Tensor', float]:  # noqa: F821
        """Whole-clip path, one clip ahead of the network: its input tensor and its checked duration, in the
        order of ``_extract_batch`` (frames, duration, preprocessing)."""
        frames = self._sample(path)
        duration_ms = self._checked_duration_ms(path)
        return self._preprocessed(frames), duration_ms

    def _extract_prepared(self, prepared: List[Tuple['torch.Tensor', float]], layers: List[str]  # noqa: F821
                          ) -> Tuple[Dict[str, np.ndarray], List[List[float]]]:
        """Whole-clip path from clips that ``_prepare_clip`` made: one forward, the clock of each clip."""
        import torch
        processed = self._forward_clips(torch.cat([tensor for tensor, _ in prepared], dim=0), layers)
        return processed, self._clocks(processed, layers, [duration_ms for _, duration_ms in prepared])

    def _extract_video_windowed(self, path, layers: List[str]
                                ) -> Tuple[Dict[str, np.ndarray], List[float]]:
        """Chunked path: window the clip, forward each window, stitch to clip time."""
        duration_ms, total, fps = self._clip_duration_ms(path)
        windows = window_plan(duration_ms, self._context_window_ms,
                              strategy=self._context_strategy)
        nf = self._num_frames or max(
            1, int(round(self._context_window_ms / 1000.0 * self._target_fps)))
        per_layer: OrderedDict = OrderedDict((ln, []) for ln in layers)
        times: List[float] = []
        for win in windows:
            frames, oob = self._sample_window(path, win, nf, total, fps)
            frames = pad_out_of_bound(frames, oob, self._out_of_bound)
            out = self._run_model([frames], layers)  # {ln: (1, T_win, F)}
            for ln in layers:
                per_layer[ln].append(_window_features(out[ln][0], win))
            times.extend(self._window_times(win, out[layers[0]].shape[1]))
        feats = {ln: np.concatenate(per_layer[ln], axis=0) for ln in layers}
        return feats, times

    def _window_times(self, win, steps: int) -> List[float]:
        """A window's clock: a causal window's one feature at its end, else its steps over its span."""
        if win.is_causal:
            return [win.end_ms]
        return [win.start_ms + s for s in self._t_to_time_ms_fn(steps, win.end_ms - win.start_ms)]

    def _clock(self, path, steps: int):
        """The clock ``__call__`` gives a clip of one pass with ``steps`` steps, and the window
        of that pass (None without ``context_window_ms``); a clip of several windows is refused."""
        if self._context_window_ms is None:
            return list(self._t_to_time_ms_fn(steps, self._checked_duration_ms(path))), None
        windows = window_plan(self._clip_duration_ms(path)[0], self._context_window_ms,
                              strategy=self._context_strategy)
        if len(windows) > 1:
            raise ValueError(
                f'{path} spans {len(windows)} windows of context_window_ms={self._context_window_ms}, '
                f'which {self._identifier!r} stitches; a recording during a task has one pass per clip.')
        return self._window_times(windows[0], steps), windows[0]

    def _sample_window(self, path, win, nf: int, total: int, fps: float):
        """Sample nf frames evenly within [win.start, win.end]; frames whose
        timestamp falls outside the real clip are None + flagged out-of-bound."""
        import cv2
        if nf == 1:
            ts = [(win.start_ms + win.end_ms) / 2.0]
        else:
            span = win.end_ms - win.start_ms
            ts = [win.start_ms + i * span / (nf - 1) for i in range(nf)]
        cap = cv2.VideoCapture(str(path))
        frames: List = []
        oob: List[bool] = []
        for t_ms in ts:
            idx = int(round(t_ms / 1000.0 * fps))
            read_ok = False
            if 0 <= idx < total:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, fr = cap.read()
                if ok:
                    frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
                    oob.append(False)
                    read_ok = True
            if not read_ok:
                frames.append(None)
                oob.append(True)
        cap.release()
        return frames, oob

    def _flatten_layer_output(self, arr: np.ndarray) -> np.ndarray:
        """Return (B, T, features) from arbitrary hook output.

        If ``post_hook_fn`` was provided, defer to it — it handles
        arbitrary time/space layouts (e.g., VideoMAE's interleaved
        seq_len). Otherwise axis 1 is time, and everything after (B, T)
        is flattened into ``features``.
        """
        if self._post_hook_fn is not None:
            out = self._post_hook_fn(arr)
            if out.ndim != 3:
                raise ValueError(
                    f"post_hook_fn returned shape {out.shape}; expected "
                    f"(B, T, F).")
            return out
        if arr.ndim < 2:
            raise ValueError(
                f"VideoWrapper hook output has ndim={arr.ndim}, expected >=2 "
                f"(at minimum (B, T, ...)).")
        B, T = arr.shape[0], arr.shape[1]
        return arr.reshape(B, T, -1)

    def record(self, layers, stimuli=None):
        """Record ``layers`` while another caller runs the model (an answer).

        Returns a ``LiveRecording``; its ``take(row)`` gives ``{layer: assembly}``
        for the first forward pass since the previous take, packaged by the
        functions of ``__call__``, with the clock ``__call__`` gives ``stimuli``:
        the first clip's (``_clock``). Refused before any pass: no ``stimuli`` (a
        policy step has no clip, so no clock), and what ``__call__`` would refuse
        or stitch: a clip over ``max_clip_ms`` or of several windows, clips of
        different clocks or numbers of frames. A pass of several clips, and a
        later pass of the presentation with other input, are refused before they run.
        """
        if stimuli is None:
            raise ValueError('A video recording during a task needs the presented clip for its '
                             'clock; a policy step presents none.')
        paths = self._extract_video_paths(stimuli)
        _shared_clock([self._clock(path, 1)[0] for path in paths], paths)
        if self._context_window_ms is None and len({len(self._sample(path)) for path in paths}) > 1:
            raise ValueError('The clips give different numbers of frames, so they share no time axis; '
                             'present clips of one length together.')

        def inputs(args, kwargs):
            video = next((v for v in (*args, *kwargs.values()) if hasattr(v, 'shape')), None)
            if video is not None and video.shape[0] != 1:
                raise ValueError(f'A recording during a task keeps one clip per pass; this pass shows '
                                 f'{video.shape[0]}.')

        def package(activity, _read, row):
            flat = {layer: self._flatten_layer_output(a)[0] for layer, a in activity.items()}
            steps, path = len(next(iter(flat.values()))), self._extract_video_paths(row.to_frame().T)[0]
            clock, window = self._clock(paths[0], steps)
            clock = _shared_clock([clock, self._clock(path, steps)[0]], [paths[0], path])
            return {layer: self._package(OrderedDict([(layer, [_window_features(a, window)])]), [clock], [path])
                    for layer, a in flat.items()}

        return LiveRecording(self._model, self._model, layers, partial(as_array, cast='all'), package, inputs,
                             one_input=True)

    def _package(
        self,
        per_video_activations: OrderedDict,
        per_video_time_ms: List[List[float]],
        paths: List[str],
    ) -> NeuroidAssembly:
        """Package per-video, per-layer activations into a NeuroidAssembly
        with dims (presentation, time_bin, neuroid)."""
        # One time_bin axis is shared by all presentations; refuse clips whose
        # clocks differ beyond tolerance rather than mislabel them.
        time_ms = _shared_clock(per_video_time_ms, paths)

        # Stack videos per layer, then concatenate layers on the feature axis:
        # (n_videos, T, total_F). Each layer's units are numbered from zero
        # (``neuroid_num``), as in every other extractor.
        stacked = {layer_name: np.stack(entries, axis=0)
                   for layer_name, entries in per_video_activations.items()}
        data = np.concatenate(list(stacked.values()), axis=2)
        neuroid = {}
        for layer_name, values in stacked.items():
            for name, (_, labels) in make_layer_neuroid_coords(
                    self._identifier, layer_name, values.shape[2]).items():
                neuroid.setdefault(name, []).extend(labels)

        # Build stimulus_ids (placeholder — _columns relabels them with
        # those of the stimulus set)
        stimulus_ids = [Path(p).stem for p in paths]
        n_time = len(time_ms)

        # Canonical time-bin edges (ms), matching the coord names emitted by
        # TextWrapper / AudioWrapper so naturalistic benchmarks align any
        # wrapper's output uniformly (no per-wrapper special cases). Keep
        # time_bin_center_ms too — existing video benchmarks read it.
        coords = {
            'stimulus_id': ('presentation', stimulus_ids),
            'video_path': ('presentation', paths),
        }
        time_starts, time_ends = _edges_from_centers(time_ms)
        coords.update({
            'time_bin_center_ms': ('time_bin', time_ms),
            'time_bin_start_ms': ('time_bin', time_starts),
            'time_bin_end_ms': ('time_bin', time_ends),
        })
        coords['time_bin_idx'] = ('time_bin', list(range(n_time)))
        coords.update({name: ('neuroid', labels) for name, labels in neuroid.items()})
        return make_assembly(
            data,
            coords=coords,
            dims=['presentation', 'time_bin', 'neuroid'],
        )


def _window_features(activity: np.ndarray, win) -> np.ndarray:
    """One pass's ``(T, F)`` features: a causal window keeps their mean."""
    return activity.mean(axis=0, keepdims=True) if win is not None and win.is_causal else activity


# Clips packaged together share one time_bin axis. Their own clocks may
# differ by at most this fraction of the clip's time span. Lahner2024 clips
# (nominally 3 s) span 2969.6-3066.7 ms at 15-60 fps, a 3.3% spread; 5%
# accepts them while refusing clips of clearly different lengths.
CLOCK_TOLERANCE_FRACTION = 0.05


def _shared_clock(per_video_time_ms: List[List[float]], paths: List[str]) -> List[float]:
    """Return the first clip's clock if every clip's clock matches it.

    Raises ``ValueError`` when the clips have different numbers of time bins,
    or when any bin time differs from the first clip's by more than
    ``CLOCK_TOLERANCE_FRACTION`` of the larger clock's span. Within
    tolerance, the first clip's own clock labels every presentation.
    """
    reference = np.asarray(per_video_time_ms[0], dtype=float)
    for path, times in zip(paths[1:], per_video_time_ms[1:]):
        clock = np.asarray(times, dtype=float)
        if clock.shape != reference.shape:
            raise ValueError(
                f"Clips {paths[0]} and {path} have {len(reference)} and "
                f"{len(clock)} time bins; one assembly needs one time_bin axis. "
                f"Process clips of different lengths separately.")
        if not len(clock):
            continue
        deviation = float(np.max(np.abs(clock - reference)))
        span = float(max(np.max(np.abs(reference)), np.max(np.abs(clock))))
        if deviation > CLOCK_TOLERANCE_FRACTION * span:
            raise ValueError(
                f"Clips {paths[0]} and {path} have different clocks (bin times "
                f"differ by up to {deviation:.1f} ms, more than "
                f"{CLOCK_TOLERANCE_FRACTION:.0%} of {span:.1f} ms). One assembly "
                f"has one time_bin axis; process clips of different durations "
                f"separately.")
    return list(per_video_time_ms[0])


def _edges_from_centers(centers: List[float]) -> Tuple[List[float], List[float]]:
    """Derive per-bin ``(start, end)`` edges in ms from bin centers.

    Uses the midpoint convention: each interior bin spans from the midpoint
    to its previous neighbor to the midpoint to its next neighbor; boundary
    bins extrapolate by half the adjacent gap. Exact for the uniform default
    grid (``_default_time_mapping``) and graceful for any custom non-uniform
    ``t_to_time_ms_fn``. A single bin spans ``[0, 2*center]`` (the full clip
    under the default centering). Starts are clamped at 0.
    """
    n = len(centers)
    if n == 0:
        return [], []
    c = [float(x) for x in centers]
    if n == 1:
        return [0.0], [2.0 * c[0]]
    starts: List[float] = []
    ends: List[float] = []
    for i in range(n):
        if i == 0:
            start = c[0] - (c[1] - c[0]) / 2.0
        else:
            start = (c[i - 1] + c[i]) / 2.0
        if i == n - 1:
            end = c[-1] + (c[-1] - c[-2]) / 2.0
        else:
            end = (c[i] + c[i + 1]) / 2.0
        starts.append(max(0.0, start))
        ends.append(end)
    return starts, ends


def _default_time_mapping(n_time_steps_out: int, video_duration_ms: float) -> List[float]:
    """Map output time steps to video time (ms), evenly spread.

    Gives the center of each output window. For ``n_time_steps_out=1``,
    the center is at video_duration_ms / 2.
    """
    if n_time_steps_out == 1:
        return [video_duration_ms / 2.0]
    step_ms = video_duration_ms / n_time_steps_out
    return [step_ms * (i + 0.5) for i in range(n_time_steps_out)]


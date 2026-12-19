"""
Lahner 2024 BOLDMoments fMRI naturalistic benchmark (unified interface).

Ten participants watched short (3s) video clips while being scanned with fMRI;
a GLM gives one BOLD estimate per (video, participant, voxel). The assembly
holds 1026 of the 1102 BOLDMoments videos and has shape:

    (time_bin=1, neuroid=20484, presentation=10260)

where ``time_bin`` spans the full 3-second clip (single pre-computed
estimate; no time-series regression required), ``neuroid`` is cortical
vertices across L/R hemispheres, and ``presentation`` is 1026 videos × 10
participants. The coordinate that tells the participants apart is named
``repetition``: its 10 values are the 10 participants, not repeated showings
to one person. The benchmark averages the participants to get one response per video.

The benchmark follows the protocol of the data set. BOLDMoments has 1000
training-set videos, each shown 3 times to a participant, and 102 test-set
videos (id above 1000; ``boldmoments_test_set``), each shown 10 times, so the
test-set responses are much less noisy. The hosted assembly holds 933 of the
training-set videos and 93 of the test-set videos. Every variant presents all
of them, fits one regression on the training-set videos (no cross-validation)
and computes the correlation of each voxel on the test-set videos only; no
test-set video is in the fit.

The reliability of a voxel is the agreement between two halves of the 10
participants (``_split_half_reliability``). The voxel mask of the ``-visualROI``
variants is the set of voxels with a reliability of at least the threshold on
the training-set videos, the videos that the fit sees; no test-set response
reaches the selection. The per-voxel ceilings are the reliabilities on the
scored videos, the test-set videos (``reliability_on_test_set``): the ceiling is
the reliability of the data that is predicted, it is not a parameter of the
fit, and the voxels were selected on other videos. The three ``-visualROI`` variants
normalize by these ceilings in the one unit of ``voxel_score`` (the median r,
squared with its sign, over the median reliability); whole cortex,
``-multimodal`` and ``-multimodal-auditoryROI`` report the raw correlation.

The Lahner2024 family has two visual-ROI voxel sets. This class selects on the
training-set videos (3958 voxels on the hosted data). The time-resolved class
(``Lahner2024BOLDMoments_timeresolved``) selects on the test-set videos (7209
voxels), with the same threshold. A ``-visualROI`` score of one class and of the
other covers different voxels.

Taken from brain-score/vision PR #1249 (YingtianDt):
    - BOLDMoments as the stimulus-set identifier
    - Citation

Two builders share these steps. The four visual-only variants are
``VoxelBenchmark``s (``_visual_benchmark``), one input form each: the clips
(``-naturalistic``, ``-visualROI``) or 3 frames of each clip (``-frames``,
``-frames-visualROI``). The participant mean is one entry
(``participant-mean``), and the frames of a clip are averaged by the part
``_per_clip``. The three multimodal variants are the class
``Lahner2024BOLDMoments``. Every score states the fit and its target
(``fit``).

Scoring pipeline:
    1. Record ``neural:IT`` through ``participate`` (``neural_response``): a
       visual-only variant shows its one form (clips, or the frames of each
       clip averaged per clip by ``_per_clip``). In a multimodal variant a
       subject that declares ``vision:video`` sees whole clips; any other
       subject sees N frames sampled from each clip, pooled per clip
       (``temporal_bin``). With the ``audio`` channel, ``neural:A1`` is also
       recorded for the sound track of each clip, and the two are joined
       column-wise. A subject that takes one stream is shown that stream and
       answers both regions from it (its ``output_inputs`` permitting).
    2. Average the response over its time bins → one vector per video.
    3. Average the neural assembly across the 10 participants → one BOLD
       vector per video per voxel; keep the voxels of the voxel mask.
    4. One ridge fit on the training-set videos (penalty 1,
       ``brainscore.metrics.encoding``) → predictions for the test-set videos
       → Pearson per voxel over the test-set videos → median over the voxels
       that count, normalized when a ceiling is measured (``voxel_score``).

## Versions

- version 2 (current): the score keeps one Pearson r per scored voxel, in
  voxel order (``unit_scores``, NaN where a voxel has none). A voxel counts
  when its r is finite and, with a measured ceiling, its ceiling is finite
  and above zero; the other voxels are left out of every median and mean and
  counted in ``n_voxels_excluded``. The time-resolved benchmark uses the same
  rule.
- version 1: the NaN entries were removed first and the shorter vector was
  then divided by the ceiling of every voxel. With one NaN voxel this failed
  (the lengths differ) or divided one value by every ceiling, and the
  r of each voxel lost the voxel positions. Removed: when no voxel
  is NaN, version 2 gives the same value.

## IMPORTANT: what the frame route does NOT measure

On the ``-frames`` variants (and in the class, for a stills-only subject) the benchmark is **frame-aggregated**: for each
3-second video the subject sees N static frames (default 3: at 0.5s / 1.5s /
2.5s), each as an independent image, and the N responses are **mean-pooled**
before regression. The subject does NOT see motion, temporal ordering or
event dynamics; two videos that differ only in temporal order give the same
features. The clip variants show the whole clip on ``vision:video``.

The score attrs include ``input_adaptation`` (``None`` for clips) so the route
is explicit on every one-stream result; the visual-only variants also state
``scored_inputs``, and the class also states ``pipeline`` (``frame_aggregation``
or ``video_native``).
"""

import hashlib
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from brainscore_core.benchmarks import BenchmarkBase
from brainscore_core.execution_plan import ExecutionPlan
from brainscore_core.metrics import Score, per_unit_pearson
from brainscore_core.supported_data_standards.brainio.assemblies import (
    NeuronRecordingAssembly,
)
from brainscore import load_dataset, load_stimulus_set
from brainscore.benchmarks import not_estimated, voxel_score
from brainscore.metrics.encoding import SklearnRidge, cross_validated_r, held_out_r, ridge
from brainscore.data.lahner2024 import DEFAULT_SAMPLE_TIMES_MS
from ._util import (
    align,
    channel_regions,
    clip_table,
    frame_table,
    read_stimulus_ids,
    record_clips,
    record_visual,
    stream_regions,
    taken_inputs,
    time_mean,
)


BIBTEX = """@article{lahner2024modeling,
  title={Modeling short visual events through the BOLD moments video fMRI dataset and metadata},
  author={Lahner, Benjamin and Dwivedi, Kshitij and Iamshchinina, Polina and
          Graumann, Monika and Lascelles, Alex and Roig, Gemma and
          Gifford, Alessandro T and Pan, Bowen and Jin, Sunny-Yu and
          Ratan Murty, N Apurva and others},
  journal={Nature Communications},
  volume={15},
  pages={6241},
  year={2024},
}"""

_VISUAL = ('vision:image', 'vision:video')
# The neuroids of Lahner2024-fMRI: the vertices of fsaverage5, both hemispheres. The memory plan of every form states
# them as the targets of the fit; a form with a voxel mask fits fewer (an upper bound there).
_VERTICES = 20484


def _ceiling_measured(benchmark) -> bool:
    """Whether a Lahner2024 benchmark normalizes by a measured ceiling.

    A benchmark built without a ceiling holds ``not_estimated()`` (NaN) and
    reports the raw correlation; only one given a measured ceiling normalizes.
    """
    return not np.isnan(float(benchmark.ceiling))


def boldmoments_test_set(stimulus_ids) -> List[str]:
    """The BOLDMoments test-set videos among ``stimulus_ids``: id above 1000
    (``stimulus_1001`` to ``stimulus_1102``), sorted, without repeats.

    The one split rule of the Lahner2024 benchmarks. The GLM benchmark follows the
    protocol of the data set with it: one fit on the other videos (the training
    set), the correlation and the ceilings on the test-set videos, and the voxel
    mask from the training-set videos. The time-resolved benchmark uses it for its
    voxel mask and its presented subset.
    """
    return sorted({str(stimulus_id) for stimulus_id in stimulus_ids
                   if int(str(stimulus_id).rsplit('_', 1)[1]) > 1000})


# The version of the values that ``_kept`` keeps: a change of the steps of ``_split_half_reliability`` or of
# ``_participant_mean`` that changes their values raises it, so that no store gives the old values.
_KEPT_VERSION = 1


def _kept(name: str, parts: tuple, compute: Callable[[], np.ndarray]) -> np.ndarray:
    """``compute()``, kept in the result store (``RESULTCACHING_HOME``) under a key of ``parts``: every input of
    ``compute`` (the data values, the ids in their order, the settings), ``_KEPT_VERSION`` and the numpy and
    xarray versions. A second run with the same data reads the same bits; changed data gives another key. The store
    is off when ``store_enabled`` of core says so for the entry name; stored results only (``RESULTCACHING_CACHEDONLY``)
    does not apply here: these are steps of the data, not results of a model, and a missing entry is computed. Data
    whose bytes are not its values (an array that holds Python objects) is not kept: ``compute()`` runs each time."""
    if any(isinstance(part, np.ndarray) and part.dtype.hasobject for part in parts):
        return compute()
    import xarray
    from brainscore_core.extraction_cache import store_enabled
    from result_caching import store
    digest = hashlib.sha256(repr((_KEPT_VERSION, np.__version__, xarray.__version__)).encode())
    for part in parts:
        if isinstance(part, np.ndarray):
            digest.update(f'{part.dtype.str} {part.shape}'.encode())
            part = np.atleast_1d(part)
            for start in range(0, part.shape[0], 1024):      # in rows, so that no copy of the whole array is made
                digest.update(np.ascontiguousarray(part[start:start + 1024]))
        else:
            digest.update(repr(part).encode())
        digest.update(b'\0')
    identifier = f'{__name__}.{name}/{digest.hexdigest()}'
    if not store_enabled(identifier):
        return compute()
    storage = store()
    if storage.is_stored(identifier):
        return storage.load(identifier)
    value = compute()
    storage.save(value, identifier)
    return value


def _ids(values) -> list:
    """The ids in their order, with their type: ``2`` and ``'2'`` sort and select differently."""
    return [(type(value).__name__, str(value)) for value in values]


def _split_half_reliability(assembly, stimuli: Sequence[str], n_splits: int = 20,
                            random_state: int = 0) -> np.ndarray:
    """Per-voxel split-half reliability of the GLM-beta assembly across participants.

    The ``repetition`` entries of a video are the participants. For each random
    split of each video's participants into two halves, average within each half
    to get (n_videos, n_voxels), then Pearson-correlate the two halves across
    videos for each voxel. Average across ``n_splits`` random splits and apply
    the Spearman-Brown correction.

    ``stimuli`` names the videos to compute on; there is no default, so that no
    caller computes on every video of the assembly by accident.

    Returns a (n_voxels,) array. High-reliability voxels are stimulus-driven
    (signal); low-reliability voxels are noise-dominated. The result is kept in the
    result store (``_kept``), keyed by the values, the ids, ``n_splits`` and ``random_state``.
    """
    a = assembly.squeeze('time_bin', drop=True)
    stim_ids = np.asarray(a['stimulus_id'].values)
    keep = np.isin(stim_ids.astype(str), np.asarray(list(stimuli), dtype=str))
    if not keep.any():
        raise ValueError('No presentation of the assembly shows one of the given stimuli.')
    a = a.isel(presentation=keep)
    stim_ids = stim_ids[keep]
    data = a.values  # (n_voxels, n_presentations)
    return _kept('split_half_reliability', (data, _ids(stim_ids), n_splits, random_state),
                 lambda: _reliability_of(data, stim_ids, n_splits, random_state))


def _reliability_of(data, stim_ids, n_splits, random_state) -> np.ndarray:
    """The steps of ``_split_half_reliability`` on its ``(n_voxels, n_presentations)`` data."""
    n_voxels = data.shape[0]
    unique_stims = sorted(set(stim_ids))

    # Organize: per-stim, list of (rep, data_col_idx)
    stim_to_cols: dict = {s: [] for s in unique_stims}
    for i in range(len(stim_ids)):
        stim_to_cols[stim_ids[i]].append(i)

    rng = np.random.default_rng(random_state)
    reliability_sum = np.zeros(n_voxels)
    for _ in range(n_splits):
        half_a_cols = []
        half_b_cols = []
        for s in unique_stims:
            cols = stim_to_cols[s]
            shuffled = rng.permutation(cols)
            mid = len(shuffled) // 2
            half_a_cols.append(shuffled[:mid])
            half_b_cols.append(shuffled[mid:mid * 2])

        def _mean_of_cols(cols_per_stim):
            out = np.zeros((len(unique_stims), n_voxels))
            for si, cols in enumerate(cols_per_stim):
                out[si] = data[:, cols].mean(axis=1)
            return out
        A = _mean_of_cols(half_a_cols)
        B = _mean_of_cols(half_b_cols)
        # Per-voxel Pearson across stimuli; a constant voxel counts as 0.
        reliability_sum += np.nan_to_num(per_unit_pearson(A, B), nan=0.0)
    r_half = reliability_sum / n_splits
    # Spearman-Brown: full-set reliability from half-set reliability
    return 2 * r_half / (1 + r_half)


def reliability_on_test_set(assembly) -> np.ndarray:
    """``_split_half_reliability`` on the test-set videos of the GLM assembly. The GLM
    benchmark takes its per-voxel ceilings from it (the test-set videos are the scored
    ones). The time-resolved benchmark selects its voxel mask with it (7209 voxels at
    the threshold 0.3 on the hosted data), so its visual-ROI voxels differ from the
    GLM ones (selected on the training-set videos, 3958 voxels)."""
    test = boldmoments_test_set(assembly['stimulus_id'].values)
    if not test:
        raise ValueError('The assembly holds no test-set video (id above 1000): '
                         'no voxel mask or ceiling can be measured.')
    return _split_half_reliability(assembly, stimuli=test)


def presented_stimuli(stimuli, stimulus_ids):
    """The rows of ``stimuli`` named in ``stimulus_ids``, in table order, with an
    identifier that tells the set apart: the activation store keys a response by
    the identifier. Every row: ``stimuli`` itself; every row outside the test set:
    ``<identifier>-train``; any other subset: ``<identifier>-<digest of its ids>``.
    Used by the time-resolved benchmark; the GLM benchmark presents every row."""
    import hashlib
    wanted = {str(stimulus_id) for stimulus_id in stimulus_ids}
    ids = stimuli['stimulus_id'].astype(str)
    kept = stimuli[ids.isin(wanted).values]
    if len(kept) == len(stimuli):
        return stimuli
    train = set(ids) - set(boldmoments_test_set(ids))
    kept_ids = set(kept['stimulus_id'].astype(str))
    kept.identifier = (f'{stimuli.identifier}-train' if kept_ids == train else
                       f'{stimuli.identifier}-' + hashlib.sha256(
                           '|'.join(sorted(kept_ids)).encode()).hexdigest()[:10])
    kept.stimulus_paths = {stimulus_id: stimuli.get_stimulus(stimulus_id)
                           for stimulus_id in kept['stimulus_id']}
    return kept


def _select_voxels(reliability_threshold: Optional[float], voxel_mask_fn: Optional[Callable],
                   reliability: Callable[[], np.ndarray]) -> Optional[np.ndarray]:
    """The voxels a Lahner2024 benchmark scores: every voxel (``None``), the voxels
    whose ``reliability()`` is at least ``reliability_threshold``, or the mask
    ``voxel_mask_fn()`` returns (for example ``build_auditory_mask``)."""
    if voxel_mask_fn is not None:
        return np.asarray(voxel_mask_fn(), dtype=bool)
    if reliability_threshold is not None:
        return reliability() >= reliability_threshold
    return None


# The rule of voxel_score with a reliability of each voxel: the median r over the voxels that count, normalized by
# their median reliability (numpy's square); the mean over the participants.
PER_VOXEL_RULE = {'unit_value': 'median', 'ceiling': 'median of the counted units',
                  'normalization': 'sign(m) * m * m / C'}


def voxel_rows(r, reliability=None) -> dict:
    """``r``, ``ceiling`` and ``counted`` of the rows of ``unit_scores`` as ``voxel_score`` reads them: the reliability
    in float64 (its median is taken in float64); a voxel counts with a finite r and, given a reliability, a finite
    reliability above 0."""
    counted = np.isfinite(r)
    if reliability is None:
        return {'r': r, 'counted': counted}
    reliability = np.asarray(reliability, dtype=float)
    return {'r': r, 'ceiling': reliability, 'counted': counted & np.isfinite(reliability) & (reliability > 0)}


def _place(mask) -> dict:
    """The place of each scored voxel in ``unit_scores``: its vertex on fsaverage5 (the 20,484 vertices of both
    hemispheres, the left first), the full surface also for a masked variant."""
    index = np.arange(_VERTICES) if mask is None else np.flatnonzero(mask)
    return {'space': 'fsaverage5', 'index': index, 'hemisphere': np.where(index < _VERTICES // 2, 'lh', 'rh')}


def _mask_attrs(mask, reliability_threshold=None, voxel_mask_fn=None) -> dict:
    """The voxel mask of a Lahner2024 score: its size and the rule that chose it (the kept voxels are the rows of
    ``unit_scores``)."""
    if mask is None:
        return {}
    attrs = {'voxel_mask_n_total': int(mask.size), 'voxel_mask_n_kept': int(mask.sum())}
    if reliability_threshold is not None:
        attrs['reliability_threshold'] = float(reliability_threshold)
    if voxel_mask_fn is not None:
        attrs['voxel_mask_source'] = voxel_mask_fn.__name__
    return attrs


def _split(assembly, stimuli) -> Tuple[List[str], List[str]]:
    """``(training-set ids, test-set ids)`` of the assembly. The presented table
    and the assembly must hold the same videos (a video of the assembly that is not
    presented would enter the mask and the ceilings but not the fit or the score),
    and both sets must be present; otherwise this raises, before any subject runs."""
    ids = {str(i) for i in assembly['stimulus_id'].values}
    table = {str(i) for i in stimuli['stimulus_id']}
    no_bold, not_presented = sorted(table - ids), sorted(ids - table)
    if no_bold or not_presented:
        raise ValueError(
            'The stimulus table and the assembly must hold the same videos: '
            f'{len(no_bold)} stimuli of the table have no BOLD in the assembly '
            f'(for example {no_bold[:3]}), and {len(not_presented)} videos of the '
            f'assembly are not in the table (for example {not_presented[:3]}).')
    test = boldmoments_test_set(ids)
    if not test:
        raise ValueError('The assembly holds no test-set video (id above 1000): '
                         'there is nothing to score.')
    train = sorted(ids - set(test))
    if not train:
        raise ValueError('The assembly holds no training-set video: there is nothing to fit.')
    return train, test


def _participant_mean(assembly, ids) -> np.ndarray:
    """``(videos, voxels)``: the mean of the participants for each video of ``ids``, in that order. Kept in the
    result store (``_kept``), keyed by the values, their dimensions, the ids of the presentations and ``ids``."""
    neural = assembly.squeeze('time_bin', drop=True)
    ids = list(ids)
    return _kept('participant_mean', (neural.values, neural.dims, _ids(neural['stimulus_id'].values), _ids(ids)),
                 lambda: neural.groupby('stimulus_id').mean('presentation')
                 .sel(stimulus_id=ids).transpose('stimulus_id', 'neuroid').values)


# The fit of every Lahner2024 benchmark, as the score states it (the protocol of the data set).
_FIT = ('scikit-learn ridge, penalty fixed at 1, on the raw features (no scaler), to the mean of the 10 '
        'participants for each video; one fit on the training-set videos (id up to 1000), the Pearson r of '
        'each voxel on the test-set videos (id above 1000)')
_VOXEL_ATTRS = ('ceiling_aggregation', 'unit', 'median_of_voxel_values', 'mean_r', 'n_voxels_scored',
                'n_voxels_excluded')


def _visual_benchmark(*, identifier: str, form: str, reliability_threshold: Optional[float] = None,
                      sample_times_ms: Sequence[float] = DEFAULT_SAMPLE_TIMES_MS):
    """A visual-only Lahner2024 benchmark: ``VoxelBenchmark`` with the parts of this data set.

    One input form per benchmark (Contract Rule 5.1): with ``form='clips'`` the clips go on
    ``vision:video``; with ``form='frames'`` the frames at ``sample_times_ms`` of each clip go
    on ``vision:image`` and the frames of a clip are averaged (Contract Rule 5.9; the score
    states ``input_adaptation``). The target is the mean of the 10 participants (one entry,
    ``participant-mean``); the fit is ``_FIT``. The clip form also scores a subject that predicts the
    vertices of fsaverage5 itself (``units:fsaverage5``, ``VoxelBenchmark``'s direct path): its prediction of the
    93 test-set videos, with no fit (``_visual_direct``).
    With ``reliability_threshold`` only the voxels whose split-half reliability on the
    training-set videos is at least that value are scored, and the score is normalized by
    the reliability of each voxel on the test-set videos (``voxel_score``); without it every
    voxel is scored and the score is the median r.
    """
    from brainscore.benchmarks import VoxelBenchmark
    from brainscore.presentation import frames_from_clip
    times = list(sample_times_ms)
    forms = {'clips': ('vision:video', lambda stimuli: clip_table(stimuli, f'{stimuli.identifier}-videos'), None, 1),
             'frames': ('vision:image', lambda stimuli: _pictures_only(frame_table(stimuli, times)), frames_from_clip(times),
                        len(times))}
    channel, show, adaptation, rows_per_clip = forms[form]
    benchmark = VoxelBenchmark(
        identifier, region='IT', participants=('participant-mean',), bibtex=BIBTEX, version=2,
        measures_ceiling=reliability_threshold is not None,
        stimuli=lambda: load_stimulus_set('BOLDMoments'),
        inputs={channel: (show, adaptation)},
        data=lambda participant, stimuli: _visual_data(stimuli, reliability_threshold),
        consume=lambda table, parts: _per_clip(table), fit=_visual_fit, value=_visual_value,
        stated=lambda layers, fitted: _visual_stated(fitted, reliability_threshold),
        units=lambda r, part: dict(**voxel_rows(r, part['ceiling']), **_place(part['mask'])),
        unit_rule={'unit_value': 'median'} if reliability_threshold is None else PER_VOXEL_RULE,
        **({'direct': _visual_direct, 'space': 'fsaverage5'} if form == 'clips' else {}),
        execution_plan={'n_extraction_presentations': lambda: len(benchmark.stimulus_set) * rows_per_clip,
                        'metric_observations': lambda: len(benchmark.stimulus_set), 'n_targets': _VERTICES})
    return benchmark


def _pictures_only(frames):
    """The frame table without the clip column: a subject that takes clips too sees only the
    pictures. The identifier (the activation store key) and the picture paths stay."""
    shown = frames.drop(columns='video_path')
    shown.identifier, shown.stimulus_paths = frames.identifier, frames.stimulus_paths
    return shown


def _visual_data(stimuli, reliability_threshold) -> dict:
    """The target, the split, the voxel mask and the ceilings of the participant mean."""
    assembly = load_dataset('Lahner2024-fMRI')
    train, test_ids = _split(assembly, stimuli)
    ids = [str(stimulus_id) for stimulus_id in stimuli['stimulus_id']]
    mask = _select_voxels(reliability_threshold, None,
                          lambda: _split_half_reliability(assembly, stimuli=train))
    target, ceiling = _participant_mean(assembly, ids), None
    if mask is not None:
        target = target[:, mask]
        ceiling = np.clip(np.asarray(reliability_on_test_set(assembly), dtype=float)[mask], 0.0, 1.0)
    test = np.isin(np.asarray(ids, dtype=str), test_ids)
    return {'facts': {'n_videos_fitted': int((~test).sum()), 'n_videos_scored': int(test.sum())},
            'stimulus_id': ids, 'test': test, 'target': target, 'ceiling': ceiling, 'mask': mask,
            'index': _place(mask)['index']}


def _per_clip(table):
    """``(add, finish)``: the response of each clip, in table order. On the frame table
    (``clip_id``) the frames of a clip are averaged, as ``temporal_bin`` averages them."""
    kept = {}

    def add(values, layers, positions):
        kept['values'], kept['layers'] = values, layers         # one session over every row

    def finish():
        values = kept['values']
        if 'clip_id' not in table.columns:
            return values, kept['layers']
        clips = np.asarray(table['clip_id']).astype(str)
        return (np.stack([values[clips == clip].mean(axis=0) for clip in dict.fromkeys(clips)]),
                kept['layers'])
    return add, finish


def _visual_fit(features, layers, part) -> tuple:
    """One ridge fit on the training-set videos, the r of each voxel on the test-set videos (``_FIT``)."""
    return cross_validated_r(features, part['target'], [(~part['test'], part['test'])],
                             ridge(1.0, SklearnRidge()))[0], {}


def _visual_direct(prediction, part) -> tuple:
    """The r of each voxel on the test-set videos of a direct prediction (no fit), the same videos as
    ``_visual_fit``. The score then states no fit and no fitted video (a part of this run, not the kept one)."""
    part['direct'] = True
    part['facts'] = {key: value for key, value in part['facts'].items() if key != 'n_videos_fitted'}
    return held_out_r(part['target'][part['test']], prediction[part['test']]), {}


def _visual_value(benchmark, r, part) -> tuple:
    """``voxel_score`` of the participant mean; its voxel attributes are kept on ``part``."""
    score = voxel_score(benchmark, r, part['ceiling'])
    part['voxel'] = {key: score.attrs[key] for key in _VOXEL_ATTRS if key in score.attrs}
    measured = part['ceiling'] is not None
    return (float(score) if measured else None, float(score.attrs['raw']),
            float(score.attrs['ceiling']) if measured else None, {})


def _visual_stated(fitted, reliability_threshold) -> dict:
    (part, _), = fitted.values()
    return dict(part['voxel'], **part['facts'], **_mask_attrs(part['mask'], reliability_threshold),
                **({} if part.get('direct') else {'fit': _FIT}))


class Lahner2024BOLDMoments(BenchmarkBase):
    """Naturalistic fMRI benchmark: predict per-video BOLD responses (GLM betas).

    Args:
        channels: what the benchmark sends. ``('vision:image', 'vision:video')``
            (default) records ``neural:IT``; adding ``'audio'`` also sends the
            sound track of each clip and records ``neural:A1``. Both regions are
            always requested; a subject that takes one of the two streams is shown
            that stream alone (a partial match) and answers both regions from it,
            as its ``output_inputs`` allow. ``attrs['scored_inputs']`` names the
            inputs shown.
        sample_times_ms: the frames a stills-only subject sees from each clip.
        ceiling: a measured noise ceiling; the score is then normalized by the
            reliability of each voxel on the scored test-set videos (``voxel_score``).
        reliability_threshold: score only the voxels whose split-half
            reliability on the training-set videos is at least this value.
            Every variant fits on the training-set videos and scores the
            test-set videos (see the module docstring). The time-resolved
            class selects on the test-set videos instead.
        voxel_mask_fn: score only the voxels of this mask (for example
            ``build_auditory_mask``). Give at most one of the two.
        identifier: the benchmark identifier (required; the registry key of the variant).
    """

    def __init__(
        self,
        channels: Sequence[str] = _VISUAL,
        sample_times_ms: List[float] = list(DEFAULT_SAMPLE_TIMES_MS),
        ceiling: Optional[float] = None,
        reliability_threshold: Optional[float] = None,
        voxel_mask_fn: Optional[Callable[[], np.ndarray]] = None,
        *,
        identifier: str,
    ):
        if reliability_threshold is not None and voxel_mask_fn is not None:
            raise ValueError('Give reliability_threshold or voxel_mask_fn, not both.')
        channels, regions = channel_regions(channels)
        self.required_input_channels = channels
        self.requested_output_channels = frozenset(f'neural:{region}' for region in regions)
        self._regions = regions
        self._audio = 'audio' in channels
        self._sample_times_ms = list(sample_times_ms)
        self._reliability_threshold = reliability_threshold
        self._voxel_mask_fn = voxel_mask_fn
        self._assembly: Optional[NeuronRecordingAssembly] = None
        self._stimulus_set = None
        self._mask_rel: Optional[np.ndarray] = None
        self._ceiling_rel: Optional[np.ndarray] = None
        self._voxel_mask: Optional[np.ndarray] = None
        super().__init__(
            identifier=identifier,
            version=2,
            parent='naturalistic',
            ceiling=not_estimated('The fMRI responses of the participants. Measure: the raw correlation. '
                                  'No ceiling: none is measured.')
            if ceiling is None else Score(float(ceiling)),
            bibtex=BIBTEX,
        )

    @property
    def assembly(self) -> NeuronRecordingAssembly:
        if self._assembly is None:
            self._assembly = load_dataset('Lahner2024-fMRI')
        return self._assembly

    @property
    def stimulus_set(self):
        if self._stimulus_set is None:
            self._stimulus_set = load_stimulus_set('BOLDMoments')
        return self._stimulus_set

    def _mask_reliability(self) -> np.ndarray:
        """The reliability that selects the voxels: ``_split_half_reliability`` on the
        training-set videos of the assembly (the videos the fit sees), computed once."""
        if self._mask_rel is None:
            self._mask_rel = _split_half_reliability(self.assembly, stimuli=self._split()[0])
        return self._mask_rel

    def _ceiling_reliability(self) -> np.ndarray:
        """The reliability that gives the ceilings: ``reliability_on_test_set``, the
        reliability of the scored videos, computed once. It is not a parameter of the
        fit, and the voxels were selected on the training-set videos."""
        if self._ceiling_rel is None:
            self._ceiling_rel = reliability_on_test_set(self.assembly)
        return self._ceiling_rel

    def _split(self) -> Tuple[List[str], List[str]]:
        """``(training-set ids, test-set ids)``: the module function ``_split`` on this benchmark's data."""
        return _split(self.assembly, self.stimulus_set)

    @property
    def voxel_mask(self) -> Optional[np.ndarray]:
        """The scored voxels (``None``: all of them); computed once."""
        if self._voxel_mask is None:
            self._voxel_mask = _select_voxels(self._reliability_threshold, self._voxel_mask_fn,
                                              self._mask_reliability)
        return self._voxel_mask

    def _frames(self):
        return frame_table(self.stimulus_set, self._sample_times_ms)

    @property
    def execution_plan(self) -> ExecutionPlan:
        """The memory plan: at most one extracted row per clip and frame, one metric row
        per clip, a ridge fit and no ceiling metric. The probe shows one clip the way
        the run shows it to the subject (``_probe``).

        Limit: when the probe gives no feature width (the subject gives no response to the
        probe row), the memory check does not run: the guard is off for that run, and the
        score states the reason in ``attrs['memory_check']``."""
        n_clips = len(self.stimulus_set)
        return ExecutionPlan(
            # ponytail: the frames route holds the most rows; a clip subject holds fewer.
            n_extraction_presentations=n_clips * len(self._sample_times_ms),
            metric_observations=n_clips, metric_category='ridge', runs_ceiling_metric=False,
            n_targets=_VERTICES, probe_stimuli=self._probe)

    def _probe(self, subject):
        """One row: the first clip in every stream the run shows ``subject`` (the clip
        or a frame of it, and the sound), read from the same files as the run. The frame
        is in ``image_path``, the one picture column every extractor reads."""
        import pandas as pd
        from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet
        stimuli = self.stimulus_set
        first = str(stimuli['stimulus_id'].iloc[0])
        row = {'stimulus_id': first}
        for stream, channel, _ in stream_regions(
                subject, taken_inputs(subject, self.required_input_channels), self._regions):
            if stream == 'audio':
                table = clip_table(stimuli, stimuli.identifier, ids=[first], sound=True)
            elif channel == 'vision:video':
                table = clip_table(stimuli, stimuli.identifier, ids=[first])
            else:
                table = self._frames().iloc[:1].rename(columns={'image_file_name': 'image_path'})
            row.update({column: table[column].iloc[0] for column in table.columns
                        if column in ('video_path', 'audio_path', 'image_path')})
        probe = StimulusSet(pd.DataFrame([row]))
        probe.identifier = f'{stimuli.identifier}-memory-probe'
        return probe

    def _per_voxel_ceiling(self, mask):
        """The reliability on the scored test-set videos per scored voxel, a share of
        variance; ``None`` without a measured ceiling.

        Whole cortex and every variant without a measured ceiling hold
        ``not_estimated()`` and take the scalar path. A voxel of the mask whose
        reliability on the scored videos is at or below zero gets a reliability of zero:
        ``voxel_score`` leaves it out of the median and counts it in
        ``n_voxels_excluded``.
        """
        if not _ceiling_measured(self):
            return None
        rel = np.asarray(self._ceiling_reliability(), dtype=float)
        if mask is not None:
            rel = rel[np.asarray(mask, dtype=bool)]
        return np.clip(rel, 0.0, 1.0)

    def _features(self, subject):
        """``(features (n_videos, n_features), clip_ids, attrs)`` recorded through ``participate``.

        Every region the benchmark names is requested (rule 5.1a). The streams
        shown are the benchmark inputs the subject takes in (``taken_inputs``, the
        rule of pre-flight), and each region is recorded from a stream the subject
        can answer it from (``stream_regions``). ``attrs['scored_inputs']`` names
        the inputs shown (Contract Rules 5.4, 5.5); the two-stream labels are set
        only when both streams are shown.
        """
        stimuli = self.stimulus_set
        plan = stream_regions(subject, taken_inputs(subject, self.required_input_channels),
                              self._regions)
        scored = sorted(channel for _, channel, _ in plan)
        if [stream for stream, _, _ in plan] == ['video']:
            responses = record_visual(
                subject, lambda: clip_table(stimuli, f'{stimuli.identifier}-videos'),
                self._frames, plan[0][2])
            clip_ids = read_stimulus_ids(responses[0])
            features = np.concatenate(
                [align(time_mean(response), read_stimulus_ids(response), clip_ids)
                 for response in responses], axis=1)
            attrs = self._visual_attrs(subject)
            if self._audio:
                attrs['scored_inputs'] = scored
            return features, clip_ids, attrs
        # The sound, with the visual stream when the subject takes it. Differences
        # from the one-stream route above, kept so no score moves: the clip table is
        # named '-multimodal-video', and the time bins are averaged with xarray's
        # NaN-skipping mean (the one-stream route and the time-resolved benchmark use
        # numpy's mean; the two differ only when a response holds NaN).
        # The sound tracks are checked before any stream is recorded.
        sound = clip_table(stimuli, f'{stimuli.identifier}-multimodal-audio', sound=True)
        streams = []
        for stream, _, regions in plan:
            if stream == 'video':
                responses = record_visual(
                    subject, lambda: clip_table(stimuli, f'{stimuli.identifier}-multimodal-video'),
                    self._frames, regions)
            else:
                responses = record_clips(subject, sound, regions)
            streams.append((stream, [response.mean(dim='time_bin') if 'time_bin' in response.dims
                                     else response for response in responses]))
        clip_ids = read_stimulus_ids(streams[0][1][0])
        blocks = [np.concatenate([align(response.values, read_stimulus_ids(response), clip_ids)
                                  for response in responses], axis=1)
                  for _, responses in streams]
        attrs = {f'n_features_{stream}': int(block.shape[1])
                 for (stream, _), block in zip(streams, blocks)}
        attrs['scored_inputs'] = scored
        if len(streams) == 2:
            attrs.update(pipeline='multimodal_av_concat', mode='concat')
        return np.concatenate(blocks, axis=1), clip_ids, attrs

    def _visual_attrs(self, subject) -> dict:
        """The route of a one-stream score: whole clips, or frames sampled from them."""
        from brainscore.presentation import frames_from_clip, takes_video
        if takes_video(subject):
            return {'pipeline': 'video_native', 'input_adaptation': None, 'note': (
                'Video-native model: full temporal dynamics preserved '
                'through the encoder; features mean-pooled across output '
                'time steps for regression against the single Lahner2024 '
                'BOLD estimate per video.')}
        return {
            'pipeline': 'frame_aggregation',
            'input_adaptation': frames_from_clip(self._sample_times_ms),
            'sample_times_ms': self._sample_times_ms,
            'n_frames_per_video': len(self._sample_times_ms),
            'note': (f'{len(self._sample_times_ms)} static frames per video, '
                     f'mean-pooled before regression. Temporal dynamics discarded. '
                     f'See benchmark docstring.'),
        }

    def __call__(self, subject) -> Score:
        self._split()   # every stimulus has BOLD and both sets exist, or this fails before the subject runs
        features, clip_ids, route_attrs = self._features(subject)

        # Average the participants; align to the response order; keep the scored voxels.
        neural_mat = _participant_mean(self.assembly, clip_ids)
        mask = self.voxel_mask
        if mask is not None:
            neural_mat = neural_mat[:, mask]

        # One fit on the training-set videos, the correlation on the test-set videos:
        # one fixed fold, so held_out_r correlates over the test-set rows only. Ridge
        # (scikit-learn, penalty 1) on the raw features: it centres through its
        # intercept; a StandardScaler over-rescales features of unequal variance and
        # lowers the fit.
        test = np.isin(np.asarray(clip_ids, dtype=str), self._split()[1])
        per_voxel_r, _ = cross_validated_r(
            features, neural_mat, [(~test, test)], ridge(1.0, SklearnRidge()))
        score = voxel_score(self, per_voxel_r, self._per_voxel_ceiling(mask),
                            units={'participant': 'participant-mean', **_place(mask)})
        score.attrs.update(_mask_attrs(self.voxel_mask, self._reliability_threshold, self._voxel_mask_fn))
        score.attrs['n_videos_fitted'] = int((~test).sum())
        score.attrs['n_videos_scored'] = int(test.sum())
        score.attrs.update(route_attrs, fit=_FIT)
        return score

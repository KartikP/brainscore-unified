"""THINGS EEG2 benchmark (Gifford et al. 2022, NeuroImage 264:119754): ``Gifford2022-EEG-things``.

Ten participants saw THINGS images in a rapid serial visual presentation while their EEG was recorded: 16,540
training images (1,654 concepts x 10 images, 4 repetitions each) and 200 test images (200 other concepts, 80
repetitions each). The data are the 17 occipital and parietal channels of the authors' preprocessing, 100 samples
from -200 to 790 ms (the data plugin ``things-eeg2``; its README states the steps of the source).

The benchmark asks ``neural:cortex`` on ``vision:image``: a scalp measurement names no brain region (Contract Rule
5.1a). Limit: scalp sensors sum the activity of more of the brain than the layers a model names for ``cortex``; the
17 channels are the occipital and parietal set of Gifford et al. 2022, not a region of the model.

1. Target: one column for each sensor at each time point of the window, 60 ms to 500 ms (500 excluded: 44 time
   points of 10 ms); per image, the mean over its repetitions (4 for a training image, 80 for a test image).
2. Points: a sensor-time point counts when its reliability (``across_trial_variance``) over the 4 training repetitions is
   above 0, measured on the training images only. The score states how many points count, per participant and per
   time point. A time point of a participant with no point that counts is left out of that participant's mean.
3. Fit: the banded ridge of the whole-brain forms (``banded_ridge``, himalaya, random search): one band for each
   layer that the model names for ``cortex``, each band the image-by-image product of its layer
   (``layer_products``, kept in float32), the band weights and the penalty chosen per point on 5 inner folds of the
   training images, the folds by concept. One fit for the points of all participants: they saw the same images,
   and the search chooses for each point alone (see ``_fit``). Each image's response is one response of the model
   (a static response), used for every time point; a response with its own time bins is averaged over them, and
   the score states the count (``time_bins_averaged``, the voxel class).
4. Value of a time point: sign(m) m^2 / C (``voxel_score``), m the median held-out r over the points that count at
   that time (r against the mean of the 80 test repetitions) and C their median reliability (of the mean
   of the 80 test repetitions, from the variance across them). A time point whose median
   reliability is 0 has no ceiling and no value. A participant's value: the mean over the other time points of the
   window (``n_time_bins_scored``). The benchmark value: the mean over the participants.

Reference: the ceiling of the repeated test presentations (step 4); the null models ``pixels`` and
``random-vit-b-32`` are the floors (their values are in ``README.md``).

A small form (``training_concepts``) uses the training images of the first concepts only, in the order of the
stimulus set (``stimuli.csv``, 10 images each), for the fit and for the training ceiling of step 2; the test images
and steps 1 to 4 are those of the full form. Its values are not comparable with those of the full form, and its
floors are not measured yet.
"""
from functools import lru_cache, partial
from typing import Optional

import numpy as np

from brainscore import load_dataset, load_stimulus_set
from brainscore.benchmarks import VoxelBenchmark, across_trial_variance, restated, voxel_score
from brainscore.metrics.encoding import (
    banded_ridge, banded_ridge_bytes, banded_ridge_stated, held_out_r, layer_products)
from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet

BIBTEX = """@article{gifford2022things,
  title={A large and rich EEG dataset for modeling human visual object recognition},
  author={Gifford, Alessandro T. and Dwivedi, Kshitij and Roig, Gemma and Cichy, Radoslaw M.},
  journal={NeuroImage},
  volume={264},
  pages={119754},
  year={2022},
}"""

DATA = 'things-eeg2'
PARTICIPANTS = tuple(f'sub-{index:02d}' for index in range(1, 11))
WINDOW_MS = (60, 500)                       # the late end excluded: 44 time points of 10 ms
WINDOWS_MS = ((60, 150), (150, 300), (300, 500))
# The penalties of the whole-brain forms (StLaurent2026 cortex), for kernels of total variance 1: 10^-4 to 10^6 in
# half decades.
ALPHAS = tuple(float(10.0 ** (e / 2)) for e in range(-8, 13))
# How himalaya holds its work (banded_ridge ``memory``), measured on 16,540 training images and a GPU of 44.4 GiB
# (2026-12-10): with the kernels on the device it holds three copies of each band (its copy, the copy its intercept
# centres, the weighted kernels of a draw before their sum), and random-vit-b-32 (12 bands) ran out of GPU memory.
# The kernels stay on the host (one copy of each band on the device); the refit solves one penalty at a time (one
# training x training matrix, not one per penalty); each participant's points are one batch of the search
# (``_fit``; ``n_targets_batch`` is set there).
MEMORY = {'n_alphas_batch': 1, 'Ks_in_cpu': True}
# The GPU memory of the fit (torch_cuda backend), in training x training matrices of float32: one copy of each band
# and at most 8 more (the weighted kernel of a draw, the inner-fold kernels and their decomposition, the matrices
# of one penalty; 6 measured with pixels, 2026-12-10).
GPU_COPIES_PER_BAND, GPU_FIXED_COPIES = 1, 8
# Limit: the host memory plan counts 12 bands (the products kept and the class's copy of them, the scaled training
# kernels, and the three copies himalaya makes on the host: its copy, the centred copy, the weighted kernels of a
# draw); a model with more layers holds more than the plan counts, about 6.6 GB of host memory per layer, and the
# check before the fit (_check_fit_memory) refuses it there, after the response.
PLAN_BANDS = 12
# One fit for the points of all participants against a fit of one participant alone (alexnet, sub-01, 2026-12-10):
# the same search, the refit rounds otherwise in float32; the largest difference was 1.9e-8 in the participant value
# and 7.6e-7 in the r of a point. The tolerance this benchmark states for the two strategies (Contract Rule 4.10 b).
ONE_FIT_TOLERANCE = 1e-6
# The fewest training concepts of a small form: the inner folds of the fit are 5, by concept.
MIN_CONCEPTS = 5
STATED = {
    'data': 'THINGS EEG2 (Gifford et al. 2022), the 17 occipital and parietal channels of the authors\' '
            'preprocessing (OSF 3jk45; data plugin things-eeg2)',
    'target': 'one column per sensor and time point of the window; per image the mean over its repetitions (4 '
              'training, 80 test)',
    'window_ms': list(WINDOW_MS),
    'point_selection': 'a sensor-time point counts when its reliability (across_trial_variance) over the 4 training '
                       'repetitions of the training images is above 0',
    'split': 'the authors\' split: 16,540 training images (the fit) and 200 test images '
             '(the score); band weights and penalties on 5 inner folds of the training images by concept',
    'ceiling_method': 'per point the reliability of the mean of the 80 test repetitions, from the variance across them '
                      '(across_trial_variance); per time point sign(m) * m ** 2 / C, m the median r and C the median reliability of the points that '
                      'count there',
    'unit': 'mean over participants of the participant values; each participant: the mean over the time points of '
            'the window of sign(m) * m ** 2 / C',
    'ceiling_aggregation': 'mean over participants of the mean over the time points of the median reliability',
    'floors': 'the null models pixels and random-vit-b-32, scored on this benchmark (README.md); the ceiling is '
                 'that of the 80 repeated test presentations',
    'region_note': 'cortex: a scalp measurement names no brain region (Contract Rule 5.1a); Limit: scalp sensors sum '
                   'the activity of more of the brain than the layers a model names for cortex',
    'fit': 'a banded ridge (himalaya, random search): one band per layer the model names for cortex, each layer '
           'centred and scaled to the same total variance on the training images, no reduction (the kernel of each '
           'layer, float32); band weights and penalty chosen per point on 5 inner folds of the training images by '
           'concept; one fit for the points of all participants',
    'visual_degrees': 7,          # "presented centrally with a visual angle of 7 degrees" (p.2)
}


def Gifford2022Things(participants=PARTICIPANTS, *, identifier: str, root=None,
                       training_concepts: Optional[int] = None) -> VoxelBenchmark:
    """Predict the EEG of each sensor and time point of the window from a model's ``cortex`` layers (module
    docstring).

    Args:
        participants: the participants scored.
        identifier: the registry key.
        root: the packaged folder (default: the place ``package_data('things-eeg2')`` writes, or the hosted copy).
        training_concepts: the count of training concepts of the fit, the first ones in the order of the stimulus
            set (10 images each); None (the default): every concept. At least ``MIN_CONCEPTS``.
    """
    if training_concepts is not None and (isinstance(training_concepts, bool) or not isinstance(
            training_concepts, int) or training_concepts < MIN_CONCEPTS):
        raise ValueError(f'training_concepts: a whole number of at least {MIN_CONCEPTS}, because the fit chooses its '
                         f'penalties on {MIN_CONCEPTS} inner folds by concept; got {training_concepts!r}.')
    banded_ridge_stated(ALPHAS)         # the fit needs himalaya: refused before any model pass
    participants = tuple(dict.fromkeys(participants))
    run = {}                            # the parts of this run and the one fit of all participants (_fit)

    def consume(stimuli, parts):
        run.clear()
        run['parts'] = parts
        return layer_products(len(stimuli), dtype=np.float32)
    sizes = lru_cache(maxsize=1)(partial(_sizes, participants[0], root, training_concepts))   # read once, no values
    targets = lambda: sizes()['points'] * len(participants)                   # at most: every point counts
    kept = lambda: targets() * (sizes()['images'] + 2) * 8                   # the targets and ceilings, float64
    products = lambda: PLAN_BANDS * sizes()['images'] ** 2 * 4
    return VoxelBenchmark(
        identifier, region='cortex', participants=participants, bibtex=BIBTEX,
        stimuli=partial(_stimuli, root, training_concepts),
        data=partial(_data, root=root, concepts=training_concepts),
        consume=consume, layers_per_pass='memory', fit=partial(_fit, run=run, identifier=identifier), value=_value,
        stated=partial(_stated, run=run, text=_stated_text(training_concepts)),
        execution_plan={
            'n_targets': targets, 'metric_feature_width': lambda: sizes()['images'], 'part_copy_bytes': 16,
            # While the model answers: the targets and the products kept as the layers come.
            'data_bytes': lambda: kept() + products(),
            # A peak of its own, when no part of the response is held: the larger of the reading of one participant
            # (its trials in float64, and their window as columns) and the fit (the products, the class's copy of
            # them for a participant, the scaled training kernels and the three copies himalaya makes of them on
            # the host, MEMORY, and the arrays it keeps on the host). Measured on alexnet (7 bands, 2026-12-10):
            # 44.7 GB at the fit. Measured peak of the process: full form, alexnet, 68.2 GB host and 19.6 GB GPU; small
            # form, host 11.4 to 11.9 GB for alexnet and pixels; for random-vit-b-32, 94.6 GB with the activation store
            # on (94.8 GB with no GPU, also with the store on); 12.6 GB with the store off, in 12 parts (16 GB, no GPU).
            'data_peak_bytes': lambda: kept() + max(2 * sizes()['trial_values'] * 8, 2 * products() + 4 * PLAN_BANDS *
                                                    sizes()['training'] ** 2 * 4 + banded_ridge_bytes(
                sizes()['training'], sizes()['images'] - sizes()['training'], PLAN_BANDS, len(ALPHAS), targets()))})


def _stated_text(concepts: Optional[int]) -> dict:
    """``STATED``; for a small form, the split and the point selection name its training concepts."""
    if concepts is None:
        return STATED
    images = f'the training images of the first {concepts} training concepts in the order of stimuli.csv'
    return {**STATED, 'training_concepts': concepts,
            'floors': 'not measured yet for this small form: the floors in README.md are those of the full form; the '
                      'ceiling is that of the 80 repeated test presentations',
            'point_selection': 'a sensor-time point counts when its reliability (across_trial_variance) over the 4 training '
                               f'repetitions of {images} is above 0',
            'split': f'the authors\' split, the fit on {images} (10 images each) and the score on the 200 test '
                     'images; band weights and penalties on 5 inner folds of these training images by concept'}


def _first_concepts(stimulus_ids, concepts: int) -> np.ndarray:
    """Which rows of the training images (in their order) are of the first ``concepts`` concepts; the concept of
    an image is its name without the last ``_`` part, as the folds of the fit read it."""
    names = np.asarray([i.rsplit('_', 1)[0] for i in np.asarray(stimulus_ids).astype(str)])
    order = list(dict.fromkeys(names))
    if concepts > len(order):
        raise ValueError(f'training_concepts: {concepts}, but the training images have {len(order)} concepts.')
    return np.isin(names, order[:concepts])


def _stimuli(root, concepts: Optional[int]):
    """The stimulus set: every image, or for a small form its training images and every test image (with an
    identifier of its own)."""
    stimuli = load_stimulus_set(DATA, root=root)
    if concepts is None:
        return stimuli
    training = (stimuli['split'] == 'training').values
    keep = ~training
    keep[training] = _first_concepts(stimuli['stimulus_id'].values[training], concepts)
    small = StimulusSet(stimuli[keep].reset_index(drop=True))
    small.identifier = f'{stimuli.identifier}-{concepts}-concepts'
    small.stimulus_paths = dict(zip(small['stimulus_id'], small['image_path']))
    return small


def _select(trials, split: str, concepts: Optional[int]):
    """The trials of a split as they are, or for a small form the training trials of its concepts; nothing is
    read but the image names."""
    if concepts is None or split != 'training':
        return trials
    return trials.isel(presentation=np.flatnonzero(_first_concepts(trials['stimulus_id'].values, concepts)))


def _sizes(participant: str, root, concepts: Optional[int] = None) -> dict:
    """The counts of the memory plan, from one participant's packaged files read without their values: the images,
    the training images, the sensor-time points of the window, and the trial values of both splits."""
    counts = {'images': 0, 'trial_values': 0}
    for split in ('training', 'test'):
        with load_dataset(DATA, participant, split, root=root) as opened:        # opened, not read
            trials = _select(opened, split, concepts)
            images = len(np.unique(trials['image_index'].values))
            counts['images'] += images
            counts['training'] = counts.get('training', images)
            counts['trial_values'] += int(np.prod(list(trials.sizes.values())))
            times = trials['time_ms'].values
            counts['points'] = trials.sizes['sensor'] * int(((times >= WINDOW_MS[0]) & (times < WINDOW_MS[1])).sum())
    return counts


def _data(participant: str, stimuli, *, root, concepts: Optional[int] = None) -> dict:
    """The target, the points that count and the ceilings of one participant (steps 1, 2 and 4); for a small form,
    the training trials of its concepts, selected before they are read."""
    split = {}
    for name in ('training', 'test'):
        opened = load_dataset(DATA, participant, name, root=root)
        n = int(opened['repetition'].values.max()) + 1          # every image of the split, before any selection
        if not (np.bincount(opened['image_index'].values) == n).all():
            raise ValueError(f'{participant} {name}: an image without {n} repetitions.')
        trials = _select(opened, name, concepts).load()
        in_window = (trials['time_ms'].values >= WINDOW_MS[0]) & (trials['time_ms'].values < WINDOW_MS[1])
        values = trials.values[:, :, in_window].reshape(len(trials), -1)       # one column per sensor and time
        repetition = trials['repetition'].values
        image = trials['stimulus_id'].values.astype(str)
        values = values.reshape(-1, n, values.shape[1])         # images x repetitions x points
        if not (np.array_equal(image, np.repeat(image[::n], n)) and np.array_equal(
                repetition, np.tile(np.arange(n), len(values)))):
            raise ValueError(f'{participant} {name}: the trials are not in the order image, repetition.')
        split[name] = image[::n], values.mean(axis=1), across_trial_variance(values, trials_are='repetition')
        sensors = np.repeat(trials['sensor'].values.astype(str), in_window.sum())
        times = np.tile(trials['time_ms'].values[in_window], trials.sizes['sensor'])
        del trials, values
    (train_ids, train_mean, train_ceiling), (test_ids, test_mean, test_ceiling) = split['training'], split['test']
    ids = np.concatenate([train_ids, test_ids])
    expected = np.asarray(stimuli['stimulus_id']).astype(str) if stimuli is not None else ids
    if not np.array_equal(ids, expected):
        raise ValueError(f'{participant}: the images of the data are not those of the stimulus set, in its order.')
    counts = np.asarray(train_ceiling) > 0                      # the points that enter the value; every point is fitted
    facts = {'n_points': int(counts.size), 'n_points_counted': int(counts.sum()),
             'n_images_fitted': len(train_ids), 'n_images_scored': len(test_ids)}
    if not counts.any():
        return {'facts': facts, 'excluded': 'no sensor-time point with a training reliability above 0'}
    concept = np.concatenate([[i.rsplit('_', 1)[0] for i in train_ids], [i.rsplit('_', 1)[0] for i in test_ids]])
    return {'facts': facts, 'participant': participant, 'n_time_bins': len(np.unique(times)), 'stimulus_id': ids,
            'test': np.arange(len(ids)) >= len(train_ids), 'concept': concept,
            'target': np.concatenate([train_mean, test_mean]), 'ceiling': test_ceiling, 'counts': counts,
            'sensor': sensors, 'time_ms': times}


def _fit(products, layers, part, *, run, identifier: str) -> tuple:
    """The held-out r of each point of the participant. The first call fits the points of every participant of the
    run at once (``run['parts']``: the same images in the same order, and the same count of points) and keeps the
    predictions; the later calls read them. The search draws the same band weights for every point, chooses the
    weights and the penalty of each point from that point alone, and takes each participant's points as one batch
    (``n_targets_batch``), so each point gets the search it gets in a fit of its participant alone (in float32 a
    batch of another size can round differently and so choose otherwise for a point near a tie)."""
    if 'held' not in run:
        names = [name for name, kept in run['parts'].items() if 'excluded' not in kept]
        points = {run['parts'][name]['target'].shape[1] for name in names}
        if len(points) != 1:
            raise ValueError(f'the participants have different counts of sensor-time points: {sorted(points)}')
        train, test = ~part['test'], part['test']
        _check_fit_memory(products.shape[1], int(train.sum()), identifier)
        target = np.concatenate([run['parts'][name]['target'][train] for name in names], axis=1)
        held, chosen = banded_ridge(products, target, train, test, alphas=ALPHAS, groups=part['concept'][train],
                                    memory={**MEMORY, 'n_targets_batch': points.pop()})
        width = held.shape[1] // len(names)
        run['held'] = {name: held[:, place * width:(place + 1) * width] for place, name in enumerate(names)}
        weights = dict(zip(np.asarray(layers).astype(str).tolist(), chosen['band_weights']))
        run['chosen'] = {**chosen, 'band_weights': {layer: weights[layer] for layer in part['response_layers']}}
    return held_out_r(part['target'][part['test']], run['held'].pop(part['participant'])), {}


def _check_fit_memory(bands: int, rows: int, identifier: str) -> None:
    """Refuse a fit that the host or the GPU cannot hold, before it starts: the memory check of core judges the host
    for the plan's 12 bands and never the GPU; here the bands are known. The host: the scaled training kernels and
    the three copies himalaya makes of them (MEMORY), beside what the process holds now."""
    from brainscore_core import memory
    from brainscore_core.memory import MemoryError as CheckRefused
    host = 4 * bands * rows ** 2 * 4
    if host > memory.get_host_available_memory():
        raise CheckRefused(
            f'{identifier}: the fit of {bands} bands needs about {host / 1e9:.1f} GB more host memory (the '
            f'kernels of {rows} x {rows} float32, four copies of each band); {memory.get_host_available_memory() / 1e9:.1f} '
            'GB are available. Run it on a machine with more memory.')
    if banded_ridge_stated(ALPHAS)['fit_backend'] != 'torch_cuda':
        return
    import torch
    free, total = torch.cuda.mem_get_info()
    available = free + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
    needed = (GPU_COPIES_PER_BAND * bands + GPU_FIXED_COPIES) * rows ** 2 * 4
    if needed > available:
        raise CheckRefused(
            f'{identifier}: the fit of {bands} bands needs about {needed / 2 ** 30:.1f} GiB of GPU memory '
            f'({GPU_COPIES_PER_BAND} copy of each band\'s kernel of {rows} x {rows} float32 and '
            f'{GPU_FIXED_COPIES} more); this GPU has {available / 2 ** 30:.1f} GiB of {total / 2 ** 30:.1f} GiB '
            f'free. A model with at most {int((available / (rows ** 2 * 4) - GPU_FIXED_COPIES) // GPU_COPIES_PER_BAND)} '
            'cortex layers fits on this GPU.')


def _value(benchmark, r, part) -> tuple:
    """The participant's value: the mean over the time points of the window of ``voxel_score`` at each time point
    (step 4); its time course and window means are facts."""
    course = {}
    for time in np.unique(part['time_ms']):
        at = (part['time_ms'] == time) & part['counts']
        finite = at & np.isfinite(r)
        if finite.any() and np.median(np.asarray(part['ceiling'])[finite]) > 0:        # else no ceiling at this time
            score = voxel_score(benchmark, r[at], restated(part['ceiling'], part['ceiling'][at]))
            course[int(time)] = (float(score), float(score.attrs['raw']), float(score.attrs['ceiling']), int(at.sum()))
    if not course:
        counted = np.isfinite(r) & part['counts']
        raise ValueError(f"{part.get('participant')}: " + (
            'no time point of the window has a median reliability above 0 (the test repetitions): no ceiling to divide by.'
            if counted.any() else 'no sensor-time point that counts has an r: nothing to score.'))
    times = sorted(course)
    value, raw, ceiling = (float(np.mean([course[t][i] for t in times])) for i in range(3))
    part['course'] = course
    return value, raw, restated(part['ceiling'][0], ceiling), {'n_time_bins_scored': len(times), **_course_facts(course)}


def _course_facts(course: dict) -> dict:
    """The time course, its peak and the window means (NaN for a window without a scored time point)."""
    times = sorted(course)
    values = [course[t][0] for t in times]
    windows = {f'{a}-{b}': [v for t, v in zip(times, values) if a <= t < b] for a, b in WINDOWS_MS}
    return {'time_course_ms': times, 'time_course_value': values,
            'time_course_median_r': [course[t][1] for t in times],
            'time_course_points_counted': [course[t][3] for t in times],
            'peak_time_ms': times[int(np.argmax([course[t][1] for t in times]))],
            'window_means': {name: float(np.mean(of)) if of else float('nan') for name, of in windows.items()}}


def _stated(layers, fitted, *, run, text=STATED) -> dict:
    """The attributes beside the common ones: the method (``STATED``), the fit, the count of time points
    (Contract Rule 6.1) and the time course over the participants (the mean at each time point that every
    participant scored; with no such time point, ``time_course_note`` in place of the course and its peak)."""
    parts = [part for part, _ in fitted.values()]
    common = sorted(set.intersection(*(set(part['course']) for part in parts)))
    mean = {t: tuple(float(np.mean([part['course'][t][i] for part in parts])) for i in range(3)) +
            (int(sum(part['course'][t][3] for part in parts)),) for t in common}
    shared = _course_facts(mean) if mean else {'time_course_ms': [], 'time_course_note': (
        'no time point was scored in every participant: no shared time course, peak or window means')}
    stated = banded_ridge_stated(ALPHAS)
    stated['fit_search'] = {**stated['fit_search'], 'one_fit_tolerance': ONE_FIT_TOLERANCE,
                            'memory': {**MEMORY, 'n_targets_batch': 'the points of one participant'}}
    return dict(text, n_time_bins=parts[0]['n_time_bins'], bands=list(layers), **stated,
                n_points_counted=int(sum(part['facts']['n_points_counted'] for part in parts)),
                n_points=int(sum(part['facts']['n_points'] for part in parts)),
                fit_chosen=run['chosen'], **shared)

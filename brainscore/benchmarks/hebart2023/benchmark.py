"""THINGS-fMRI whole-brain benchmark (Hebart et al. 2023, eLife 12:e82580).

Three participants saw 8,740 THINGS images (720 concepts) in 12 fMRI sessions, at 10 degrees of visual angle: 8,640
images once (the first 12 exemplars of each concept) and 100 other images once in each session. The data are the
authors' single-trial responses (ICA-betas) of every voxel of each participant's brain mask, in its own T1w space,
packaged locally with ``package_data('hebart2023-things-fmri', part='sub-01')``.

``Hebart2023-fMRI-things-cortex`` asks ``neural:cortex`` on ``vision:image``. For each participant:

1. Rows: the 8,640 images shown once are the fit rows (one trial each), the 100 test images the scored rows
   (12 trials, one in each session). No test image is a fit row. The 12 sessions are cut in two fixed halves, the odd
   and the even sessions: the target of a half is the mean of its 6 trials of each test image.
2. Target: every voxel of the brain mask. Each voxel is z-scored with the mean and standard deviation of its fit rows;
   the test rows of each half are scaled with the same numbers. A voxel with a value that is not a number in its trials, or
   constant over the fit rows, is not fitted: its r is NaN and it does not count.
3. Fit: the banded ridge of the whole-brain benchmarks (``brainscore.metrics.encoding.banded_ridge``, the himalaya
   package, random search): one band for each layer that the model names for ``cortex``, each band the
   image-by-image product of its layer (``layer_products``, in float32), the band weights and the penalty chosen per
   voxel on 5 inner folds of the fit rows grouped by concept (100 draws, seed 0). The voxels are fitted in blocks of
   ``VOXEL_BLOCK`` (131,072, in ``voxel_id`` order), one search for each block; a block bounds the memory of the
   targets on the GPU and on the host. The value is defined with this block size: in float32 another block size
   rounds differently, so the r of a voxel can differ in its last digits (the choice of penalty and band weights was
   the same in the tests). One prediction of the 100 test images; Pearson r per voxel with the target of each half.
4. Ceiling: per half and voxel, the reliability of the mean of its 6 trials, from the variance across them
   (``across_trial_variance``).
5. Counted: a voxel counts in one half when its reliability in the OTHER half is strictly above ``COUNTED_ABOVE``
   (10 percent) and its r is finite. So no trial both selects a voxel and scores it.
6. Value: in each half sign(m) m^2 / C, m the median r and C the median ceiling of that half over its counted voxels
   (``voxel_score``); the value of a participant is the mean of its two halves (two folds, one fit).

The benchmark value is the mean over the participants. Every brain-mask voxel of each participant is a row of
``unit_scores`` (``r``, ``ceiling`` and ``counted`` in each half, the ``fold``; ``space`` ``native-T1w``, ``index`` = the authors' ``voxel_id``,
``region``: the first label of the design's order, else ``other``); ``region_score(score, mask)`` gives the value of
any other mask (a region) from the same table, with no new run.
The released ``nc_testset`` of the authors is not read: it comes from all 12 trials of the scored images.
"""
import json
from functools import lru_cache, partial

import numpy as np
import pandas as pd
import xarray as xr

from brainscore import load_stimulus_set
from brainscore.benchmarks import VoxelBenchmark, across_trial_variance, voxel_score
from brainscore.data.hebart2023 import data as things_fmri
from brainscore.metrics.encoding import (banded_ridge, banded_ridge_bytes, banded_ridge_stated, held_out_r,
                                         layer_products)

BIBTEX = """@article{hebart2023things,
  title={THINGS-data, a multimodal collection of large-scale datasets for investigating object representations in
         human brain and behavior},
  author={Hebart, Martin N. and Contier, Oliver and Teichmann, Lina and Rockter, Adam H. and Zheng, Charles Y. and
          Kidder, Alexis and Corriveau, Anna and Vaziri-Pashkam, Maryam and Baker, Chris I.},
  journal={eLife},
  volume={12},
  pages={e82580},
  year={2023},
}"""

DATA = things_fmri.NAME
PARTICIPANTS = things_fmri.PARTICIPANTS
COUNTED_ABOVE = 10.0        # percent of variance, strictly above: the reliability in the half that is not scored
HALVES = {'odd sessions': 0, 'even sessions': 1}      # the folds: the place of each half's first session, every second
REPEATS = 12                # trials of a test image, one in each session
VOXEL_BLOCK = 16 * 8192     # voxels of one banded ridge; part of the definition of the value (float32 rounding)
COLUMN_BLOCK = 16_384       # units of a layer multiplied at a time (8,740 x 16,384 x 8 bytes = 1.1 GB)
# The penalties of the cortex forms (StLaurent2026-fMRI-things-cortex): for kernels of total variance 1 and z-scored
# targets, 10^-4 to 10^6 in half decades.
ALPHAS = tuple(float(10.0 ** (e / 2)) for e in range(-8, 13))
# The rule of voxel_score on unit_scores (the rule of StLaurent2026): the median r over the counted voxels,
# normalized by their median ceiling; the mean over the participants.
VOXEL_RULE = {'unit_value': 'median', 'ceiling': 'median of the counted units',
              'normalization': 'sign(m) * m * m / C'}
STATED = {
    'responses': 'single-trial responses of the authors (OpenNeuro ds004192 1.0.7, derivatives/ICA-betas), every '
                 'voxel of the brain mask in the participant\'s own T1w space',
    'target': 'fit rows: the trial of each image shown once; test rows: per half of the 12 sessions (odd, even) the '
              'mean of the 6 trials of each test image; each voxel z-scored with the mean and standard deviation of its fit rows',
    'counted': f'in each half: a reliability in the other half strictly above {COUNTED_ABOVE:g} percent and a finite '
               'r; every brain-mask voxel is a row of unit_scores, counted or not',
    'value_method': 'per participant the mean of the values of the two halves of the sessions (fold_values), from one '
                    'fit; the median r and the ceiling it states are the means of theirs',
    'split': 'the authors\' split: 8,640 images shown once for the fit, 100 test images for the score; band weights '
             'and penalties on 5 inner folds of the fit rows grouped by concept',
    'ceiling_method': 'per half and voxel the reliability of the mean of its 6 trials of the test images, from the '
                      'variance across them (across_trial_variance); per half sign(m) * m ** 2 / C, m the median r '
                      'and C the median reliability over the counted voxels',
    'visual_degrees': 10,
    'limits': 'the test images are new images of concepts that are also in the fit (12 other images of each test '
              'concept), not new concepts; the r of one voxel on 100 images has a standard error of about 0.1; the '
              'target of a half is the mean of 6 trials, not of the 12 of the data',
}


def Hebart2023Things(participants=PARTICIPANTS, *, identifier: str, root=None) -> VoxelBenchmark:
    """Predict every brain-mask voxel of each participant from the model's ``cortex`` layers (module docstring).

    Args:
        participants: the participants scored.
        identifier: the registry key.
        root: the packaged folder (default: the local build, else the hosted files).
    """
    participants = tuple(dict.fromkeys(participants))
    banded_ridge_stated(ALPHAS)         # the fit needs himalaya: refused before any model pass
    sizes = lru_cache(maxsize=1)(partial(_sizes, participants, root))      # small files only, read once
    return VoxelBenchmark(
        identifier, region='cortex', participants=participants, bibtex=BIBTEX,
        stimuli=partial(load_stimulus_set, DATA, root=root), data=partial(_data, root=root),
        consume=lambda stimuli, parts: layer_products(len(stimuli), block=COLUMN_BLOCK, dtype=np.float32),
        layers_per_pass='memory', fit=_fit, value=_value, stated=_stated, units=_units, unit_rule=VOXEL_RULE,
        execution_plan={'n_targets': lambda: max(sizes()[0]), 'metric_feature_width': lambda: sizes()[1],
                        'data_bytes': lambda: _kept_bytes(*sizes()),
                        'data_peak_bytes': lambda: _kept_bytes(*sizes()) + _reading_bytes(*sizes())})


def _sizes(participants, root) -> tuple:
    """``([voxels of each participant], images, test images)``, from ``layout.json`` and ``stimuli.csv`` (no trial is
    read)."""
    voxels = [int(json.loads(things_fmri.packaged_file(f'{participant}/layout.json', root).read_text())['voxels'])
              for participant in participants]
    split = pd.read_csv(things_fmri.packaged_file('stimuli.csv', root))['split'].astype(str)
    return voxels, len(split), int((split == 'test').sum())


def _kept_bytes(voxels: list, images: int, test: int) -> int:
    """The arrays of a run for the memory plan: the target of every participant (images x voxels, and
    the test images again for the second half, float32); the
    products of 40 layers (images x images, float32) three times (kept, a participant's rows, the scaled kernels of a
    fit); the targets of one block and what himalaya allocates on the host (``banded_ridge_bytes``); the predictions
    of every voxel of one participant (float64). Limit: a model with more than 40 layers holds more."""
    block = min(VOXEL_BLOCK, max(voxels))
    return ((images + test) * sum(voxels) * 4 + 3 * 40 * images ** 2 * 4 + (images - test) * block * 4
            + banded_ridge_bytes(images - test, test, 40, len(ALPHAS), block, itemsize=4) + 8 * test * max(voxels))


def _reading_bytes(voxels: list, images: int, test: int) -> int:
    """The reading of one participant beside its target: two copies of one session of trials (its trials: the fit
    images and the 12 repeats of the test images over 12 sessions, counted in float64), the 12 trials of the test
    images (float32) with the copy of one half, and one block of voxels in float64 for the z-score."""
    trials = (images - test + REPEATS * test) // len(things_fmri.SESSIONS) + 1
    return 2 * trials * max(voxels) * 8 + (REPEATS + REPEATS // 2) * test * max(voxels) * 4 + images * min(COLUMN_BLOCK, max(voxels)) * 8


def _data(participant: str, stimuli, *, root) -> dict:
    """The target, the fit and test rows, the voxels and their ceilings of one participant (steps 1, 2, 4 and 5);
    one session is held at a time beside the target and the test trials. ``target`` has no test row (NaN): the test
    rows are ``half_targets`` (halves x test images x voxels)."""
    voxels = things_fmri.load_voxels(participant, root)
    ids = np.asarray(stimuli['stimulus_id']).astype(str)
    test = np.asarray(stimuli['split']).astype(str) == 'test'
    place = pd.Index(ids)
    target = np.zeros((len(ids), len(voxels)), dtype=np.float32)
    repeats = np.zeros((int(test.sum()), REPEATS, len(voxels)), dtype=np.float32)      # test images x sessions x voxels
    seen = np.zeros((len(ids), REPEATS), dtype=int)                                     # trials of each image
    finite = np.ones(len(voxels), dtype=bool)
    test_row = np.cumsum(test) - 1
    for number, session in enumerate(things_fmri.SESSIONS):
        trials = things_fmri.load_session(participant, session, root, voxels)
        rows = place.get_indexer(trials['stimulus_id'].values.astype(str))
        if (rows < 0).any():
            raise ValueError(f'{participant} {session}: a trial shows an image that is not in the stimulus set.')
        split = trials['split'].values.astype(str)
        if not np.array_equal(split == 'test', test[rows]):
            raise ValueError(f'{participant} {session}: a trial of a test image is a fit trial, or the reverse.')
        values = np.asarray(trials.values)
        finite &= np.isfinite(values).all(axis=0)
        for row, value in zip(rows, values):
            seen[row, number] += 1
            if test[row]:
                repeats[test_row[row], number] = value
            else:
                target[row] = value
        del trials, values
    bad = np.flatnonzero(np.where(test, (seen != 1).any(axis=1), seen.sum(axis=1) != 1))
    if len(bad):
        raise ValueError(f'{participant}: {len(bad)} images do not have their trials (one trial of a fit image, '
                         f'{REPEATS} of a test image, one in each session; for example {ids[bad[0]]}): nothing is '
                         'filled in.')
    repeats[:, :, ~finite] = 0                              # no reliability; their r and ceiling are NaN below
    halves = [repeats[:, first::2] for first in HALVES.values()]
    ceiling = xr.concat([across_trial_variance(half, trials_are='repetition') for half in halves], dim='fold',
                        coords='different', compat='equals', join='outer')
    ceiling[:, ~finite] = np.nan
    half_targets = np.stack([half.mean(axis=1) for half in halves])
    del repeats, halves
    fitted = finite.copy()
    for first in range(0, len(voxels), COLUMN_BLOCK):       # z-score with the fit rows, one block of voxels at a time
        block = target[:, first:first + COLUMN_BLOCK].astype(np.float64)
        with np.errstate(invalid='ignore', over='ignore'):
            mean, spread = block[~test].mean(axis=0), block[~test].std(axis=0)
            usable = fitted[first:first + COLUMN_BLOCK] & np.isfinite(spread) & (spread > 0)
            block = np.where(usable, (block - mean) / np.where(usable, spread, 1), 0)
        fitted[first:first + COLUMN_BLOCK] = usable
        target[:, first:first + COLUMN_BLOCK] = block
        with np.errstate(invalid='ignore'):
            scaled = (half_targets[:, :, first:first + COLUMN_BLOCK] - mean) / np.where(usable, spread, 1)
        half_targets[:, :, first:first + COLUMN_BLOCK] = np.where(usable, scaled, 0)
        del block, scaled
    target[test] = np.nan                                   # no fit and no r reads a test row here
    selected = 100 * np.asarray(ceiling)[::-1] > COUNTED_ABOVE          # for each half, by the other half
    facts = {'n_voxels': int(len(voxels)), 'n_voxels_above_limit': selected.sum(axis=1).tolist(),
             'n_voxels_not_fitted': int((~fitted).sum()), 'n_images_fitted': int((~test).sum()),
             'n_images_scored': int(test.sum())}
    if not (selected & fitted).any(axis=1).all():
        return {'facts': facts, 'excluded': f'in a half of the sessions no fitted voxel has a reliability above '
                                            f'{COUNTED_ABOVE:g} percent in the other half'}
    return {'facts': facts, 'stimulus_id': ids, 'test': test, 'target': target, 'half_targets': half_targets,
            'fitted': fitted, 'concept': np.asarray(stimuli['concept']).astype(str), 'selected': selected,
            'ceiling': ceiling, 'voxel_id': voxels['voxel_id'].to_numpy(dtype=np.int64),
            'region': voxels['region'].to_numpy().astype(str)}


def _fit(products, layers, part) -> tuple:
    """Held-out r per half and voxel (NaN for a voxel not fitted): ``banded_ridge`` on the products of each layer, the fitted
    voxels in blocks of ``VOXEL_BLOCK``, the inner folds by concept (step 3); what the search chose, over the voxels."""
    train, test = ~part['test'], part['test']
    fitted = np.flatnonzero(part['fitted'])
    held = np.full((int(test.sum()), len(part['fitted'])), np.nan)
    chosen, counts = [], []
    for first in range(0, len(fitted), VOXEL_BLOCK):
        block = fitted[first:first + VOXEL_BLOCK]
        targets = np.ascontiguousarray(part['target'][np.ix_(np.flatnonzero(train), block)])
        held[:, block], of_block = banded_ridge(products, targets, train, test, alphas=ALPHAS,
                                                groups=part['concept'][train])
        del targets
        chosen.append(of_block)
        counts.append(len(block))
    if not np.isfinite(held[:, fitted]).all():
        raise ValueError('the fit gave a prediction that is not a number: the response of the subject or the fit is '
                         'not usable.')
    r = np.full((len(HALVES), len(part['fitted'])), np.nan)
    for half, target in enumerate(part['half_targets']):                # one prediction against the target of each half
        r[half, fitted] = held_out_r(target[:, fitted], held[:, fitted])
    share = np.asarray(counts) / sum(counts)
    names = np.asarray(layers).astype(str).tolist()
    weights = dict(zip(names, np.average([of_block['band_weights'] for of_block in chosen], axis=0, weights=share)))
    return r, {**{end: float(np.dot(share, [of_block[end] for of_block in chosen]))
                  for end in ('penalty_at_lowest', 'penalty_at_highest')},
               'band_weights': {layer: float(weights[layer]) for layer in part['response_layers']},
               'voxel_blocks': len(chosen)}


def counted(r, part) -> np.ndarray:
    """The voxels that count in each half (step 5): a reliability in the other half strictly above ``COUNTED_ABOVE``
    and a finite r."""
    return part['selected'] & np.isfinite(r)


def _value(benchmark, r, part) -> tuple:
    """The mean over the two halves of sign(m) m^2 / C over the counted voxels (step 6), as ``region_score`` makes it
    from the table."""
    of_halves = [voxel_score(benchmark, of_half[rows], ceiling[rows])
                 for of_half, ceiling, rows in zip(r, part['ceiling'], counted(r, part))]
    mean = lambda name: float(np.mean([float(score.attrs[name]) for score in of_halves]))
    values, ceiling = [float(score) for score in of_halves], mean('ceiling')
    part['unit'] = of_halves[0].attrs['unit']
    part['median_of_voxel_values'] = mean('median_of_voxel_values')
    return float(np.mean(values)), mean('raw'), of_halves[0].attrs['ceiling'].copy(data=ceiling), {
        'median_ceiling': ceiling, 'fold_values': values,
        'n_voxels_scored': [score.attrs['n_voxels_scored'] for score in of_halves],
        'median_of_voxel_values': part['median_of_voxel_values']}


def _units(r, part) -> dict:
    """Every brain-mask voxel of the participant: its r, its ceiling (float64, as ``voxel_score`` takes its median)
    and whether it counts in each half, its ``voxel_id`` and region label."""
    return dict(r=r, ceiling=np.asarray(part['ceiling']), counted=counted(r, part), fold=tuple(HALVES), space='native-T1w', index=part['voxel_id'],
                region=part['region'])


def _stated(layers, fitted) -> dict:
    parts = [part for part, _ in fitted.values()]
    return dict(ceiling_aggregation='mean over participants and halves of the median over the counted voxels',
                unit='mean over participants of the participant values; each participant: the mean over two halves of the sessions of ' + parts[0]['unit'],
                median_of_voxel_values=float(np.mean([part['median_of_voxel_values'] for part in parts])),
                bands=layers, **banded_ridge_stated(ALPHAS), **STATED,
                fit='a banded ridge (himalaya, random search): one band per layer, each layer centred and scaled to '
                    'the same total variance on the fit rows, no reduction (the kernel of each layer); the band '
                    f'weights and the penalty chosen per voxel on 5 inner folds of the fit rows by concept; the voxels '
                    f'in blocks of {VOXEL_BLOCK}')

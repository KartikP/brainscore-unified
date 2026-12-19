"""THINGS-fMRI whole-brain benchmark (Hebart et al. 2023, eLife 12:e82580).

Three participants saw 8,740 THINGS images (720 concepts) in 12 fMRI sessions, at 10 degrees of visual angle: 8,640
images once (the first 12 exemplars of each concept) and 100 other images once in each session. The data are the
authors' single-trial responses (ICA-betas) of every voxel of each participant's brain mask, in its own T1w space,
packaged locally with ``package_data('hebart2023-things-fmri', part='sub-01')``.

``Hebart2023-fMRI-things-cortex`` asks ``neural:cortex`` on ``vision:image``. For each participant:

1. Rows: the 8,640 images shown once are the fit rows (one trial each), the 100 test images the scored rows (the mean
   of their 12 trials, one in each session). No test image is a fit row.
2. Target: every voxel of the brain mask. Each voxel is z-scored with the mean and standard deviation of its fit rows;
   the test rows are scaled with the same numbers. A voxel with a value that is not a number in its trials, or
   constant over the fit rows, is not fitted: its r is NaN and it does not count.
3. Fit: the banded ridge of the whole-brain benchmarks (``brainscore.metrics.encoding.banded_ridge``, the himalaya
   package, random search): one band for each layer that the model names for ``cortex``, each band the
   image-by-image product of its layer (``layer_products``, in float32), the band weights and the penalty chosen per
   voxel on 5 inner folds of the fit rows grouped by concept (100 draws, seed 0). The voxels are fitted in blocks of
   ``VOXEL_BLOCK`` (131,072, in ``voxel_id`` order), one search for each block; a block bounds the memory of the
   targets on the GPU and on the host. The value is defined with this block size: in float32 another block size
   rounds differently, so the r of a voxel can differ in its last digits (the choice of penalty and band weights was
   the same in the tests). Pearson r per voxel on the 100 test images.
4. Counted: a voxel counts when its released ``nc_testset`` (the noise ceiling of the test set, 12 repeats, in
   percent) is strictly above ``COUNTED_ABOVE`` (10, the limit and the comparison of the study of Gokce, Tang and
   Schrimpf) and its r is finite. Its ceiling (a reliability, a share of variance) is ``nc_testset / 100``.
5. Value: sign(m) m^2 / C, m the median r and C the median ceiling over the counted voxels (``voxel_score``).

The benchmark value is the mean over the participants. Every brain-mask voxel of each participant is a row of
``unit_scores`` (``r``, ``ceiling``, ``counted``, ``space`` ``native-T1w``, ``index`` = the authors' ``voxel_id``,
``region``: the first label of the design's order, else ``other``); ``region_score(score, mask)`` gives the value of
any other mask (a region, a stricter limit on ``ceiling``) from the same table, with no new run.
``study_comparison(score)`` gives the number of the study from the table: a labelled comparison, not the score.
"""
import json
from functools import lru_cache, partial

import numpy as np
import pandas as pd

from brainscore import load_stimulus_set
from brainscore.benchmarks import VoxelBenchmark, voxel_score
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
COUNTED_ABOVE = 10.0        # percent of released nc_testset, strictly above: the one rule of the voxels that count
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
    'target': 'fit rows: the trial of each image shown once; test rows: the mean of the 12 trials of each test image; '
              'each voxel z-scored with the mean and standard deviation of its fit rows',
    'counted': f'released nc_testset strictly above {COUNTED_ABOVE:g} percent and a finite r; every brain-mask voxel '
               'is a row of unit_scores, counted or not',
    'split': 'the authors\' split: 8,640 images shown once for the fit, 100 test images for the score; band weights '
             'and penalties on 5 inner folds of the fit rows grouped by concept',
    'ceiling_method': 'per voxel reliability nc_testset / 100, the released noise ceiling of the test set (12 '
                      'repeats; Hebart et al. 2023, Methods); per participant sign(m) * m ** 2 / C, m the median r '
                      'and C the median reliability over the counted voxels',
    'visual_degrees': 10,
    'limits': 'the test images are new images of concepts that are also in the fit (12 other images of each test '
              'concept), not new concepts; the r of one voxel on 100 images has a standard error of about 0.1; the '
              'limit of the counted voxels reads the test responses (the released noise ceiling), never a model',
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
        identifier, region='cortex', participants=participants, bibtex=BIBTEX, measures_ceiling=True,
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
    """The arrays of a run for the memory plan: the target of every participant (images x voxels, float32); the
    products of 40 layers (images x images, float32) three times (kept, a participant's rows, the scaled kernels of a
    fit); the targets of one block and what himalaya allocates on the host (``banded_ridge_bytes``); the predictions
    of every voxel of one participant (float64). Limit: a model with more than 40 layers holds more."""
    block = min(VOXEL_BLOCK, max(voxels))
    return (images * sum(voxels) * 4 + 3 * 40 * images ** 2 * 4 + (images - test) * block * 4
            + banded_ridge_bytes(images - test, test, 40, len(ALPHAS), block, itemsize=4) + 8 * test * max(voxels))


def _reading_bytes(voxels: list, images: int, test: int) -> int:
    """The reading of one participant beside its target: two copies of one session of trials (its trials: the fit
    images and the 12 repeats of the test images over 12 sessions, counted in float64) and one block of voxels in
    float64 for the z-score."""
    trials = (images - test + REPEATS * test) // len(things_fmri.SESSIONS) + 1
    return 2 * trials * max(voxels) * 8 + images * min(COLUMN_BLOCK, max(voxels)) * 8


def _data(participant: str, stimuli, *, root) -> dict:
    """The target, the fit and test rows, the voxels and their ceilings of one participant (steps 1, 2 and 4); one
    session is held at a time beside the target."""
    voxels = things_fmri.load_voxels(participant, root)
    ids = np.asarray(stimuli['stimulus_id']).astype(str)
    test = np.asarray(stimuli['split']).astype(str) == 'test'
    place = pd.Index(ids)
    target = np.zeros((len(ids), len(voxels)), dtype=np.float32)
    test_sum = np.zeros((int(test.sum()), len(voxels)))
    seen, repeats = np.zeros(len(ids), dtype=int), np.zeros(len(ids), dtype=int)
    finite = np.ones(len(voxels), dtype=bool)
    test_row = np.cumsum(test) - 1
    for session in things_fmri.SESSIONS:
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
            if test[row]:
                test_sum[test_row[row]] += value
                repeats[row] += 1
            else:
                target[row] = value
                seen[row] += 1
        del trials, values
    if (seen[~test] != 1).any() or (repeats[test] != REPEATS).any():
        bad = np.flatnonzero(np.where(test, repeats != REPEATS, seen != 1))
        raise ValueError(f'{participant}: {len(bad)} images do not have their trials (one trial of a fit image, '
                         f'{REPEATS} of a test image; for example {ids[bad[0]]}): nothing is filled in.')
    target[test] = test_sum / REPEATS                       # the mean of the 12 repeats of each test image
    del test_sum
    fitted = finite.copy()
    for first in range(0, len(voxels), COLUMN_BLOCK):       # z-score with the fit rows, one block of voxels at a time
        block = target[:, first:first + COLUMN_BLOCK].astype(np.float64)
        with np.errstate(invalid='ignore', over='ignore'):
            mean, spread = block[~test].mean(axis=0), block[~test].std(axis=0)
            usable = fitted[first:first + COLUMN_BLOCK] & np.isfinite(spread) & (spread > 0)
            block = np.where(usable, (block - mean) / np.where(usable, spread, 1), 0)
        fitted[first:first + COLUMN_BLOCK] = usable
        target[:, first:first + COLUMN_BLOCK] = block
        del block
    nc = voxels['nc_testset'].to_numpy(dtype=float)
    above = nc > COUNTED_ABOVE
    facts = {'n_voxels': int(len(voxels)), 'n_voxels_above_limit': int(above.sum()),
             'n_voxels_not_fitted': int((~fitted).sum()), 'n_images_fitted': int((~test).sum()),
             'n_images_scored': int(test.sum())}
    if not (above & fitted).any():
        return {'facts': facts, 'excluded': f'no fitted voxel with nc_testset above {COUNTED_ABOVE:g} percent'}
    return {'facts': facts, 'stimulus_id': ids, 'test': test, 'target': target, 'fitted': fitted,
            'concept': np.asarray(stimuli['concept']).astype(str), 'nc_testset': nc, 'ceiling': nc / 100,
            'voxel_id': voxels['voxel_id'].to_numpy(dtype=np.int64), 'region': voxels['region'].to_numpy().astype(str)}


def _fit(products, layers, part) -> tuple:
    """Held-out r per voxel (NaN for a voxel not fitted): ``banded_ridge`` on the products of each layer, the fitted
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
    r = np.full(len(part['fitted']), np.nan)
    r[fitted] = held_out_r(part['target'][test][:, fitted], held[:, fitted])
    share = np.asarray(counts) / sum(counts)
    names = np.asarray(layers).astype(str).tolist()
    weights = dict(zip(names, np.average([of_block['band_weights'] for of_block in chosen], axis=0, weights=share)))
    return r, {**{end: float(np.dot(share, [of_block[end] for of_block in chosen]))
                  for end in ('penalty_at_lowest', 'penalty_at_highest')},
               'band_weights': {layer: float(weights[layer]) for layer in part['response_layers']},
               'voxel_blocks': len(chosen)}


def counted(r, part) -> np.ndarray:
    """The voxels that count (step 4): released ``nc_testset`` strictly above ``COUNTED_ABOVE`` and a finite r."""
    return (part['nc_testset'] > COUNTED_ABOVE) & np.isfinite(r)


def _value(benchmark, r, part) -> tuple:
    """sign(m) m^2 / C over the counted voxels (step 5), as ``region_score`` makes it from the table."""
    rows = counted(r, part)
    score = voxel_score(benchmark, r[rows], part['ceiling'][rows])
    ceiling = float(score.attrs['ceiling'])
    part['unit'] = score.attrs['unit']
    part['median_of_voxel_values'] = score.attrs['median_of_voxel_values']
    return float(score), float(score.attrs['raw']), ceiling, {
        'median_ceiling': ceiling, 'n_voxels_scored': score.attrs['n_voxels_scored'],
        'median_of_voxel_values': part['median_of_voxel_values']}


def _units(r, part) -> dict:
    """Every brain-mask voxel of the participant: its r, its ceiling (float64, as ``voxel_score`` takes its median),
    whether it counts, its ``voxel_id`` and region label."""
    return dict(r=r, ceiling=part['ceiling'], counted=counted(r, part), space='native-T1w', index=part['voxel_id'],
                region=part['region'])


def _stated(layers, fitted) -> dict:
    parts = [part for part, _ in fitted.values()]
    return dict(ceiling_aggregation='mean over participants of the median over the counted voxels',
                unit='mean over participants of the participant values; each participant: ' + parts[0]['unit'],
                median_of_voxel_values=float(np.mean([part['median_of_voxel_values'] for part in parts])),
                bands=layers, **banded_ridge_stated(ALPHAS), **STATED,
                fit='a banded ridge (himalaya, random search): one band per layer, each layer centred and scaled to '
                    'the same total variance on the fit rows, no reduction (the kernel of each layer); the band '
                    f'weights and the penalty chosen per voxel on 5 inner folds of the fit rows by concept; the voxels '
                    f'in blocks of {VOXEL_BLOCK}')


def study_comparison(score, mask=None) -> float:
    """The number of the study of Gokce, Tang and Schrimpf (arXiv 2611.36740, its whole-brain rows), from the score's
    table: for each participant the mean over its counted voxels of r / sqrt(ceiling), then the mean over the
    participants. A labelled comparison, not the score: the study takes one penalty per participant (leave-one-out)
    and adds 1e-6 to the ceiling before the square root (a change below 5e-6 of a value at a ceiling above 0.1).
    ``mask``: None, a boolean array of the rows, or a mapping of a coordinate to a value or a list of values (as
    ``region_score``)."""
    table = score.attrs['unit_scores']
    selected = np.ones(table.sizes['unit'], dtype=bool)
    if isinstance(mask, dict):
        for name, wanted in mask.items():
            selected &= np.isin(table[name].values, [wanted] if isinstance(wanted, str) else list(wanted))
    elif mask is not None:
        selected = np.asarray(mask, dtype=bool)
    participants = table['participant'].values
    r, ceiling, rows = (table[name].values[0] for name in ('r', 'ceiling', 'counted'))
    values = []
    for participant in dict.fromkeys(participants[selected].tolist()):
        own = selected & rows & (participants == participant)
        if not own.any():
            raise ValueError(f'{participant}: of the selected voxels none counts')
        values.append(float(np.mean(r[own] / np.sqrt(ceiling[own]))))
    if not values:
        raise ValueError('the mask selects no voxel of the table')
    return float(np.mean(values))

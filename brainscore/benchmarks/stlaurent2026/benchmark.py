"""CNeuroMod-THINGS fMRI benchmarks (St-Laurent et al. 2026, Scientific Data 13:141).

Each participant saw 4320 THINGS images (720 categories, 6 exemplars each), each image three
times, in 36 sessions of a continuous recognition task; the images spanned 10 degrees of visual
angle. The data are the GLMsingle trial responses (FITHRF_GLMDENOISE_RR, z-scored per voxel),
packaged locally with ``package_data('cneuromod-things')``.

One benchmark per region, the participants pooled: ``StLaurent2026-fMRI-things-<region>`` asks
``neural:<region>`` on ``vision:image``. The region's voxels come from the participant's own masks
(pRF: V1, V2, V3, hV4 as ``V4``; fLoc localizer: FFA, OFA, pSTS, PPA, OPA, MPA, EBA), measured
in other scans than THINGS. Participants sub-01, 02 and 03 (sub-04 is restricted; sub-06 has no
own masks).

The cortex form, ``StLaurent2026-fMRI-things-cortex``, asks ``neural:cortex``: the target is the
cortical voxels of the participant's fMRIPrep segmentation (``aparcaseg``, native space), for
sub-01, 02, 03 and 06. The model's ``cortex`` selector names its layers; each layer is one band (Contract Rule
5.1a). The fit is the banded ridge of the whole-brain benchmarks (``brainscore.metrics.encoding.banded_ridge``,
the himalaya package, random search; owner, 2026-12-08): each layer scaled to the same total variance on the
training images, no layer reduced (each band is the image-by-image product of its layer, ``layer_products``), the
band weights and the penalty chosen per voxel on 5 inner folds of the training categories (100 draws of band
weights, the first one equal weights; seed 0). No scale is applied to the units. The response is asked in parts of
layers (``layers_per_pass='memory'``: as many layers per pass as the host memory holds); the products of each layer
are kept as it comes and the layer is dropped, so the run holds one part of the response, not all of it, with the
values of the whole response. The other steps are those of the region form.
Limit: each layer is multiplied in float64, about 16 bytes per value of the layer's rows; a model whose widest
layer needs more than the host memory at 4320 images is refused by the memory check.

For each participant:

1. Images: those with three answered trials (the ``viewing`` coordinate), as the paper's noise
   ceiling counts them. Split by category, one fixed list (``test_categories.txt``: 144 of the
   720 categories, 20 percent, drawn once): no test category is in the fit.
2. Target: per image and voxel, the mean of the three answered viewings; each viewing z-scored
   per voxel with the mean and standard deviation over the training images.
3. Voxels: inside the mask, those whose three viewings have a reliability (``across_trial_variance``, on the
   viewings as step 2 scales them) of at least 10 percent on the training images. A participant with fewer than 50 such voxels in the region does not
   count there; the score states it.
4. Fit: the model's features for the region (one ``participate`` session over every image),
   ridge with an intercept in the dual form (``NormalEquations``), the penalty chosen on held-out
   training categories (5 folds), one fit on the training images; Pearson r per voxel on the test
   images.
5. Score: sign(m) m^2 / C, m the median r and C the median reliability over the
   selected voxels, the reliability of each voxel from its three viewings of the test images (``voxel_score``, the one unit of a
   normalized voxel score).

The benchmark value is the mean over the participants that count; each participant's value,
raw median r, median reliability and counts are on the score. The score's ``raw``, ``ceiling`` and
``median_of_voxel_values`` are the means over those participants of their median r, median reliability
and median of the voxel values, so the value is not ``sign(raw) raw^2 / ceiling`` in general.
"""
from functools import lru_cache, partial
from pathlib import Path

import numpy as np
import pandas as pd

from brainscore import load_dataset, load_stimulus_set
from brainscore.benchmarks import VoxelBenchmark, across_trial_variance, voxel_score
from brainscore.metrics.encoding import (
    NormalEquations, banded_ridge, banded_ridge_bytes, banded_ridge_stated, cross_validated_r, grid_search,
    group_kfold, held_out_r, layer_products, ridge)

BIBTEX = """@article{stlaurent2026things,
  title={CNeuroMod-THINGS, a densely-sampled fMRI dataset for visual neuroscience},
  author={St-Laurent, Marie and Pinsard, Basile and Contier, Oliver and DuPre, Elizabeth and
          Seeliger, Katja and Borghesani, Valentina and Boyle, Julie A. and Bellec, Lune and
          Hebart, Martin N.},
  journal={Scientific Data},
  volume={13},
  pages={141},
  year={2026},
}"""

DATA = 'cneuromod-things'
REGION_PARTICIPANTS = ('sub-01', 'sub-02', 'sub-03')
TEST_CATEGORIES = frozenset((Path(__file__).parent / 'test_categories.txt').read_text().split())
PACKAGED_REGION = {'V4': 'hV4'}     # the request names the macaque area; the mask is its human homolog
VIEWINGS = 3
NC_THRESHOLD = 10.0                 # percent of variance, on the training images
MIN_VOXELS = 50
ALPHA_GRID = tuple(float(10.0 ** e) for e in range(-2, 9))
# The penalties of the cortex fit, for kernels of total variance 1 and z-scored targets: the region grid on the
# bands of the release (100 components of variance 1 each, summed over the layers) is 10^-5 to 10^5 on this scale;
# 10^-4 to 10^6 in half decades covers it and the larger penalties of 3,456 training images.
CORTEX_ALPHAS = tuple(float(10.0 ** (e / 2)) for e in range(-8, 13))
STATED = {
    'responses': 'GLMsingle FITHRF_GLMDENOISE_RR trial responses, z-scored per voxel (things.glmsingle)',
    'target': 'mean of the three answered viewings of each image; each viewing z-scored per voxel with the mean '
              'and standard deviation over the training images',
    'voxel_selection': f'reliability of the three viewings (across_trial_variance) on the training images at least '
                       f'{NC_THRESHOLD:g} percent; a participant with fewer than {MIN_VOXELS} such voxels does not count',
    'split': f'by category: {len(TEST_CATEGORIES)} test categories (test_categories.txt), the other categories '
             'for the fit; penalty on held-out training categories (5 folds)',
    'ceiling_method': 'per voxel the reliability of the mean of the three viewings on the test images, from the '
                      'variance across the viewings (across_trial_variance); per participant sign(m) * m ** 2 / C, m the median r and '
                      'C the median reliability over the same voxels',
    'visual_degrees': 10,
}


def category(stimulus_ids) -> np.ndarray:
    """The THINGS category of each image: the file stem without its exemplar (``aardvark_01b`` -> ``aardvark``)."""
    return np.array([str(stimulus_id).rsplit('_', 1)[0] for stimulus_id in stimulus_ids])


def StLaurent2026Things(region: str, participants=REGION_PARTICIPANTS, *, identifier: str,
                        root=None) -> VoxelBenchmark:
    """Predict the trial responses of one region to THINGS images (module docstring).

    Args:
        region: the requested region (``neural:<region>``); ``cortex`` is the cortex form (a banded ridge).
        participants: the participants scored.
        identifier: the registry key.
        root: the packaged folder (default: the place ``package_data`` writes).
    """
    cortex = region == 'cortex'
    participants = tuple(dict.fromkeys(participants))       # each once, as the class reads them
    # The cortex form multiplies one layer at a time in float64: 16 bytes per value of its rows (the layer and the
    # copy of the rows of its centring). The fit sees at most one column per image per band.
    # Limit: the memory plan counts the products for 40 layers (images x images x 8 bytes each, four copies: kept, a
    # participant's rows, its images on both sides, the scaled kernels of the fit); a model with more layers holds more
    # than the plan counts. Limit: the memory check judges host memory; the GPU memory of the fit (the kernels in
    # float32, with a CUDA device) is not checked.
    # The data, from the sizes of the cortex trials (_cortex_sizes): the target of the fit is at most the cortex
    # voxels of a participant; each kept participant holds at most half of its trial values (trials x voxels x 4
    # bytes; 0.37 measured on a test); the reading of one participant peaks at 5 times its trial values (4.8 measured
    # on a test), with the kept participants.
    # A region form: the target of a participant's fit is at most the voxels of its mask (_region_voxels).
    parts = {'execution_plan': {'n_targets': partial(_region_voxels, participants, region, root)}}
    if cortex:
        banded_ridge_stated(CORTEX_ALPHAS)  # the fit needs himalaya: refused before any model pass
        sizes = lru_cache(maxsize=1)(partial(_cortex_sizes, participants, root))     # read once
        kept = lambda: sum(trials * voxels * 4 for trials, voxels in sizes()[0]) // 2
        parts = dict(consume=lambda stimuli, parts: layer_products(len(stimuli)), layers_per_pass='memory',
                     execution_plan={
                         'n_targets': lambda: max(v for _, v in sizes()[0]),
                         'metric_feature_width': lambda: sizes()[1], 'part_copy_bytes': 16,
                         # with the arrays himalaya allocates itself on the host (a fifth of the images are the
                         # test images of a category split)
                         'data_bytes': lambda: kept() + 4 * 40 * sizes()[1] ** 2 * 8 + banded_ridge_bytes(
                             sizes()[1] - sizes()[1] // 5, sizes()[1] // 5 + 1, 40, len(CORTEX_ALPHAS),
                             max(v for _, v in sizes()[0])),
                         'data_peak_bytes': lambda: kept() + 5 * max(t * v * 4 for t, v in sizes()[0])})
    return VoxelBenchmark(
        identifier, region=region, participants=participants, bibtex=BIBTEX,
        stimuli=partial(load_stimulus_set, DATA, root=root),
        data=partial(_data, region=region, root=root, participants=participants),
        fit=_cortex_fit if cortex else _ridge, value=_normalized,
        stated=_stated_banded if cortex else partial(_stated, region=region), units=_units,
        unit_rule=VOXEL_RULE, **parts)


# The rule of voxel_score on unit_scores: the median r over the voxels that count, normalized by their median
# reliability; the mean over the participants.
VOXEL_RULE = {'unit_value': 'median', 'ceiling': 'median of the counted units',
              'normalization': 'sign(m) * m * m / C'}


def _units(r, part) -> dict:
    """The rows of a participant in ``unit_scores``: each selected voxel (step 3) in the participant's own T1w grid
    (``index``: its column of the GLMsingle grid, ``voxel`` of the data), its r, its reliability on the test images
    and whether it counts, as ``voxel_score`` reads them: the reliability in float64 (its median is taken in float64);
    a voxel counts with a finite r and a finite reliability above 0."""
    ceiling = np.asarray(part['ceiling'], dtype=float)
    return dict(r=r, ceiling=ceiling, counted=np.isfinite(r) & np.isfinite(ceiling) & (ceiling > 0), space='native-T1w',
                index=part['voxel'], region=part['voxel_region'])


def _data(participant: str, stimuli, *, region: str, root, participants) -> dict:
    """The images, target, selected voxels and ceilings of one participant (steps 1-3); ``rows``: the place of each of
    its images in ``stimuli`` (the cortex form takes its images from the products of every image)."""
    trials = load_dataset(DATA, participant, PACKAGED_REGION.get(region, region), root=root)
    image = trials['stimulus_id'].values.astype(str)
    viewing = trials['viewing'].values
    labels, counts = np.unique(image[viewing > 0], return_counts=True)
    images = labels[counts == VIEWINGS]                                   # sorted
    test = np.isin(category(images), list(TEST_CATEGORIES))
    order = np.lexsort((viewing, image))
    order = order[(viewing[order] > 0) & np.isin(image[order], images)]                # each image's viewings in turn
    cube = trials.values[order].reshape(len(images), VIEWINGS, -1)                     # images x viewings x voxels
    with np.errstate(divide='ignore', invalid='ignore'):
        mean, spread = cube[~test].mean(axis=0), cube[~test].std(axis=0)
        cube -= mean
        cube /= spread
    usable = np.isfinite(cube).all(axis=(0, 1))       # not: a voxel without a value, or constant on the training images
    reliability = np.zeros(cube.shape[2])
    reliability[usable] = across_trial_variance(cube[np.ix_(~test, np.ones(VIEWINGS, bool), usable)],
                                                  trials_are='repetition')
    selected = 100 * reliability >= NC_THRESHOLD
    facts = {'atlas': str(trials['atlas'].values[0]), 'n_voxels_in_mask': int(cube.shape[2]),
             'n_voxels_selected': int(selected.sum()), 'n_images': int(len(images)),
             'n_images_fitted': int((~test).sum()), 'n_images_scored': int(test.sum())}
    if selected.sum() < MIN_VOXELS:
        return {'facts': facts, 'excluded': f'fewer than {MIN_VOXELS} voxels with a reliability of at least '
                                            f'{NC_THRESHOLD:g} percent on the training images'}
    cube = cube[:, :, selected]
    ceiling = across_trial_variance(cube[test], trials_are='repetition')
    rows = None if stimuli is None else pd.Index(np.asarray(stimuli['stimulus_id']).astype(str)).get_indexer(images)
    if rows is not None and (rows < 0).any():
        raise ValueError(f'{participant}: the stimulus set has no row for an image of the participant.')
    return {'facts': facts, 'stimulus_id': images, 'test': test, 'target': cube.mean(axis=1), 'ceiling': ceiling,
            'rows': rows, 'voxel': trials['voxel'].values[selected], 'voxel_region': trials['region'].values[selected]}


def _cortex_sizes(participants, root) -> tuple:
    """``([(trials, cortex voxels) of each participant], images)`` for the memory plan: each participant's cortex
    trials are read once and only their sizes and image names are kept (the run reads them again)."""
    sizes, images = [], set()
    for participant in participants:
        trials = load_dataset(DATA, participant, 'cortex', root=root)
        sizes.append((trials.sizes['presentation'], trials.sizes['neuroid']))
        images.update(trials['stimulus_id'].values.astype(str))
        del trials
    return sizes, len(images)


def _region_voxels(participants, region, root) -> int:
    """The most voxels of ``region`` in one participant, for the memory plan: each participant's region trials are
    read once, one at a time, and only their voxel count is kept (the run reads them again). The region part of the
    files only; no other part has a reader of its sizes alone."""
    most = 0
    for participant in participants:
        trials = load_dataset(DATA, participant, PACKAGED_REGION.get(region, region), root=root)
        most = max(most, trials.sizes['neuroid'])
        del trials
    return most


def _ridge(features, layers, part) -> tuple:
    """Held-out r per selected voxel: one fit on the training images, r on the test images (step 4)."""
    fit = ridge(grid_search([(alpha,) for alpha in ALPHA_GRID], partial(group_kfold, n_splits=5)),
                NormalEquations(shape_aware=True))
    groups = category(part['stimulus_id'])
    return cross_validated_r(features, part['target'], [(~part['test'], part['test'])], fit, groups=groups)[0], {}


def _cortex_fit(products, layers, part) -> tuple:
    """The cortex form: ``banded_ridge`` on the products of each layer (``layer_products``) over this participant's
    images, the inner folds by category; the held-out r per voxel, and what the search chose (``banded_ridge``)."""
    own = np.take(products, part['rows'], axis=2)            # the rows are this participant's already
    train, test = ~part['test'], part['test']
    held, chosen = banded_ridge(own, part['target'][train], train, test, alphas=CORTEX_ALPHAS,
                                groups=category(part['stimulus_id'])[train])
    weights = dict(zip(np.asarray(layers).astype(str).tolist(), chosen['band_weights']))
    return held_out_r(part['target'][test], held), {      # the weights in the order of the model's layers
        **chosen, 'band_weights': {layer: weights[layer] for layer in part['response_layers']}}


def _normalized(benchmark, r, part) -> tuple:
    """sign(m) m^2 / C of the participant (step 5, ``voxel_score``). The unit and the median of the voxel
    values are kept on ``part`` for ``_stated``."""
    score = voxel_score(benchmark, r, part['ceiling'])
    ceiling = score.attrs['ceiling']
    part['unit'] = score.attrs['unit']
    part['median_of_voxel_values'] = score.attrs['median_of_voxel_values']
    return float(score), float(score.attrs['raw']), ceiling, {
        'median_ceiling': float(ceiling), 'n_voxels_scored': score.attrs['n_voxels_scored'],
        'median_of_voxel_values': part['median_of_voxel_values']}


def _stated(layers, fitted, *, region: str) -> dict:
    """The attributes beside the common ones. ``unit``, ``ceiling_aggregation`` and
    ``median_of_voxel_values`` state how the benchmark value is made: a mean over participants."""
    parts = [part for part, _ in fitted.values()]
    note = {'region_note': f'{region} = {PACKAGED_REGION[region]}, the human homolog (pRF mask)'} \
        if region in PACKAGED_REGION else {}
    return dict(
        ceiling_aggregation='mean over participants of the median over voxels',
        unit='mean over participants of the participant values; each participant: ' + parts[0]['unit'],
        median_of_voxel_values=float(np.mean([part['median_of_voxel_values'] for part in parts])),
        **STATED, **note)


def _stated_banded(layers, fitted) -> dict:
    return dict(_stated(layers, fitted, region='cortex'), bands=layers, **banded_ridge_stated(CORTEX_ALPHAS),
                split=STATED['split'].replace('penalty on held-out training categories',
                                              'band weights and penalties on held-out training categories'),
                fit='a banded ridge (himalaya, random search): one band per layer, each layer centred and scaled to '
                    'the same total variance on the training images, no reduction (the kernel of each layer); the '
                    'band weights and the penalty chosen per voxel on 5 inner folds of the training categories')

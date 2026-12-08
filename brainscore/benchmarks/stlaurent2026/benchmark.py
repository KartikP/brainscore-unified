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
sub-01, 02, 03 and 06. The model's ``cortex`` selector names its layers; each layer is one band,
reduced to at most 100 components on the training images (``prepare_bands`` of the encoding metric), one
band for every layer the model names; a banded ridge (one penalty per band, one penalty tuple for all voxels,
chosen on one held-out fold of training categories from a random search of the grid). The response is asked
in parts of layers (``layers_per_pass='memory'``: as many layers per pass as the host memory holds); each layer
is reduced for every participant as it comes and then dropped, so the run holds one part of the response, not
all of it, with the values of the whole response. The other steps are those of the region form.
Limit: each layer is reduced for one participant at a time in float64, about 25 bytes per value of the layer's
rows; a model whose widest layer needs more than the host memory at 4320 images is refused by the memory check (on
62 GB, a layer of more than about 330,000 units, for example the first blocks of resnext101_32x48d_wsl).

For each participant:

1. Images: those with three answered trials (the ``viewing`` coordinate), as the paper's noise
   ceiling counts them. Split by category, one fixed list (``test_categories.txt``: 144 of the
   720 categories, 20 percent, drawn once): no test category is in the fit.
2. Target: per image and voxel, the mean of the three answered viewings; each viewing z-scored
   per voxel with the mean and standard deviation over the training images.
3. Voxels: inside the mask, those with a noise ceiling (``noise_ceiling``) of at least 10 percent
   on the training images. A participant with fewer than 50 such voxels in the region does not
   count there; the score states it.
4. Fit: the model's features for the region (one ``participate`` session over every image),
   ridge with an intercept in the dual form (``NormalEquations``), the penalty chosen on held-out
   training categories (5 folds), one fit on the training images; Pearson r per voxel on the test
   images.
5. Score: sign(m) m^2 / C, m the median r and C the median reliability (noise ceiling / 100) over the
   selected voxels, the reliability of each voxel on the test images (``voxel_score``, the one unit of a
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
from brainscore.benchmarks import VoxelBenchmark, noise_ceiling, voxel_score
from brainscore.metrics.encoding import (
    NormalEquations, cross_validated_r, grid_search, group_kfold, penalty_grid, prepare_bands, ridge)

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
NC_THRESHOLD = 10.0                 # percent, on the training images (ceiling r 0.32)
MIN_VOXELS = 50
ALPHA_GRID = tuple(float(10.0 ** e) for e in range(-2, 9))
BAND_COMPONENTS = 100
BANDED_CANDIDATES = 60
STATED = {
    'responses': 'GLMsingle FITHRF_GLMDENOISE_RR trial responses, z-scored per voxel (things.glmsingle)',
    'target': 'mean of the three answered viewings of each image; each viewing z-scored per voxel with the mean '
              'and standard deviation over the training images',
    'voxel_selection': f'noise ceiling on the training images at least {NC_THRESHOLD:g} percent; a participant '
                       f'with fewer than {MIN_VOXELS} such voxels does not count',
    'split': f'by category: {len(TEST_CATEGORIES)} test categories (test_categories.txt), the other categories '
             'for the fit; penalty on held-out training categories (5 folds)',
    'ceiling_method': 'per voxel reliability NC / 100, NC of the three viewings on the test images '
                      '(St-Laurent et al. 2026, p.5-6); per participant sign(m) * m ** 2 / C, m the median r and '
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
    # The cortex form reduces one layer for one participant at a time: 25 bytes per value of its rows (a float64
    # copy and the centred training rows; 24.8 measured on a test). The fit sees 100 columns per layer, counted for
    # 40 layers (the most of a reference plugin).
    # Limit: the memory plan counts the fit for 40 layers (4000 columns); the fit of a model with more layers is larger
    # than the plan counts.
    # Limit: for a subject that answers all its layers in one event, the memory check counts the copy of one layer for
    # the width of the whole response, so such a subject can be refused when it would fit; check_mem=False overrides
    # the check.
    # The data, from the sizes of the cortex trials (_cortex_sizes): the target of the fit is at most the cortex
    # voxels of a participant; each kept participant holds at most half of its trial values (trials x voxels x 4
    # bytes; 0.37 measured on a test), and the band array, its rows of one participant and their mask (9 bytes per
    # value) at most three times images x participants x 4000 columns; the reading of one participant peaks at 5
    # times its trial values (4.8 measured on a test), with the kept participants.
    parts = {}
    if cortex:
        sizes = lru_cache(maxsize=1)(partial(_cortex_sizes, participants, root))     # read once
        kept = lambda: sum(trials * voxels * 4 for trials, voxels in sizes()[0]) // 2
        parts = dict(consume=_bands, layers_per_pass='memory', n_targets=lambda: max(v for _, v in sizes()[0]),
                     execution_plan={
                         'metric_feature_width': 40 * BAND_COMPONENTS, 'part_copy_bytes': 25,
                         'data_bytes': lambda: kept() + 3 * sizes()[1] * len(participants) * 40 * BAND_COMPONENTS * 9,
                         'data_peak_bytes': lambda: kept() + 5 * max(t * v * 4 for t, v in sizes()[0])})
    return VoxelBenchmark(identifier, region=region, participants=participants, bibtex=BIBTEX,
                          stimuli=partial(load_stimulus_set, DATA, root=root),
                          data=partial(_data, region=region, root=root, participants=participants),
                          fit=_banded_ridge if cortex else _ridge, value=_normalized,
                          stated=_stated_banded if cortex else partial(_stated, region=region), **parts)


def _data(participant: str, stimuli, *, region: str, root, participants) -> dict:
    """The images, target, selected voxels and ceilings of one participant (steps 1-3); ``slot``: its place in
    ``participants`` (the cortex form keeps the bands of each participant there)."""
    trials = load_dataset(DATA, participant, PACKAGED_REGION.get(region, region), root=root)
    image = trials['stimulus_id'].values.astype(str)
    viewing = trials['viewing'].values
    labels, counts = np.unique(image[viewing > 0], return_counts=True)
    images = labels[counts == VIEWINGS]                                   # sorted
    test = np.isin(category(images), list(TEST_CATEGORIES))
    responses = trials.values
    # An image outside a set is given viewing 0 (as a trial without response): noise_ceiling leaves it out.
    on_train = viewing * np.isin(image, images[~test])
    on_test = viewing * np.isin(image, images[test])
    selected = noise_ceiling(responses, image, on_train, VIEWINGS)[0] >= NC_THRESHOLD
    facts = {'atlas': str(trials['atlas'].values[0]), 'n_voxels_in_mask': int(responses.shape[1]),
             'n_voxels_selected': int(selected.sum()), 'n_images': int(len(images)),
             'n_images_fitted': int((~test).sum()), 'n_images_scored': int(test.sum())}
    if selected.sum() < MIN_VOXELS:
        return {'facts': facts, 'excluded': f'fewer than {MIN_VOXELS} voxels with a noise ceiling of at least '
                                            f'{NC_THRESHOLD:g} percent'}
    ceiling = noise_ceiling(responses[:, selected], image, on_test, VIEWINGS)[0] / 100   # reliability
    cube = np.stack([responses[(viewing == place) & np.isin(image, images)][:, selected][
        np.argsort(image[(viewing == place) & np.isin(image, images)], kind='stable')]
        for place in range(1, VIEWINGS + 1)], axis=1)                    # images x viewings x voxels
    cube = (cube - cube[~test].mean(axis=0)) / cube[~test].std(axis=0)
    return {'facts': facts, 'stimulus_id': images, 'test': test, 'target': cube.mean(axis=1), 'ceiling': ceiling,
            'slot': participants.index(participant)}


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


def _ridge(features, layers, part) -> tuple:
    """Held-out r per selected voxel: one fit on the training images, r on the test images (step 4)."""
    fit = ridge(grid_search([(alpha,) for alpha in ALPHA_GRID], partial(group_kfold, n_splits=5)),
                NormalEquations(shape_aware=True))
    groups = category(part['stimulus_id'])
    return cross_validated_r(features, part['target'], [(~part['test'], part['test'])], fit, groups=groups)[0], {}


def _bands(stimuli, parts) -> tuple:
    """``(add, finish)`` (the cortex form's ``consume``): each layer of the response, as it comes, is reduced for
    each participant that counts to at most ``BAND_COMPONENTS`` components on its training images
    (``prepare_bands``, the values of the whole response) and dropped. ``finish`` returns images x participants
    (``slot``) x columns, masked where a participant has no value, and the layer of each column. A layer that
    comes twice is an error."""
    order = np.asarray(stimuli['stimulus_id']).astype(str)
    counted = [part for part in parts.values() if 'excluded' not in part]
    rows = [pd.Index(order).get_indexer(part['stimulus_id']) for part in counted]   # each participant's images
    if any((at < 0).any() for at in rows):
        raise ValueError('the stimulus set has no row for an image of a participant.')
    bands = {}                  # layer: its band for each participant that counts

    def add(values, layers, positions):
        for layer in dict.fromkeys(layers):
            if layer in bands:          # two parts with one layer name, or two parts without a layer coordinate
                raise ValueError(f'the response gave layer {layer!r} twice (a response without a layer '
                                 'coordinate is one layer, named response).')
            columns = np.flatnonzero(layers == layer)
            bands[layer] = [prepare_bands({layer: (values[np.ix_(at, columns)].astype(np.float64), None)},
                                          ~part['test'], BAND_COMPONENTS)[0][layer] for part, at in zip(counted, rows)]

    def finish():
        widths = [max(band.shape[1] for band in of_layer) for of_layer in bands.values()]
        # masked where a participant has no column: the mask, not a value, marks them, so a NaN of the response
        # stays in its band
        features = np.ma.masked_array(np.full((len(order), len(parts), sum(widths)), np.nan), mask=True)
        for start, of_layer in zip(np.cumsum([0] + widths), bands.values()):
            for part, at, band in zip(counted, rows, of_layer):
                features[at, part['slot'], start:start + band.shape[1]] = band
        return features, np.repeat(list(bands), widths)
    return add, finish


def _banded_ridge(features, layers, part) -> tuple:
    """The cortex form: one band per layer (``_bands``), at most ``BAND_COMPONENTS`` components each; returns the
    held-out r and the components per band."""
    own = features[:, part['slot']]
    kept = ~np.ma.getmaskarray(own)[0]      # the columns of this participant
    own, layers = np.ma.getdata(own)[:, kept], layers[kept]
    bands = {layer: own[:, layers == layer] for layer in dict.fromkeys(layers)}
    fit = ridge(grid_search(penalty_grid(ALPHA_GRID, len(bands), BANDED_CANDIDATES),
                            partial(group_kfold, n_splits=5, n_used=1)), NormalEquations())
    r, _ = cross_validated_r(list(bands.values()), part['target'], [(~part['test'], part['test'])], fit,
                             groups=category(part['stimulus_id']))
    return r, {'components_per_band': {layer: int(band.shape[1]) for layer, band in bands.items()}}


def _normalized(benchmark, r, part) -> tuple:
    """sign(m) m^2 / C of the participant (step 5, ``voxel_score``). The unit and the median of the voxel
    values are kept on ``part`` for ``_stated``."""
    score = voxel_score(benchmark, r, part['ceiling'])
    ceiling = float(score.attrs['ceiling'])
    part['unit'] = score.attrs['unit']
    part['median_of_voxel_values'] = score.attrs['median_of_voxel_values']
    return float(score), float(score.attrs['raw']), ceiling, {
        'median_ceiling': ceiling, 'n_voxels_scored': score.attrs['n_voxels_scored'],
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
    return dict(_stated(layers, fitted, region='cortex'), bands=layers,
                components_cap=BAND_COMPONENTS, fit='banded ridge, one band per layer, one penalty tuple for all voxels')

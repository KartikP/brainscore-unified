"""Exercise data: made-up pictures, a made-up recording and made-up choices.

Not a scientific dataset. Picture i is a flat grey square with noise; its brightness is the
known feature. Each recorded unit is a fixed multiple of that brightness plus noise. Each
participant calls a picture 'bright' or 'dark' by its brightness and errs one time in four.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from brainscore_core.supported_data_standards.brainio.assemblies import (
    BehavioralAssembly, NeuroidAssembly)
from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet

N_STIMULI, N_FIT, N_NEUROIDS, N_PARTICIPANTS = 12, 24, 6, 4
LABELS = ['bright', 'dark']
CATEGORIES = ['alpha', 'beta', 'gamma']


def _levels(n, seed):
    return np.random.RandomState(seed).permutation(np.linspace(15, 240, n))


def _build(prefix, n, seed):
    directory = Path(os.getenv('BRAINSCORE_HOME', '~/.brain-score')).expanduser() / 'newcomer_exercise'
    directory.mkdir(parents=True, exist_ok=True)
    rows, paths = [], {}
    for i, level in enumerate(_levels(n, seed)):
        stimulus_id = f'{prefix}{i:03d}'
        path = directory / f'{stimulus_id}.png'
        if not path.is_file():
            noise = np.random.RandomState(100 + i).randint(-10, 11, (16, 16, 3))
            pixels = np.clip(level + noise, 0, 255).astype(np.uint8)
            Image.fromarray(pixels).save(path)
        paths[stimulus_id] = str(path)
        rows.append({'stimulus_id': stimulus_id, 'image_path': str(path), 'level': float(level),
                     'object_name': CATEGORIES[i % len(CATEGORIES)],
                     'label': LABELS[0] if level > 127.5 else LABELS[1]})
    stimulus_set = StimulusSet(pd.DataFrame(rows))
    stimulus_set.stimulus_paths = paths
    return stimulus_set


def load_stimulus_set() -> StimulusSet:
    stimulus_set = _build('stim', N_STIMULI, seed=0)
    stimulus_set.identifier = 'newcomer-stimuli'
    return stimulus_set


def load_fit_stimulus_set() -> StimulusSet:
    stimulus_set = _build('fit', N_FIT, seed=1)
    stimulus_set.identifier = 'newcomer-fit-stimuli'
    return stimulus_set


def load_recording() -> NeuroidAssembly:
    stimulus_set = load_stimulus_set()
    feature = stimulus_set['level'].values / 255.0
    rng = np.random.RandomState(0)
    weights = np.linspace(1.0, 2.0, N_NEUROIDS)
    values = feature[:, None] * weights[None, :] + 0.05 * rng.randn(N_STIMULI, N_NEUROIDS)
    assembly = NeuroidAssembly(
        values,
        coords={'stimulus_id': ('presentation', list(stimulus_set['stimulus_id'])),
                'object_name': ('presentation', list(stimulus_set['object_name'])),
                'neuroid_id': ('neuroid', [f'n{i:02d}' for i in range(N_NEUROIDS)]),
                'region': ('neuroid', ['IT'] * N_NEUROIDS)},
        dims=['presentation', 'neuroid'])
    assembly.attrs['stimulus_set'] = stimulus_set
    assembly.attrs['identifier'] = 'newcomer-recording'
    return assembly


def load_choices() -> BehavioralAssembly:
    stimulus_set = load_stimulus_set()
    rng = np.random.RandomState(1)
    ids, who, answers = [], [], []
    for p in range(N_PARTICIPANTS):
        for stimulus_id, label in zip(stimulus_set['stimulus_id'], stimulus_set['label']):
            ids.append(stimulus_id)
            who.append(f'p{p}')
            answers.append(label if rng.rand() < 0.75 else LABELS[1 - LABELS.index(label)])
    choices = BehavioralAssembly(
        answers, dims=['presentation'],
        coords={'stimulus_id': ('presentation', ids), 'participant': ('presentation', who)})
    choices.attrs['stimulus_set'] = stimulus_set
    choices.attrs['identifier'] = 'newcomer-choices'
    return choices

"""The documented one-line command packages one NSD participant, then a second into the same output
(``python -m brainscore.data package <name> --part subjAA``), for the responses and for the images."""
import hashlib
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from tests.cneuromod_stand_in import REAL_NIBABEL
from tests.nsd_stand_in import make_images, make_source

pytestmark = pytest.mark.unit


def _package(name, source, out, part, home):
    command = [sys.executable, '-m', 'brainscore.data', 'package', name, '--source', str(source),
               '--output', str(out), '--part', part]
    done = subprocess.run(command, capture_output=True, text=True, env={**os.environ, 'BRAINSCORE_DATA_HOME': str(home)})
    assert done.returncode == 0, done.stdout + done.stderr


def test_the_images_package_one_participant_after_the_other(tmp_path):
    make_images(tmp_path / 'nsd')
    out = tmp_path / 'out'
    for part in ('subj01', 'subj02'):
        _package('allen2022-nsd-images', tmp_path / 'nsd', out, part, tmp_path / 'home')
    assert json.loads((out / 'build.json').read_text())['parts'] == ['subj01', 'subj02']
    from brainscore.data.allen2022.data import load_own_stimulus_set
    for part, ids in (('subj01', [10, 11, 12, 13]), ('subj02', [10, 11, 14, 15])):
        assert list(load_own_stimulus_set(part, root=out)['nsd_id']) == ids
    assert len(list((out / 'images').iterdir())) == 6              # the shared images once


def test_the_responses_package_one_participant_after_the_other(tmp_path):
    make_source(tmp_path / 'nsd', REAL_NIBABEL, participants=2)
    out = tmp_path / 'out'
    for part in ('subj01', 'subj02'):
        _package('allen2022-nsd', tmp_path / 'nsd', out, part, tmp_path / 'home')
    assert json.loads((out / 'build.json').read_text())['parts'] == ['subj01', 'subj02']
    assert all((out / part / 'betas_mean.npy').is_file() for part in ('subj01', 'subj02'))


def _run(home, *arguments):
    env = {**os.environ, 'BRAINSCORE_DATA_HOME': str(home / 'data'), 'BRAINIO_HOME': str(home / 'brainio')}
    return subprocess.run([sys.executable, '-m', 'brainscore.data', 'package', 'allen2022-nsd-images', *arguments],
                          capture_output=True, text=True, env=env)


def test_a_part_run_never_places_a_shared_image_that_differs_from_its_record(tmp_path):
    # An absent shared image that build.json lists is placed only with the bytes that it records: a part run from a
    # source with another image refuses and names the whole command, which then gives agreeing tables again.
    import h5py
    from PIL import Image
    from brainscore.data.allen2022.data import load_own_stimulus_set
    from brainscore.data.allen2022.data_packaging.images import IMAGES
    first, other = tmp_path / 'A', tmp_path / 'B'
    pixels = make_images(first)
    make_images(other)
    with h5py.File(other / IMAGES, 'r+') as file:
        file['imgBrick'][10] = file['imgBrick'][12]
    for part in ('subj02', 'subj01'):
        done = _run(tmp_path, '--source', str(first), '--part', part)
        assert done.returncode == 0, done.stdout + done.stderr
    out = tmp_path / 'data' / 'packaged' / 'allen2022-nsd-images'
    (out / 'images' / 'nsd_00010.png').unlink()
    (out / 'subj01' / 'done.json').unlink()
    refused = _run(tmp_path, '--source', str(other), '--part', 'subj01')
    assert refused.returncode != 0
    assert 'python -m brainscore.data package allen2022-nsd-images --source' in refused.stderr
    assert '--part' not in refused.stderr.split('Run `')[1].split('`')[0]
    assert not (out / 'images' / 'nsd_00010.png').exists() and not (out / 'subj01' / 'done.json').exists()
    done = _run(tmp_path, '--source', str(first))
    assert done.returncode == 0, done.stdout + done.stderr
    expected = hashlib.sha1(pixels[10].tobytes()).hexdigest()
    import pandas as pd
    for part in ('subj01', 'subj02'):
        table = pd.read_csv(out / part / 'stimuli.csv').set_index('stimulus_id')
        assert table.loc['nsd_00010', 'pixels_sha1'] == expected
        path = load_own_stimulus_set(part, root=out).get_stimulus('nsd_00010')
        assert hashlib.sha1(np.asarray(Image.open(path)).tobytes()).hexdigest() == expected

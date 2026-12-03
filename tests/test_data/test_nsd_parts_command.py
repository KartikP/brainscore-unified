"""The documented one-line command packages one NSD participant, then a second into the same output
(``python -m brainscore.data package <name> --part subjAA``), for the responses and for the images."""
import json
import os
import subprocess
import sys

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

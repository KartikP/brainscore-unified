"""A cache variable set to a folder on a drive that is not there: refused by ``score()``, a problem in ``doctor``,
and no folder is made. The drive is ``/Volumes/<a new name>``, which is absent on every machine (also on Linux,
where ``/Volumes`` itself is absent)."""
import os
import uuid
from pathlib import Path

import pytest

import brainscore
from brainscore import doctor

CACHE_VARIABLES = ('RESULTCACHING_HOME', 'BRAINIO_HOME', 'BRAINSCORE_DATA_HOME', 'HF_HOME', 'TORCH_HOME')


@pytest.fixture
def drive(monkeypatch):
    """The folder of a drive that is not there; no cache variable set; the result cache on."""
    for variable in CACHE_VARIABLES:
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setenv('RESULTCACHING_DISABLE', '0')
    monkeypatch.setattr(doctor, '_lock_file', lambda: None)
    monkeypatch.setattr(doctor, 'IMPORT_CHECKS', ())
    absent = Path('/Volumes') / f'umi-absent-{uuid.uuid4().hex}'
    yield absent
    assert not absent.exists()          # no folder is made


def _refused(monkeypatch, **variables) -> list:
    """The cache variables that ``doctor`` names as on an absent drive, with these variables set."""
    for variable, value in variables.items():
        monkeypatch.setenv(variable, str(value))
    text, _ = doctor.report()
    return sorted(line.split(' XX ', 1)[1].split('=', 1)[0] for line in text.splitlines()
                  if 'cache folder  XX ' in line)


def test_only_a_set_variable_on_an_absent_drive_is_a_problem(drive, monkeypatch, tmp_path):
    refused = _refused(monkeypatch, HF_HOME=drive / 'hf', TORCH_HOME=tmp_path / 'torch',
                       BRAINIO_HOME=Path('/media') / 'umi-user' / drive.name / 'brainio')
    assert refused == (['BRAINIO_HOME', 'HF_HOME'] if not os.path.ismount('/media') else ['HF_HOME'])
    assert f'the drive {drive} is not there' in doctor.report()[0]


def test_a_symbolic_link_in_the_path_is_followed(drive, monkeypatch, tmp_path):
    (tmp_path / 'link').symlink_to(drive)
    assert _refused(monkeypatch, TORCH_HOME=tmp_path / 'link' / 'torch') == ['TORCH_HOME']


def test_the_result_cache_variable_is_not_checked_when_the_cache_is_disabled(drive, monkeypatch):
    assert _refused(monkeypatch, RESULTCACHING_HOME=drive / 'cache') == ['RESULTCACHING_HOME']
    assert _refused(monkeypatch, RESULTCACHING_DISABLE='1') == []


def test_score_refuses_before_it_makes_a_folder(drive, monkeypatch):
    monkeypatch.setenv('RESULTCACHING_HOME', str(drive / 'cache'))
    with pytest.raises(OSError, match='RESULTCACHING_HOME=.* is not there'):
        brainscore.score('no-such-model', 'no-such-benchmark')


def test_doctor_counts_the_absent_drive_as_a_problem(drive, monkeypatch):
    monkeypatch.setenv('RESULTCACHING_HOME', str(drive / 'cache'))
    without = doctor.report()[1]
    monkeypatch.setenv('HF_HOME', str(drive / 'hf'))
    text, problems = doctor.report()
    assert problems == without + 1 and 'cache folder  XX HF_HOME=' in text
    assert 'cache folder  XX RESULTCACHING_HOME=' in text and 'result cache  ' not in text


def test_a_folder_below_a_root_that_is_itself_a_mount_is_not_refused(drive, monkeypatch):
    assert _refused(monkeypatch, HF_HOME=drive / 'hf') == ['HF_HOME']
    real = os.path.ismount
    monkeypatch.setattr(os.path, 'ismount', lambda path: str(path) == os.path.realpath('/Volumes') or real(path))
    assert _refused(monkeypatch) == []

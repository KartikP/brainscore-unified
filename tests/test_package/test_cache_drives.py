"""A cache variable set to a folder on a drive that is not there: refused by ``score()``, a problem in ``doctor``,
and no folder is made. A made-up root stands in for ``/Volumes``, ``/mnt`` and ``/media``."""
import pytest

import brainscore
from brainscore import _cache_drives, doctor
from brainscore._cache_drives import absent_drive_problems


@pytest.fixture
def roots(tmp_path, monkeypatch):
    volumes, media = tmp_path / 'Volumes', tmp_path / 'media'
    (volumes / 'present').mkdir(parents=True)
    (media / 'user').mkdir(parents=True)
    made_up = {str(volumes): 1, str(media): 2}
    monkeypatch.setattr(_cache_drives, 'MOUNT_ROOTS', made_up)
    for variable in _cache_drives.CACHE_VARIABLES:
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setenv('RESULTCACHING_DISABLE', '0')
    return volumes, media


def test_only_a_set_variable_on_an_absent_drive_is_a_problem(roots):
    volumes, media = roots
    problems = absent_drive_problems({'HF_HOME': str(volumes / 'absent' / 'hf'),
                                      'TORCH_HOME': str(volumes / 'present' / 'torch'),
                                      'BRAINIO_HOME': str(media / 'user' / 'absent' / 'brainio'),
                                      'BRAINSCORE_DATA_HOME': ''})
    assert sorted(problems) == ['BRAINIO_HOME', 'HF_HOME']
    assert f'the drive {volumes / "absent"} is not there' in problems['HF_HOME']
    assert f'the drive {media / "user" / "absent"} is not there' in problems['BRAINIO_HOME']


def test_a_symbolic_link_in_the_path_is_followed(roots, tmp_path):
    volumes, _ = roots
    (tmp_path / 'link').symlink_to(volumes / 'absent')
    assert list(absent_drive_problems({'TORCH_HOME': str(tmp_path / 'link' / 'torch')})) == ['TORCH_HOME']


def test_the_result_cache_variable_is_not_checked_when_the_cache_is_disabled(roots, monkeypatch):
    volumes, _ = roots
    environ = {'RESULTCACHING_HOME': str(volumes / 'absent' / 'cache')}
    assert list(absent_drive_problems(environ)) == ['RESULTCACHING_HOME']
    monkeypatch.setenv('RESULTCACHING_DISABLE', '1')
    assert absent_drive_problems(environ) == {}


def test_score_refuses_before_it_makes_a_folder(roots, monkeypatch):
    volumes, _ = roots
    monkeypatch.setenv('RESULTCACHING_HOME', str(volumes / 'absent' / 'cache'))
    with pytest.raises(OSError, match='RESULTCACHING_HOME=.* is not there'):
        brainscore.score('no-such-model', 'no-such-benchmark')
    assert not (volumes / 'absent').exists()


def test_doctor_counts_the_absent_drive_as_a_problem_and_makes_no_folder(roots, monkeypatch):
    volumes, _ = roots
    monkeypatch.setattr(doctor, '_lock_file', lambda: None)
    monkeypatch.setattr(doctor, 'IMPORT_CHECKS', ())
    monkeypatch.setenv('RESULTCACHING_HOME', str(volumes / 'absent' / 'cache'))
    without = doctor.report()[1]
    monkeypatch.setenv('HF_HOME', str(volumes / 'absent' / 'hf'))
    text, problems = doctor.report()
    assert problems == without + 1 and 'cache folder  XX HF_HOME=' in text
    assert 'cache folder  XX RESULTCACHING_HOME=' in text and 'result cache  ' not in text
    assert not (volumes / 'absent').exists()


def test_a_folder_below_a_root_that_is_itself_a_mount_is_not_refused(roots, monkeypatch):
    import os
    volumes, _ = roots
    environ = {'HF_HOME': str(volumes / 'new-folder' / 'hf')}
    assert list(absent_drive_problems(environ)) == ['HF_HOME']
    real = os.path.ismount
    monkeypatch.setattr(os.path, 'ismount', lambda path: str(path) == os.path.realpath(volumes) or real(path))
    assert absent_drive_problems(environ) == {}

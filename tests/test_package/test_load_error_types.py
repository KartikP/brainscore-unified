"""``LoadError`` is the one type for "this cannot load here, and this is the next step": the absent local data
and the model download are subclasses that keep their old bases, and the loaders of absent data raise them."""
import pytest

import brainscore
from brainscore import LoadError
from brainscore.data.local import LocalDataMissing
from brainscore.model_helpers.downloads import ModelDownloadRequired


def test_the_two_errors_are_load_errors_and_keep_their_bases():
    assert issubclass(LocalDataMissing, LoadError) and issubclass(LocalDataMissing, FileNotFoundError)
    assert issubclass(ModelDownloadRequired, LoadError) and issubclass(ModelDownloadRequired, RuntimeError)
    with pytest.raises(FileNotFoundError):
        raise LocalDataMissing('absent')
    with pytest.raises(RuntimeError):
        raise ModelDownloadRequired('download')


def _empty(tmp_path):
    (tmp_path / 'empty').mkdir()
    return tmp_path / 'empty'


@pytest.mark.parametrize('load, named', [
    (lambda root: __import__('brainscore.data.ewok.data', fromlist=['x']).load_prepared(root),
     'python -m brainscore.data package EWoK-core-1.0'),
    (lambda root: __import__('brainscore.data.algonauts2025', fromlist=['x']).load_algonauts2025_assembly(
        'train', 1, root=root), 'prepare_assembly'),
    (lambda root: __import__('brainscore.data.algonauts2025', fromlist=['x']).load_algonauts2025_stimulus_set(
        'train', root=root), 'prepare_assembly'),
    (lambda root: __import__('brainscore.data.cneuromod.data', fromlist=['x']).load_trials('sub-01', 'FFA', root),
     "package_data('cneuromod-things', part='sub-01')"),
    (lambda root: __import__('brainscore.data.cneuromod.data', fromlist=['x']).load_timeseries('sub-01', root),
     "package_data('cneuromod-mario', part='sub-01')"),
    (lambda root: __import__('brainscore.data.allen2022.data', fromlist=['x']).load_trials('subj01', root=root),
     "package_data('allen2022-nsd', part='subj01')"),
    (lambda root: __import__('brainscore.data.allen2022.data', fromlist=['x']).load_own_stimulus_set(
        'subj01', root=root), "package_data('allen2022-nsd-images', part='subj01')"),
])
def test_a_loader_of_absent_data_raises_the_local_data_error_with_the_next_command(load, named, tmp_path):
    root = _empty(tmp_path)
    with pytest.raises(LocalDataMissing) as absent:
        load(root)
    assert str(root) in str(absent.value) and named in str(absent.value)


def test_load_dataset_raises_the_local_data_error_unchanged(monkeypatch):
    def absent():
        raise LocalDataMissing('my-data is not at /data/my-data: run `python -m brainscore.data package my-data`.')
    brainscore.data_registry.pop('my-absent-data', None)
    brainscore.data_registry['my-absent-data'] = absent
    try:
        with pytest.raises(LocalDataMissing, match='^my-data is not at /data/my-data: run'):
            brainscore.load_dataset('my-absent-data')
    finally:
        del brainscore.data_registry['my-absent-data']

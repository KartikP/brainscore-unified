"""THINGS-fMRI source files on a made-up release (no network): each file is checked against its record before it is
used, a missing file is downloaded into the kept downloads folder, and the response table is read in voxel blocks
in trial id order."""
import hashlib
import pickle

import numpy as np
import pytest

from brainscore.data.hebart2023.data_packaging import source
from brainscore.data.hebart2023.data_packaging.source import Responses, by_trial, checksum, fetch, file_name
from brainscore.data.hebart2023.test_source import PINNED, make_source, write_responses

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def pinned(monkeypatch, tmp_path):
    PINNED.clear()
    monkeypatch.setattr(source, 'openneuro_record', lambda: dict(PINNED))
    monkeypatch.setenv('BRAINSCORE_DATA_HOME', str(tmp_path / 'home'))
    return PINNED


def test_the_record_names_the_four_files_of_each_participant_of_the_snapshot():
    record = source.RECORD.read_text().splitlines()
    assert record[0] == 'participant,file,path,url,bytes,checksum' and len(record) == 13
    assert all('openneuro.org/ds004192/derivatives/' in line and '?versionId=' in line for line in record[1:])


def test_the_git_blob_checksum_is_the_one_git_states(tmp_path):
    path = tmp_path / 'hello'
    path.write_bytes(b'hello\n')
    assert checksum(path, 'git-blob-sha1') == 'ce013625030ba8dba906f756967f9e9ca394464a'      # git hash-object
    assert checksum(path, 'md5') == hashlib.md5(b'hello\n').hexdigest()


def test_a_wrong_checksum_or_size_stops_before_the_file_is_used(tmp_path):
    make_source(tmp_path / 'source', participants=('sub-01',))
    name = file_name('sub-01', 'responses')
    PINNED[name]['checksum'] = 'md5:' + '0' * 32
    with pytest.raises(RuntimeError, match=f'{name}: md5 .*, not the 0{{32}} that OpenNeuro states'):
        fetch(name, tmp_path / 'source', [])
    PINNED[name]['bytes'] = '1'
    with pytest.raises(RuntimeError, match='bytes, not the 1 bytes that OpenNeuro states'):
        fetch(name, tmp_path / 'source', [])


def test_a_missing_file_is_downloaded_into_the_kept_downloads_and_read_there_next_time(tmp_path):
    make_source(tmp_path / 'served', participants=('sub-01',))
    (tmp_path / 'source').mkdir()
    read = []
    name = file_name('sub-01', 'voxels')
    path = fetch(name, tmp_path / 'source', read)
    assert path == tmp_path / 'home' / 'sources' / 'openneuro-ds004192' / name
    assert path.read_bytes() == (tmp_path / 'served' / name).read_bytes()
    fetch(name, tmp_path / 'source', read)
    assert [row['from'] for row in read] == [PINNED[name]['url'], 'kept download']


@pytest.mark.parametrize('labels, one_block', [('text', False), ('pickled', False), ('pickled', True),
                                               ('text', True)])
@pytest.mark.parametrize('voxels_first', [True, False])
def test_the_responses_come_in_voxel_blocks_in_trial_id_order(tmp_path, voxels_first, labels, one_block):
    values = np.random.default_rng(0).standard_normal((11, 7))
    write_responses(tmp_path / 'r.h5', values, np.array([3, 0, 6, 1, 5, 2, 4]), voxels_first, labels, one_block)
    responses = Responses(tmp_path / 'r.h5', 11, 7)
    blocks = list(responses.blocks(4))
    assert [(start, stop) for start, stop, _, _ in blocks] == [(0, 4), (4, 8), (8, 11)]
    assert np.array_equal(np.concatenate([block for _, _, block, _ in blocks]), values)
    assert np.array_equal(np.concatenate([ids for _, _, _, ids in blocks]), np.arange(11))
    assert responses.layout['rows'] == ('voxels' if voxels_first else 'trials')
    assert responses.layout['voxel_id'] == ('column of the trial block' if one_block else 'own block')
    assert responses.layout['pickled labels'] == (['block0_items'] if labels == 'pickled' else [])
    (tmp_path / 'work').mkdir()
    table = by_trial(responses, tmp_path / 'work', 4)
    assert table.shape == (7, 11) and np.array_equal(np.asarray(table), values.T)


def test_another_layout_or_shape_stops_with_what_was_found(tmp_path):
    import h5py
    write_responses(tmp_path / 'r.h5', np.zeros((11, 7)), np.arange(7))
    with pytest.raises(ValueError, match='expected 12 voxels x 7 columns'):
        Responses(tmp_path / 'r.h5', 12, 7)
    with pytest.raises(ValueError, match=r'not the trial ids 0..7'):
        Responses(tmp_path / 'r.h5', 11, 8)
    with h5py.File(tmp_path / 'other.h5', 'w') as handle:
        handle['betas'] = np.zeros((11, 7))
    with pytest.raises(ValueError, match="0 top-level groups, not the one table of pandas; found {'betas'"):
        Responses(tmp_path / 'other.h5', 11, 7)


def _with_labels(tmp_path, data: bytes):
    import h5py
    write_responses(tmp_path / 'r.h5', np.zeros((11, 7)), np.arange(7), labels='pickled')
    with h5py.File(tmp_path / 'r.h5', 'a') as handle:
        handle['ResponseData/block0_items'][0] = np.frombuffer(data, dtype=np.uint8)
    return tmp_path / 'r.h5'


@pytest.mark.parametrize('module, name', [('os', 'system'), ('builtins', 'eval'), ('posix', 'system'),
                                          ('subprocess', 'Popen'), ('numpy', 'load')])
def test_a_pickled_global_that_is_no_numpy_name_of_an_array_is_not_loaded(tmp_path, module, name):
    path = _with_labels(tmp_path, b'\x80\x02c' + f'{module}\n{name}\n'.encode() + b'.')
    with pytest.raises(pickle.UnpicklingError, match=f'{module}.{name}, not only a numpy array'):
        Responses(path, 11, 7)


def test_codecs_encode_is_never_loaded_and_only_its_one_protocol_2_call_is_done(tmp_path):
    with pytest.raises(ValueError, match='the pickled labels are function, not a one-dimensional numpy array'):
        Responses(_with_labels(tmp_path, b'\x80\x02c_codecs\nencode\n.'), 11, 7)   # the global itself
    call = b'\x80\x02c_codecs\nencode\nX\x01\x00\x00\x00xX\x05\x00\x00\x00utf-8\x86R.'   # encode('x', 'utf-8')
    with pytest.raises(pickle.UnpicklingError, match="other arguments than a text and 'latin1'"):
        Responses(_with_labels(tmp_path, call), 11, 7)


@pytest.mark.parametrize('value, message', [
    (['0', '1'], 'are list, not a one-dimensional numpy array'),
    (np.array([['0', '1']], dtype=object), 'not a one-dimensional numpy array'),
    (np.array([b'0', b'1'], dtype=object), 'hold bytes values'),
    (np.array([None, 1], dtype=object), 'hold NoneType values'),
    (np.array([True, 1], dtype=object), 'hold bool values')])
def test_pickled_labels_must_be_an_array_of_text_or_numbers(tmp_path, value, message):
    for protocol in (2, 5):
        with pytest.raises(ValueError, match=message):
            Responses(_with_labels(tmp_path, pickle.dumps(value, protocol)), 11, 7)


def test_a_pandas_table_layout_stops_before_pandas_reads_anything(tmp_path, monkeypatch):
    import h5py
    import pandas as pd
    monkeypatch.setattr(pd, 'read_hdf', lambda *args, **kwargs: pytest.fail('pandas read the file'))
    with h5py.File(tmp_path / 't.h5', 'w') as handle:
        group = handle.create_group('ResponseData')
        group.attrs['pandas_type'] = b'frame_table'
        group['table'] = np.zeros(3)
    with pytest.raises(ValueError, match="not the pandas fixed layout of a frame \\(pandas_type 'frame_table'\\)"):
        Responses(tmp_path / 't.h5', 11, 7)
    assert not hasattr(Responses, '_pandas_blocks')


def test_a_column_that_is_no_trial_id_stops_with_the_first_labels(tmp_path):
    import h5py
    write_responses(tmp_path / 'r.h5', np.zeros((11, 7)), np.arange(7))
    with h5py.File(tmp_path / 'r.h5', 'a') as handle:
        del handle['ResponseData/block0_items']
        handle['ResponseData/block0_items'] = np.array([f'beta_{t}'.encode() for t in range(7)])
    with pytest.raises(ValueError, match=r"neither voxel_id nor a trial id \(for example \['beta_0'"):
        Responses(tmp_path / 'r.h5', 11, 7)


@pytest.mark.parametrize('protocol', [2, 4, 5])
def test_pickled_labels_are_read_for_every_protocol(tmp_path, protocol):
    import h5py
    write_responses(tmp_path / 'r.h5', np.zeros((11, 7)), np.arange(7), labels='pickled')
    with h5py.File(tmp_path / 'r.h5', 'a') as handle:
        handle['ResponseData/block0_items'][0] = np.frombuffer(
            pickle.dumps(np.array([np.int64(t) for t in range(7)], dtype=object), protocol), dtype=np.uint8)
        assert source.labels(handle['ResponseData/block0_items']) == [str(t) for t in range(7)]



@pytest.mark.parametrize('installed', [True, False])
def test_the_reader_loads_the_hdf5plugin_filters_when_installed(tmp_path, monkeypatch, installed):
    import sys
    import types
    monkeypatch.setitem(sys.modules, 'hdf5plugin', types.ModuleType('hdf5plugin') if installed else None)
    write_responses(tmp_path / 'r.h5', np.zeros((11, 7)), np.arange(7), labels='pickled')
    assert Responses(tmp_path / 'r.h5', 11, 7).layout['hdf5plugin'] is installed

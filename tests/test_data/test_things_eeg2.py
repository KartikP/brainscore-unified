"""THINGS EEG2 packaging on a made-up source: the values and order are those of the source, a missing image is
refused before any EEG file is read."""
import zipfile

import numpy as np
import pytest

from brainscore.data.things_eeg2.data_packaging.package import PARTICIPANTS, package

TRAIN = ['aardvark_01b.jpg', 'aardvark_02s.jpg', 'abacus_01b.jpg']
TEST = ['aircraft_carrier_06s.jpg', 'antelope_01b.jpg']


def make_source(folder):
    """object_images/ and osf/ (image_metadata.npy and one zip per participant) with tiny made-up values."""
    for name in TRAIN + TEST:
        path = folder / 'object_images' / name.rsplit('_', 1)[0] / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())
    concepts = lambda names: [f'{i:05d}_{n.rsplit("_", 1)[0]}' for i, n in enumerate(names, 1)]
    (folder / 'osf').mkdir()
    np.save(folder / 'osf' / 'image_metadata.npy', {
        'train_img_files': TRAIN, 'train_img_concepts': concepts(TRAIN), 'train_img_concepts_THINGS': concepts(TRAIN),
        'test_img_files': TEST, 'test_img_concepts': concepts(TEST), 'test_img_concepts_THINGS': concepts(TEST)})
    for p, participant in enumerate(PARTICIPANTS):
        with zipfile.ZipFile(folder / 'osf' / f'{participant}.zip', 'w') as archive:
            for split, images, repetitions in (('training', TRAIN, 4), ('test', TEST, 80)):
                values = np.random.default_rng(p).standard_normal((len(images), repetitions, 17, 100)).astype(np.float32)
                path = folder / f'{participant}_{split}.npy'
                np.save(path, {'preprocessed_eeg_data': values, 'ch_names': [f'c{i}' for i in range(17)],
                               'times': np.linspace(-0.2, 0.79, 100)})
                archive.write(path, f'{participant}/preprocessed_eeg_{split}.npy')
                path.unlink()
    return folder


def test_the_packaged_trials_are_the_source_values_in_image_order(tmp_path):
    source = make_source(tmp_path / 'source')
    package(source, tmp_path / 'out', tmp_path / 'work', part='sub-02')
    import xarray as xr
    data = xr.open_dataarray(tmp_path / 'out' / 'sub-02_test.nc')
    with zipfile.ZipFile(source / 'osf' / 'sub-02.zip') as archive:
        archive.extract('sub-02/preprocessed_eeg_test.npy', tmp_path)
    expected = np.load(tmp_path / 'sub-02' / 'preprocessed_eeg_test.npy', allow_pickle=True).item()
    assert data.dims == ('presentation', 'sensor', 'time_bin') and data.dtype == np.float32
    assert np.array_equal(data.values, expected['preprocessed_eeg_data'].reshape(160, 17, 100))
    assert list(data['stimulus_id'].values[[0, 79, 80]]) == ['aircraft_carrier_06s'] * 2 + ['antelope_01b']
    assert list(data['repetition'].values[[0, 79, 80]]) == [0, 79, 0]
    assert data['time_ms'].values[[0, 20, 99]].tolist() == [-200, 0, 790]
    table = (tmp_path / 'out' / 'stimuli.csv').read_text().splitlines()
    assert len(table) == 1 + len(TRAIN) + len(TEST) and table[1].startswith('training,0,aardvark_01b,')


def test_a_missing_image_is_refused_before_any_eeg_file_is_read(tmp_path):
    source = make_source(tmp_path / 'source')
    (source / 'object_images' / 'abacus' / 'abacus_01b.jpg').unlink()
    (source / 'osf' / 'sub-01.zip').unlink()            # never reached
    with pytest.raises(FileNotFoundError, match='abacus/abacus_01b.jpg'):
        package(source, tmp_path / 'out', tmp_path / 'work')

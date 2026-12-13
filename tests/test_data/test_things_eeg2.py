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


class _Storage:
    """A stand-in of the S3 client: ``download_file`` writes the bytes it holds for a key, else refuses as S3 does
    for a reader without access."""

    def __init__(self, files):
        self.files, self.asked = files, []

    def download_file(self, bucket, key, path):
        from botocore.exceptions import ClientError
        self.asked.append(key)
        if key not in self.files:
            raise ClientError({'Error': {'Code': '403', 'Message': 'Forbidden'}}, 'HeadObject')
        with open(path, 'wb') as handle:
            handle.write(self.files[key])


def test_a_missing_packaged_file_is_fetched_from_the_hosted_copy_and_checked(tmp_path, monkeypatch):
    import hashlib
    import brainscore
    from brainscore import LoadError
    from brainscore.data.things_eeg2 import data
    good = b'stimuli'
    monkeypatch.setattr(data, '_hosted_sha256', lambda: {'stimuli.csv': hashlib.sha256(good).hexdigest(),
                                                          'files.csv': hashlib.sha256(b'other').hexdigest()})
    storage = _Storage({f'{data.HOSTED}/packaged/stimuli.csv': good,
                        f'{data.HOSTED}/packaged/files.csv': b'changed'})
    monkeypatch.setattr(data, '_client', lambda: storage)
    assert data.packaged_file('stimuli.csv', tmp_path).read_bytes() == good
    data.packaged_file('stimuli.csv', tmp_path)                     # read where it is: no second fetch
    assert storage.asked == [f'{data.HOSTED}/packaged/stimuli.csv']
    with pytest.raises(ValueError, match='sha256'):
        data.packaged_file('files.csv', tmp_path)
    assert not (tmp_path / 'files.csv').exists()
    monkeypatch.setattr(data, '_hosted_sha256', lambda: {'sub-01_test.nc': '0' * 64})
    with pytest.raises(LoadError, match='python -m brainscore.data package things-eeg2') as caught:
        brainscore.load_dataset('things-eeg2', 'sub-01', 'test', root=tmp_path)
    assert 'the request for its neural or behavioral data was refused' in str(caught.value)
    assert not (tmp_path / 'sub-01_test.nc.part').exists()


@pytest.mark.parametrize('refused, leftover', [('sub-01_test.nc', False), ('stimuli.csv', False),
                                               ('sub-01_test.nc', True)])
def test_the_command_that_a_refusal_names_runs_after_the_refusal(refused, leftover, tmp_path, monkeypatch):
    import re
    import shlex
    import brainscore
    from brainscore import LoadError
    from brainscore.data import __main__ as command
    from brainscore.data.things_eeg2 import data
    home = tmp_path / 'home'
    home.mkdir()                                            # an empty data home
    monkeypatch.setenv('BRAINSCORE_DATA_HOME', str(home))
    monkeypatch.setattr(data, '_client', lambda unsigned=False: _Storage({}))
    monkeypatch.setattr(data, '_hosted_sha256', lambda: {'sub-01_test.nc': '0' * 64, 'stimuli.csv': '0' * 64})
    load = {'sub-01_test.nc': lambda: brainscore.load_dataset('things-eeg2', 'sub-01', 'test'),
            'stimuli.csv': lambda: brainscore.load_stimulus_set('things-eeg2')}[refused]
    with pytest.raises(LoadError, match='was refused') as caught:
        load()
    assert list(home.iterdir()) == []                       # no folder and no .part file is left
    if leftover:
        (home / 'packaged' / 'things-eeg2').mkdir(parents=True)     # the empty folder an older refusal left
    words = shlex.split(re.search(r'Build it locally with: (.+?) \(its README', str(caught.value)).group(1))
    assert words[:4] == ['python', '-m', 'brainscore.data', 'package']
    source = make_source(home / 'sources' / 'things-eeg2')
    (home / 'things-images').symlink_to(source / 'object_images')
    assert command.main(words[3:]) == 0
    assert brainscore.load_dataset('things-eeg2', 'sub-01', 'test').attrs['participant'] == 'sub-01'
    assert len(brainscore.load_stimulus_set('things-eeg2')) == len(TRAIN) + len(TEST)


def test_a_failed_command_leaves_an_empty_folder_as_it_found_it(tmp_path, monkeypatch):
    import shutil
    from brainscore.data import package_data
    monkeypatch.setenv('BRAINSCORE_DATA_HOME', str(tmp_path / 'home'))
    source = make_source(tmp_path / 'source')
    shutil.rmtree(source / 'object_images')                 # the command fails
    given, default = tmp_path / 'given', tmp_path / 'home' / 'packaged' / 'things-eeg2'
    given.mkdir()
    default.mkdir(parents=True)
    for output in (given, None):
        with pytest.raises((FileExistsError, FileNotFoundError)):
            package_data('things-eeg2', source=source, output=output)
    assert given.is_dir() and default.is_dir()


def test_a_command_leaves_a_folder_that_holds_a_file(tmp_path, monkeypatch):
    from brainscore.data import package_data
    monkeypatch.setenv('BRAINSCORE_DATA_HOME', str(tmp_path / 'home'))
    source = make_source(tmp_path / 'source')
    default = tmp_path / 'home' / 'packaged' / 'things-eeg2'
    default.mkdir(parents=True)
    (default / 'notes.txt').write_text('mine\n')
    with pytest.raises(FileExistsError):
        package_data('things-eeg2', source=source)
    assert (default / 'notes.txt').read_text() == 'mine\n'


class _NoCredentials:
    """A stand-in of the signed S3 client of a user with no AWS credentials."""

    def download_file(self, bucket, key, path):
        from botocore.exceptions import NoCredentialsError
        raise NoCredentialsError()


class _NoNetwork:
    def download_file(self, bucket, key, path):
        from botocore.exceptions import EndpointConnectionError
        raise EndpointConnectionError(endpoint_url='https://brainscore-storage.s3.amazonaws.com')


def _images_only(tmp_path, monkeypatch, signed_client, unsigned_client):
    """A data home whose stimuli.csv is local and whose images are not: only the image path fetches."""
    import hashlib
    from brainscore.data.things_eeg2 import data
    home = tmp_path / 'home'
    packaged = home / 'packaged' / 'things-eeg2'
    packaged.mkdir(parents=True)
    rows = [f'training,{index},{name[:-4]},c,{name.rsplit("_", 1)[0]}/{name},{hashlib.sha256(name.encode()).hexdigest()}'
            for index, name in enumerate(TRAIN)]
    (packaged / 'stimuli.csv').write_text('split,image_index,stimulus_id,concept,file,sha256\n' + '\n'.join(rows) + '\n')
    monkeypatch.setenv('BRAINSCORE_DATA_HOME', str(home))
    monkeypatch.setattr(data, '_client', lambda unsigned=False: unsigned_client if unsigned else signed_client)
    monkeypatch.setattr(data, 'packaged_file', lambda name, root=None: (_ for _ in ()).throw(
        AssertionError('only the images are fetched')) if name != 'stimuli.csv' else packaged / name)
    return packaged


def _hosted_images():
    from brainscore.data.things_eeg2 import data
    return {f'{data.HOSTED}/images/{name.rsplit("_", 1)[0]}/{name}': name.encode() for name in TRAIN}


def test_a_public_image_loads_with_no_credentials(tmp_path, monkeypatch):
    import brainscore
    storage = _Storage(_hosted_images())
    packaged = _images_only(tmp_path, monkeypatch, _NoCredentials(), storage)
    stimuli = brainscore.load_stimulus_set('things-eeg2')
    assert len(stimuli) == len(TRAIN) and len(storage.asked) == len(TRAIN)
    assert (packaged / 'images' / 'abacus' / 'abacus_01b.jpg').read_bytes() == b'abacus_01b.jpg'


@pytest.mark.parametrize('credentials', [False, True])
def test_a_refused_image_names_the_asset_instructions(credentials, tmp_path, monkeypatch):
    import brainscore
    from brainscore.data import local
    signed = _Storage({}) if credentials else _NoCredentials()
    packaged = _images_only(tmp_path, monkeypatch, signed, _Storage({}))
    with pytest.raises(local.LocalDataMissing, match='python -m brainscore.data things-images') as caught:
        brainscore.load_stimulus_set('things-eeg2')
    assert 'package things-eeg2' not in str(caught.value) and 'refused' in str(caught.value)
    assert sorted(path.name for path in packaged.iterdir()) == ['stimuli.csv']     # no image folder is left


def test_an_image_with_no_network_keeps_its_error(tmp_path, monkeypatch):
    import brainscore
    from botocore.exceptions import EndpointConnectionError
    _images_only(tmp_path, monkeypatch, _NoCredentials(), _NoNetwork())
    with pytest.raises(EndpointConnectionError):
        brainscore.load_stimulus_set('things-eeg2')

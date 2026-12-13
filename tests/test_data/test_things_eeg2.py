"""THINGS EEG2 packaging on a made-up source: the values and order are those of the source, a missing image is
refused before any EEG file is read."""
import zipfile

import numpy as np
import pytest

from brainscore.data.things_eeg2 import data
from brainscore.data.things_eeg2.data import sha256
from brainscore.data.things_eeg2.data_packaging.package import PARTICIPANTS, package

TRAIN = ['aardvark_01b.jpg', 'aardvark_02s.jpg', 'abacus_01b.jpg']
TEST = ['aircraft_carrier_06s.jpg', 'antelope_01b.jpg']


def make_source(folder, monkeypatch):
    """object_images/ and osf/ (image_metadata.npy and one zip per participant) with tiny made-up values, and their
    record in place of the OSF record."""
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
    record = {path.name: {'url': path.as_uri(), 'bytes': str(path.stat().st_size), 'sha256': sha256(path)}
              for path in (folder / 'osf').iterdir()}
    monkeypatch.setattr(data, 'osf_record', lambda: record)
    return folder


def test_the_packaged_trials_are_the_source_values_in_image_order(tmp_path, monkeypatch):
    source = make_source(tmp_path / 'source', monkeypatch)
    package(source, tmp_path / 'out', tmp_path / 'work', part='sub-02')
    import xarray as xr
    data = xr.open_dataarray(tmp_path / 'out' / 'sub-02' / 'sub-02_test.nc')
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


def test_a_missing_image_is_refused_before_any_eeg_file_is_read(tmp_path, monkeypatch):
    source = make_source(tmp_path / 'source', monkeypatch)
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


def test_one_package_call_then_the_loader_reads_the_images_at_the_one_place(tmp_path, monkeypatch):
    import shutil
    from brainscore.data import package_data
    from brainscore.data.things_eeg2.data import load_stimulus_set
    monkeypatch.setenv('BRAINSCORE_DATA_HOME', str(tmp_path / 'home'))
    source = make_source(tmp_path / 'source', monkeypatch)
    (tmp_path / 'home').mkdir()
    shutil.move(source / 'object_images', tmp_path / 'home' / 'things-images')   # the one place of the images
    package_data('things-eeg2', source=source)
    stimuli = load_stimulus_set()
    assert list(stimuli['stimulus_id']) == [name[:-4] for name in TRAIN + TEST]
    assert all(path.startswith(str(tmp_path / 'home' / 'things-images')) for path in stimuli['image_path'])


def test_the_command_names_the_images_command_when_the_images_are_missing(tmp_path, monkeypatch):
    import shutil
    from brainscore.data import package_data
    monkeypatch.setenv('BRAINSCORE_DATA_HOME', str(tmp_path / 'home'))
    source = make_source(tmp_path / 'source', monkeypatch)
    shutil.rmtree(source / 'object_images')
    with pytest.raises(FileNotFoundError, match='package things-images --accept-licence'):
        package_data('things-eeg2', source=source)


def test_a_part_is_packaged_by_package_data_and_read_by_the_loader(tmp_path, monkeypatch):
    import brainscore
    from brainscore.data import package_data
    from brainscore.data.things_eeg2 import data
    monkeypatch.setenv('BRAINSCORE_DATA_HOME', str(tmp_path / 'home'))
    monkeypatch.setattr(data, '_client', lambda: pytest.fail('a packaged part is read, not fetched'))
    source = make_source(tmp_path / 'source', monkeypatch)
    output = package_data('things-eeg2', source=source, part='sub-01')
    package_data('things-eeg2', source=source, part='sub-03')         # a second part is added
    assert (output / 'sub-01' / 'sub-01_training.nc').is_file() and (output / 'sub-03' / 'files.csv').is_file()
    assert not (output / 'sub-02').exists()
    trials = brainscore.load_dataset('things-eeg2', 'sub-03', 'test')
    assert trials.sizes['presentation'] == len(TEST) * 80 and trials.attrs['participant'] == 'sub-03'
    assert data.load_trials('sub-01', 'training').sizes['presentation'] == len(TRAIN) * 4


def test_a_part_file_of_another_participant_is_refused(tmp_path, monkeypatch):
    import shutil
    import brainscore
    from brainscore.data import package_data
    from brainscore.data.things_eeg2 import data
    monkeypatch.setenv('BRAINSCORE_DATA_HOME', str(tmp_path / 'home'))
    monkeypatch.setattr(data, '_client', lambda: pytest.fail('a packaged part is read, not fetched'))
    source = make_source(tmp_path / 'source', monkeypatch)
    output = package_data('things-eeg2', source=source, part='sub-01')
    package_data('things-eeg2', source=source, part='sub-02')
    shutil.copy(output / 'sub-02' / 'sub-02_test.nc', output / 'sub-01' / 'sub-01_test.nc')
    with pytest.raises(ValueError, match='sub-01_test.nc is not read: it is not the file that the build wrote'):
        brainscore.load_dataset('things-eeg2', 'sub-01', 'test')
    (output / 'sub-02' / 'sub-02_extra.nc').write_bytes(b'')         # not listed in build.json
    with pytest.raises(ValueError, match='does not list it'):
        data.packaged_file('sub-02_extra.nc')
    assert data.load_trials('sub-02', 'test').attrs['participant'] == 'sub-02'


def test_a_flat_file_of_another_participant_is_refused(tmp_path, monkeypatch):
    import shutil
    from brainscore.data import package_data
    from brainscore.data.things_eeg2 import data
    monkeypatch.setenv('BRAINSCORE_DATA_HOME', str(tmp_path / 'home'))
    monkeypatch.setattr(data, '_client', lambda: pytest.fail('a packaged file is read, not fetched'))
    source = make_source(tmp_path / 'source', monkeypatch)
    (tmp_path / 'home').mkdir()
    shutil.move(source / 'object_images', tmp_path / 'home' / 'things-images')
    output = package_data('things-eeg2', source=source)
    shutil.copy(output / 'sub-02_test.nc', output / 'sub-01_test.nc')
    with pytest.raises(ValueError, match='it is not the file that the build wrote'):
        data.load_trials('sub-01', 'test')
    (output / 'build.json').unlink()        # a file with no build record must be the hosted file
    with pytest.raises(ValueError, match='does not list it, and it is not the hosted file'):
        data.load_trials('sub-01', 'test')
    monkeypatch.setattr(data, '_hosted_sha256', lambda: {'sub-01_test.nc': sha256(output / 'sub-01_test.nc')})
    with pytest.raises(ValueError, match="holds the trials of 'sub-02', not of sub-01"):   # its participant too
        data.load_trials('sub-01', 'test')


@pytest.mark.parametrize('part, leftover', [(None, False), ('sub-01', False), ('sub-01', True)])
def test_the_command_that_a_refusal_names_runs_after_the_refusal(part, leftover, tmp_path, monkeypatch):
    import re
    import shlex
    import shutil
    import brainscore
    from brainscore import LoadError
    from brainscore.data import __main__ as command
    from brainscore.data.things_eeg2 import data
    home = tmp_path / 'home'
    home.mkdir()                                            # an empty data home
    monkeypatch.setenv('BRAINSCORE_DATA_HOME', str(home))
    monkeypatch.setattr(data, '_client', lambda unsigned=False: _Storage({}))
    monkeypatch.setattr(data, '_hosted_sha256', lambda: {'sub-01_test.nc': '0' * 64, 'stimuli.csv': '0' * 64})
    for load in (lambda: brainscore.load_dataset('things-eeg2', 'sub-01', 'test'),
                 lambda: brainscore.load_stimulus_set('things-eeg2')):
        with pytest.raises(LoadError, match='was refused') as caught:
            load()
    assert list(home.iterdir()) == []                       # no folder and no .part file is left
    if leftover:
        (home / 'packaged' / 'things-eeg2').mkdir(parents=True)     # the empty folder an older refusal left
    words = shlex.split(re.search(r'Build it locally with: (.+?) \(its README', str(caught.value)).group(1))
    assert words[:4] == ['python', '-m', 'brainscore.data', 'package']
    source = make_source(home / 'sources' / 'things-eeg2', monkeypatch)
    shutil.move(source / 'object_images', home / 'things-images')
    assert command.main(words[3:] + (['--part', part] if part else [])) == 0
    assert brainscore.load_dataset('things-eeg2', 'sub-01', 'test').attrs['participant'] == 'sub-01'


def test_a_given_source_file_that_is_not_the_recorded_one_is_refused(tmp_path, monkeypatch):
    source = make_source(tmp_path / 'source', monkeypatch)
    with zipfile.ZipFile(source / 'osf' / 'sub-01.zip', 'a') as archive:
        archive.writestr('sub-01/extra.npy', b'one more file')
    with pytest.raises(RuntimeError, match='sub-01.zip: sha256 .* not the recorded'):
        package(source, tmp_path / 'out', tmp_path / 'work', part='sub-01')
    assert not (tmp_path / 'out' / 'sub-01').exists()


def _home(tmp_path, monkeypatch):
    """An empty data home with the made-up source at its default place and the images at the one place."""
    import shutil
    home = tmp_path / 'home'
    home.mkdir()
    monkeypatch.setenv('BRAINSCORE_DATA_HOME', str(home))
    source = make_source(home / 'sources' / 'things-eeg2', monkeypatch)
    shutil.move(source / 'object_images', home / 'things-images')
    return home


def test_a_file_overwritten_in_place_with_its_time_kept_is_refused_on_the_next_load(tmp_path, monkeypatch):
    import os
    import shutil
    import time
    import types
    from brainscore.data import package_data
    _home(tmp_path, monkeypatch)
    monkeypatch.setattr(data, '_client', lambda: pytest.fail('a packaged file is read, not fetched'))
    output = package_data('things-eeg2')
    monkeypatch.setattr(data, 'time', types.SimpleNamespace(time_ns=lambda: time.time_ns() + 10 ** 10),
                        raising=False)          # the change time of the built files is settled
    path = output / 'sub-01_test.nc'
    with data.load_trials('sub-01', 'test') as trials:      # its sha1 result is kept
        changed = trials.load()
    changed[0, 0, 0] = 500.0                                # the same participant and size, one other value
    changed.to_netcdf(tmp_path / 'changed.nc')
    assert (tmp_path / 'changed.nc').stat().st_size == path.stat().st_size
    before = path.stat()
    shutil.copy2(tmp_path / 'changed.nc', path)             # in place: the same inode
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    after = path.stat()
    assert (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns) == (
        before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
    with pytest.raises(ValueError, match='it is not the file that the build wrote'):
        data.load_trials('sub-01', 'test')


def test_a_hosted_file_at_the_flat_place_of_a_build_is_read_on_each_load(tmp_path, monkeypatch):
    import shutil
    import brainscore
    import xarray as xr
    from brainscore.data import package_data
    _home(tmp_path, monkeypatch)
    output = package_data('things-eeg2')
    path = output / 'sub-01_test.nc'
    with xr.open_dataarray(path) as built:
        expected = built.load()
    copy = expected.copy()
    copy.attrs['copy'] = 'hosted'                           # the same values in other container bytes
    copy.to_netcdf(tmp_path / 'hosted.nc')
    assert sha256(tmp_path / 'hosted.nc') != sha256(path)
    path.unlink()
    storage = _Storage({f'{data.HOSTED}/packaged/sub-01_test.nc': (tmp_path / 'hosted.nc').read_bytes()})
    monkeypatch.setattr(data, '_client', lambda: storage)
    monkeypatch.setattr(data, '_hosted_sha256', lambda: {'sub-01_test.nc': sha256(tmp_path / 'hosted.nc')})
    for _ in range(2):                                      # fetched, then read where it is
        with brainscore.load_dataset('things-eeg2', 'sub-01', 'test') as trials:
            assert np.array_equal(trials.values, expected.values)
    assert storage.asked == [f'{data.HOSTED}/packaged/sub-01_test.nc']
    shutil.copy(output / 'sub-02_test.nc', path)   # neither record
    with pytest.raises(ValueError, match='it is not the file that the build wrote'):
        data.load_trials('sub-01', 'test')


def test_after_a_part_the_refusal_of_another_part_names_its_command_and_that_command_runs(tmp_path, monkeypatch):
    import re
    import shlex
    import brainscore
    from brainscore import LoadError
    from brainscore.data import __main__ as command
    _home(tmp_path, monkeypatch)
    assert command.main(['package', 'things-eeg2', '--part', 'sub-01']) == 0
    monkeypatch.setattr(data, '_client', lambda unsigned=False: _Storage({}))
    with pytest.raises(LoadError, match='was refused') as caught:
        brainscore.load_dataset('things-eeg2', 'sub-02', 'test')
    named = re.search(r'Build it locally with: (.+?) \(its README', str(caught.value)).group(1)
    assert named == 'python -m brainscore.data package things-eeg2 --part sub-02'
    assert command.main(shlex.split(named)[3:]) == 0
    assert brainscore.load_dataset('things-eeg2', 'sub-02', 'test').attrs['participant'] == 'sub-02'


@pytest.mark.parametrize('whole', [False, True])
def test_a_listed_part_whose_file_is_moved_away_is_built_again_by_the_named_command(whole, tmp_path, monkeypatch,
                                                                                    capsys):
    import json
    import re
    import shlex
    from brainscore.data import __main__ as command
    home = _home(tmp_path, monkeypatch)
    monkeypatch.setattr(data, '_client', lambda unsigned=False: _Storage({}))
    assert command.main(['package', 'things-eeg2'] + ([] if whole else ['--part', 'sub-01'])) == 0
    output = home / 'packaged' / 'things-eeg2'
    path = output / ('sub-01_test.nc' if whole else 'sub-01/sub-01_test.nc')
    path.write_bytes(path.read_bytes()[::-1])               # changed after the build
    with pytest.raises(ValueError, match='it is not the file that the build wrote') as caught:
        data.load_trials('sub-01', 'test')
    named = re.search(r'then run `(.+?)`', str(caught.value)).group(1)
    assert named == 'python -m brainscore.data package things-eeg2 --part sub-01'
    path.rename(tmp_path / 'moved.nc')                      # as the refusal says
    assert command.main(shlex.split(named)[3:]) == 0
    assert 'is built again' in capsys.readouterr().out
    with data.load_trials('sub-01', 'test') as trials:
        assert trials.attrs['participant'] == 'sub-01'
    assert json.loads((output / 'build.json').read_text()).get('parts') == (None if whole else ['sub-01'])
    assert command.main(shlex.split(named)[3:]) == 0
    assert 'nothing to do' in capsys.readouterr().out


def test_a_failed_command_leaves_an_empty_folder_as_it_found_it(tmp_path, monkeypatch):
    import shutil
    from brainscore.data import package_data
    monkeypatch.setenv('BRAINSCORE_DATA_HOME', str(tmp_path / 'home'))
    source = make_source(tmp_path / 'source', monkeypatch)
    shutil.rmtree(source / 'object_images')                 # the command fails
    given, default = tmp_path / 'given', tmp_path / 'home' / 'packaged' / 'things-eeg2'
    given.mkdir()
    default.mkdir(parents=True)
    for output in (given, None):
        with pytest.raises((FileExistsError, FileNotFoundError)):
            package_data('things-eeg2', source=source, output=output)
    assert given.is_dir() and default.is_dir()

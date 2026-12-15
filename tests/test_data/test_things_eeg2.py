"""THINGS EEG2 packaging on a made-up source: the values and order are those of the source, a missing image is
refused before any EEG file is read."""
import hashlib
import io
import zipfile

import numpy as np
import pytest

from brainscore.data.things_eeg2 import data as things_eeg2_data
from brainscore.data.things_eeg2.data_packaging.package import PARTICIPANTS, fetch, package

TRAIN = ['aardvark_01b.jpg', 'aardvark_02s.jpg', 'abacus_01b.jpg']
TEST = ['aircraft_carrier_06s.jpg', 'antelope_01b.jpg']
PINNED = {}     # the OSF record of the made-up source files of a test: file name to its row


@pytest.fixture(autouse=True)
def pinned(monkeypatch):
    """The OSF record of the script: the bytes and sha256 of the made-up source files that ``make_source`` wrote."""
    PINNED.clear()
    monkeypatch.setattr(things_eeg2_data, 'osf_record', lambda: dict(PINNED))
    return PINNED


def make_source(folder):
    """object_images/ and osf/ (image_metadata.npy and one zip per participant) with tiny made-up values; the
    osf/ files are the pinned OSF record of the test."""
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
    for path in (folder / 'osf').iterdir():
        PINNED[path.name] = {'url': path.as_uri(), 'bytes': str(path.stat().st_size),
                             'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    return folder


def things_images(home, source):
    """The things-images place of ``home`` as its build leaves it: the made-up images of ``source`` and a build.json
    that lists them."""
    import json
    import shutil
    from brainscore_core.supported_data_standards import sha1_hash
    images = home / 'things-images'
    shutil.copytree(source / 'object_images', images)
    files = {path.relative_to(images).as_posix(): {'bytes': path.stat().st_size, 'sha1': sha1_hash(path)}
             for path in images.rglob('*') if path.is_file()}
    (images / 'build.json').write_text(json.dumps({'name': 'things-images', 'files': files}))
    return images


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
    monkeypatch.setenv('BRAINSCORE_DATA_HOME', str(tmp_path / 'home'))
    hosted = tmp_path / 'home' / 'hosted' / 'things-eeg2'
    good = b'stimuli'
    monkeypatch.setattr(data, '_hosted_sha256', lambda: {'stimuli.csv': hashlib.sha256(good).hexdigest(),
                                                          'files.csv': hashlib.sha256(b'other').hexdigest()})
    storage = _Storage({f'{data.HOSTED}/packaged/stimuli.csv': good,
                        f'{data.HOSTED}/packaged/files.csv': b'changed'})
    monkeypatch.setattr(data, '_client', lambda: storage)
    assert data.packaged_file('stimuli.csv', tmp_path) == hosted / 'stimuli.csv'
    assert (hosted / 'stimuli.csv').read_bytes() == good
    data.packaged_file('stimuli.csv', tmp_path)                     # read where it is: no second fetch
    assert storage.asked == [f'{data.HOSTED}/packaged/stimuli.csv']
    with pytest.raises(ValueError, match='sha256'):
        data.packaged_file('files.csv', tmp_path)
    assert not (hosted / 'files.csv').exists()
    monkeypatch.setattr(data, '_hosted_sha256', lambda: {'sub-01_test.nc': '0' * 64})
    with pytest.raises(LoadError, match='python -m brainscore.data package things-eeg2') as caught:
        brainscore.load_dataset('things-eeg2', 'sub-01', 'test', root=tmp_path)
    assert 'the request for its neural or behavioral data was refused' in str(caught.value)
    assert not (hosted / 'sub-01_test.nc.part').exists() and sorted(p.name for p in tmp_path.iterdir()) == ['home']


@pytest.mark.parametrize('refused', ['sub-01_test.nc', 'stimuli.csv'])
def test_the_command_that_a_refusal_names_runs_after_the_refusal(refused, tmp_path, monkeypatch):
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
    assert not (home / 'packaged').exists()         # a refused read writes nothing where the local build goes
    words = shlex.split(re.search(r'Build it locally with: (.+?) \(its README', str(caught.value)).group(1))
    assert words[:4] == ['python', '-m', 'brainscore.data', 'package']
    source = make_source(home / 'sources' / 'things-eeg2')
    things_images(home, source)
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


class _NoCredentials:
    """A stand-in of the signed S3 client of a user with no AWS credentials."""

    def download_file(self, bucket, key, path):
        from botocore.exceptions import NoCredentialsError
        raise NoCredentialsError()


class _NoNetwork:
    def download_file(self, bucket, key, path):
        from botocore.exceptions import EndpointConnectionError
        raise EndpointConnectionError(endpoint_url='https://brainscore-storage.s3.amazonaws.com')


def test_a_public_file_loads_with_no_credentials_and_no_network_keeps_its_error(tmp_path, monkeypatch):
    from botocore.exceptions import EndpointConnectionError
    from brainscore.data.things_eeg2 import data
    monkeypatch.setenv('BRAINSCORE_DATA_HOME', str(tmp_path / 'home'))
    storage = _hosted(monkeypatch, {'stimuli.csv': b'table', 'files.csv': b'files'})
    monkeypatch.setattr(data, '_client', lambda unsigned=False: storage if unsigned else _NoCredentials())
    assert data.packaged_file('stimuli.csv').read_bytes() == b'table'
    monkeypatch.setattr(data, '_client', lambda unsigned=False: _NoNetwork() if unsigned else _NoCredentials())
    with pytest.raises(EndpointConnectionError):
        data.packaged_file('files.csv')


def test_the_images_are_read_at_the_one_place_and_a_missing_one_names_the_images_command(built, tmp_path,
                                                                                        monkeypatch):
    import shutil
    from brainscore.data import local
    from brainscore.data.things_eeg2 import data
    storage = _hosted(monkeypatch, {})
    with pytest.raises(local.LocalDataMissing, match='run `python -m brainscore.data package things-images '
                                                     '--accept-licence`'):
        data.load_stimulus_set()
    images = tmp_path / 'home' / 'things-images'
    shutil.copytree(tmp_path / 'source' / 'object_images', images)
    stimuli = data.load_stimulus_set()
    assert stimuli['image_path'].tolist()[0] == str(images / 'aardvark' / 'aardvark_01b.jpg')
    (images / 'abacus' / 'abacus_01b.jpg').write_bytes(b'other')
    with pytest.raises(ValueError, match='1 of 5 images differ'):
        data.load_stimulus_set()
    assert storage.asked == [] and not (tmp_path / 'home' / 'hosted').exists()


def test_without_source_the_images_come_from_the_things_images_place_and_not_the_default_source(tmp_path,
                                                                                               monkeypatch):
    import json
    import pandas as pd
    from brainscore.data import package_data
    monkeypatch.setenv('BRAINSCORE_DATA_HOME', str(tmp_path / 'home'))
    source = make_source(tmp_path / 'home' / 'sources' / 'things-eeg2')     # the default source folder
    with pytest.raises(FileNotFoundError, match='package things-images --accept-licence'):
        package_data('things-eeg2', part='sub-01')
    assert not (tmp_path / 'home' / 'packaged' / 'things-eeg2').exists()
    things_images(tmp_path / 'home', source)
    (source / 'object_images' / 'abacus' / 'abacus_01b.jpg').write_bytes(b'an old copy')   # not read
    default = package_data('things-eeg2', part='sub-01')
    table = pd.read_csv(default / 'stimuli.csv').set_index('stimulus_id')
    assert table.loc['abacus_01b', 'sha256'] == hashlib.sha256(b'abacus_01b.jpg').hexdigest()
    assert 'not verified' not in json.loads((default / 'build.json').read_text())
    given = make_source(tmp_path / 'given')
    (given / 'object_images' / 'abacus' / 'abacus_01b.jpg').unlink()       # a given source is read
    with pytest.raises(FileNotFoundError, match='abacus/abacus_01b.jpg'):
        package_data('things-eeg2', part='sub-02', source=given)


def test_images_of_a_given_source_are_recorded_as_not_verified(tmp_path, monkeypatch, capsys):
    import json
    from brainscore.data import package_data
    monkeypatch.setenv('BRAINSCORE_DATA_HOME', str(tmp_path / 'home'))
    source = make_source(tmp_path / 'source')
    default = package_data('things-eeg2', source=source, part='sub-01')
    line = (f'the images of {source / "object_images"}: a source given by the user; no pinned record checks them, '
            'so stimuli.csv records their sha256 as they are')
    assert json.loads((default / 'build.json').read_text())['not verified'] == [line]
    assert f'Not verified: {line}' in capsys.readouterr().out
    assert not (default / '.not-verified').exists()


def test_a_source_file_that_is_not_the_one_osf_states_is_refused_before_it_is_read(tmp_path):
    source = make_source(tmp_path / 'source')
    with zipfile.ZipFile(source / 'osf' / 'sub-01.zip', 'a') as archive:
        archive.writestr('extra.txt', 'one more member')
    with pytest.raises(RuntimeError, match='sub-01.zip: sha256 .* not the recorded'):
        package(source, tmp_path / 'out', tmp_path / 'work', part='sub-01')
    assert not (tmp_path / 'out' / 'sub-01_test.nc').exists()

def _hosted(monkeypatch, files):
    """A hosted copy that holds ``files`` (name: bytes), which the pinned sha256 list names; its request log."""
    import hashlib
    from brainscore.data.things_eeg2 import data
    monkeypatch.setattr(data, '_hosted_sha256', lambda: {name: hashlib.sha256(value).hexdigest()
                                                          for name, value in files.items()})
    storage = _Storage({f'{data.HOSTED}/packaged/{name}': value for name, value in files.items()})
    monkeypatch.setattr(data, '_client', lambda unsigned=False: storage)
    return storage


def _state(folder):
    """Each file under ``folder``: its modification time and bytes."""
    return {path.relative_to(folder).as_posix(): (path.stat().st_mtime_ns, path.read_bytes())
            for path in sorted(folder.rglob('*')) if path.is_file()}


@pytest.fixture
def built(tmp_path, monkeypatch):
    """A data home with a whole local build of the made-up source; its local build folder."""
    from brainscore.data import package_data
    monkeypatch.setenv('BRAINSCORE_DATA_HOME', str(tmp_path / 'home'))
    package_data('things-eeg2', source=make_source(tmp_path / 'source'))
    return tmp_path / 'home' / 'packaged' / 'things-eeg2'


@pytest.mark.parametrize('answer', ['file', 'refusal'])
def test_a_fetch_with_a_local_build_present_writes_only_to_the_hosted_folder(answer, tmp_path, monkeypatch):
    from botocore.exceptions import ClientError
    from brainscore.data import package_data
    from brainscore.data.things_eeg2 import data
    monkeypatch.setenv('BRAINSCORE_DATA_HOME', str(tmp_path / 'home'))
    built = package_data('things-eeg2', source=make_source(tmp_path / 'source'), part='sub-01')   # sub-02 is hosted
    before = _state(built)
    storage = _hosted(monkeypatch, {'sub-02_test.nc': b'hosted trials'})
    if answer == 'refusal':
        storage.files.clear()
        with pytest.raises(ClientError):
            data.packaged_file('sub-02_test.nc')
        assert list((built.parent.parent / 'hosted' / 'things-eeg2').iterdir()) == []
    else:
        for _ in range(2):                          # two reads: the second reads the same file, with no request
            assert data.packaged_file('sub-02_test.nc') == built.parent.parent / 'hosted' / 'things-eeg2' / \
                'sub-02_test.nc'
        assert storage.asked == [f'{data.HOSTED}/packaged/sub-02_test.nc']
    assert _state(built) == before


def test_a_part_writes_the_flat_files_and_build_json_lists_the_files_of_each_part(tmp_path, monkeypatch):
    import json
    from brainscore.data import package_data
    from brainscore.data.things_eeg2 import data
    monkeypatch.setenv('BRAINSCORE_DATA_HOME', str(tmp_path / 'home'))
    source = make_source(tmp_path / 'source')
    default = tmp_path / 'home' / 'packaged' / 'things-eeg2'
    for part in ('sub-01', 'sub-02'):
        assert package_data('things-eeg2', source=source, part=part) == default
    record = json.loads((default / 'build.json').read_text())
    assert record['parts'] == ['sub-01', 'sub-02']
    assert sorted(path.name for path in default.iterdir()) == ['build.json', 'files.csv', 'stimuli.csv',
                                                               'sub-01_test.nc', 'sub-01_training.nc',
                                                               'sub-02_test.nc', 'sub-02_training.nc']
    assert {file: entry.get('part') for file, entry in record['files'].items()} == {
        'files.csv': None, 'stimuli.csv': None, 'sub-01_test.nc': 'sub-01', 'sub-01_training.nc': 'sub-01',
        'sub-02_test.nc': 'sub-02', 'sub-02_training.nc': 'sub-02'}
    _hosted(monkeypatch, {})                        # nothing is asked of the hosted copy
    assert data.load_trials('sub-02', 'test').attrs['participant'] == 'sub-02'
    assert data.packaged_file('stimuli.csv') == default / 'stimuli.csv'
    assert len((default / 'stimuli.csv').read_text().splitlines()) == 1 + len(TRAIN) + len(TEST)


def test_after_a_hosted_fetch_the_part_command_of_a_refused_file_runs(tmp_path, monkeypatch):
    from botocore.exceptions import ClientError
    from brainscore.data import package_data
    from brainscore.data.things_eeg2 import data
    monkeypatch.setenv('BRAINSCORE_DATA_HOME', str(tmp_path / 'home'))
    source = make_source(tmp_path / 'source')
    storage = _hosted(monkeypatch, {'stimuli.csv': b'hosted table', 'sub-01_test.nc': b'x'})
    del storage.files[f'{data.HOSTED}/packaged/sub-01_test.nc']
    assert data.packaged_file('stimuli.csv').read_bytes() == b'hosted table'
    with pytest.raises(ClientError):
        data.packaged_file('sub-01_test.nc')
    package_data('things-eeg2', source=source, part='sub-01')
    assert data.load_trials('sub-01', 'test').attrs['participant'] == 'sub-01'


@pytest.mark.parametrize('state', ['absent', 'another part'])
def test_the_command_that_a_refusal_of_a_part_file_names_runs_in_each_state_of_the_output(state, tmp_path,
                                                                                         monkeypatch):
    import re
    import brainscore
    from brainscore import LoadError
    from brainscore.data import __main__ as command
    from brainscore.data import package_data
    home = tmp_path / 'home'
    monkeypatch.setenv('BRAINSCORE_DATA_HOME', str(home))
    source = make_source(home / 'sources' / 'things-eeg2')
    things_images(home, source)
    if state == 'another part':
        package_data('things-eeg2', part='sub-02')
    _hosted(monkeypatch, {'sub-01_test.nc': b'private'}).files.clear()       # every hosted request is refused
    with pytest.raises((LoadError, ValueError)) as caught:
        brainscore.load_dataset('things-eeg2', 'sub-01', 'test')
    found = re.search(r'(python -m brainscore\.data package [^`(]+?)(?: \(|`)', str(caught.value)).group(1)
    assert found == 'python -m brainscore.data package things-eeg2 --part sub-01'
    assert command.main(found.split()[3:]) == 0
    assert brainscore.load_dataset('things-eeg2', 'sub-01', 'test').attrs['participant'] == 'sub-01'


@pytest.mark.parametrize('second', ['succeeds', 'fails'])
def test_two_parallel_fetches_of_one_file_each_use_their_own_temporary_file(second, tmp_path, monkeypatch):
    import threading
    from brainscore.data.things_eeg2 import data
    monkeypatch.setenv('BRAINSCORE_DATA_HOME', str(tmp_path / 'home'))
    hosted = tmp_path / 'home' / 'hosted' / 'things-eeg2'
    storage = _hosted(monkeypatch, {'stimuli.csv': b'hosted table'})
    both = threading.Barrier(2, timeout=10)         # both calls are in their download at once, in any order
    download, temporary = storage.download_file, []

    def downloading(bucket, key, path):
        temporary.append(path)
        both.wait()
        download(bucket, key, path)
        if second == 'fails' and threading.current_thread().name == 'second':
            raise OSError('the connection of the second call broke')
    storage.download_file = downloading
    results = {}

    def read(name):
        try:
            results[name] = data.packaged_file('stimuli.csv').read_bytes()
        except OSError as error:
            results[name] = error
    threads = [threading.Thread(target=read, args=(name,), name=name) for name in ('first', 'second')]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
    assert len(set(temporary)) == 2 and results['first'] == b'hosted table'
    assert results['second'] == b'hosted table' if second == 'succeeds' else isinstance(results['second'], OSError)
    assert sorted(path.name for path in hosted.iterdir()) == ['stimuli.csv']
    assert (hosted / 'stimuli.csv').read_bytes() == b'hosted table'


def test_a_given_source_that_is_the_default_source_folder_gives_the_images(tmp_path, monkeypatch, capsys):
    # The user gives --source, so its object_images folder is read, at any path.
    import json
    from brainscore.data import package_data
    home = tmp_path / 'home'
    monkeypatch.setenv('BRAINSCORE_DATA_HOME', str(home))
    monkeypatch.setenv('BRAINIO_HOME', str(tmp_path / 'brainio'))
    source = make_source(home / 'sources' / 'things-eeg2')
    default = package_data('things-eeg2', source=source, part='sub-01')       # no things-images build
    assert json.loads((default / 'build.json').read_text())['not verified']
    assert f'Not verified: the images of {source / "object_images"}' in capsys.readouterr().out


URL = 'https://osf.example/made-up.zip'
CONTENT = bytes(range(256)) * 4
FROM_300 = {'Content-Range': f'bytes 300-{len(CONTENT) - 1}/{len(CONTENT)}'}     # a 206 answer from byte 300


class _Response(io.BytesIO):
    """A made-up HTTP response: ``body`` with ``status`` and ``headers``; ``fail`` is raised once the body is read."""

    def __init__(self, body, status=200, fail=None, headers=None):
        super().__init__(body)
        self.status, self.fail, self.headers = status, fail, headers or {}

    def read(self, size=-1):
        chunk = super().read(size)
        if not chunk and self.fail is not None:
            raise self.fail
        return chunk


@pytest.fixture
def waits(monkeypatch):
    """The waits of ``fetch`` between attempts, recorded in place of a real wait."""
    import time
    waited = []
    monkeypatch.setattr(time, 'sleep', waited.append)
    return waited


def _served(monkeypatch, answers, content=CONTENT):
    """The OSF record names ``content``; each request gets the next answer (a response, or an error raised); the
    ``Range`` header of each request is logged."""
    import urllib.request
    PINNED['made-up.zip'] = {'url': URL, 'bytes': str(len(content)), 'sha256': hashlib.sha256(content).hexdigest()}
    ranges, answers = [], list(answers)

    def urlopen(request, timeout):
        ranges.append(request.get_header('Range'))
        assert answers, 'more requests than the test serves'
        answer = answers.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        return answer
    monkeypatch.setattr(urllib.request, 'urlopen', urlopen)
    return ranges


def _fetched(tmp_path):
    read = []
    path = fetch('made-up.zip', tmp_path / 'source', tmp_path / 'work', read)
    return path, read


def test_a_download_that_ends_early_with_no_exception_is_continued_with_a_range(tmp_path, monkeypatch, capsys,
                                                                                waits):
    ranges = _served(monkeypatch, [_Response(CONTENT[:300]), _Response(CONTENT[300:], status=206, headers=FROM_300)])
    path, read = _fetched(tmp_path)
    assert path.read_bytes() == CONTENT and ranges == [None, 'bytes=300-']
    assert read == [('made-up.zip', URL, len(CONTENT), hashlib.sha256(CONTENT).hexdigest())]
    assert capsys.readouterr().out == f'made-up.zip: the download ended at 300 of {len(CONTENT)} bytes; it continues ' \
                                      'from byte 300\n'
    assert waits == []                                           # no wait after an attempt that added bytes


def test_a_cut_download_with_an_http_error_is_continued_from_the_bytes_it_wrote(tmp_path, monkeypatch, waits):
    import http.client
    ranges = _served(monkeypatch, [_Response(CONTENT[:300], fail=http.client.IncompleteRead(b'')),
                                   OSError('connection reset'), _Response(CONTENT[300:], status=206, headers=FROM_300)])
    path, _ = _fetched(tmp_path)
    assert path.read_bytes() == CONTENT and ranges == [None, 'bytes=300-', 'bytes=300-'] and waits == [5]


def test_a_server_that_ignores_the_range_starts_the_file_again(tmp_path, monkeypatch, capsys, waits):
    ranges = _served(monkeypatch, [_Response(CONTENT[:300]), _Response(CONTENT, status=200)])
    path, _ = _fetched(tmp_path)
    assert path.read_bytes() == CONTENT and ranges == [None, 'bytes=300-'] and waits == []
    assert 'the server ignored the range, so the file starts again from byte 0' in capsys.readouterr().out


def test_a_server_that_ignores_the_range_and_cuts_at_the_same_byte_stops_after_three_attempts(tmp_path, monkeypatch,
                                                                                              capsys, waits):
    ranges = _served(monkeypatch, [_Response(CONTENT[:300]) for _ in range(10)])
    with pytest.raises(RuntimeError, match='stopped at 300 of 1024 bytes: 3 attempts in a row added no byte'):
        _fetched(tmp_path)
    assert ranges == [None] + ['bytes=300-'] * 3 and waits == [5, 20]
    assert 'continues' not in capsys.readouterr().out


def test_three_attempts_in_a_row_with_no_new_byte_stop_with_the_bytes_received(tmp_path, monkeypatch, waits):
    import urllib.error
    ranges = _served(monkeypatch, [_Response(CONTENT[:300]), _Response(b'', status=206, headers=FROM_300),
                                   OSError('timed out'),
                                   urllib.error.HTTPError(URL, 503, 'unavailable', {}, None)])
    with pytest.raises(RuntimeError) as stopped:
        _fetched(tmp_path)
    assert (f'download of made-up.zip from {URL} into {tmp_path / "work" / "made-up.zip"} stopped at 300 of '
            f'{len(CONTENT)} bytes: 3 attempts in a row added no byte') in str(stopped.value)
    assert ranges == [None] + ['bytes=300-'] * 3 and waits == [5, 20]


def test_a_full_size_file_with_wrong_bytes_is_refused_after_one_request(tmp_path, monkeypatch, waits):
    ranges = _served(monkeypatch, [_Response(CONTENT[::-1])])
    with pytest.raises(RuntimeError, match='made-up.zip: sha256 .* not the recorded'):
        _fetched(tmp_path)
    assert ranges == [None]


def test_a_range_past_the_end_that_proves_no_size_starts_the_file_again(tmp_path, monkeypatch, waits):
    import urllib.error
    ranges = _served(monkeypatch, [_Response(CONTENT[:300]),
                                   urllib.error.HTTPError(URL, 416, 'range not satisfiable', {}, None),
                                   _Response(CONTENT[::-1])])
    with pytest.raises(RuntimeError, match='made-up.zip: sha256 .* not the recorded'):
        _fetched(tmp_path)
    assert ranges == [None, 'bytes=300-', None]

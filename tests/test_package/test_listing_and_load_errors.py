"""Listing every model and benchmark, and readable reasons when one cannot load."""
import urllib.error

import pytest

import brainscore
from brainscore import LoadError, _explained

pytestmark = pytest.mark.unit


def test_listing_covers_every_codebase_without_loading():
    models = brainscore.list_models()
    assert list(models.columns) == ['identifier', 'source']
    assert {'unified', 'vision', 'language'} <= set(models['source'])
    assert 'clip-vit-b-32' in set(models['identifier'])
    assert models['identifier'].is_unique
    assert {'unified', 'vision'} <= set(brainscore.list_benchmarks()['source'])


def _raise_inside(error, files='weights'):
    with pytest.raises(LoadError) as caught, _explained('some-model', 'vision', files):
        raise error
    return str(caught.value)


def test_missing_weights_say_so_and_who_to_tell():
    message = _raise_inside(urllib.error.HTTPError('https://x/w.pth', 404, 'Not Found', {}, None))
    assert 'weights are no longer at the address' in message
    assert 'not your setup' in message and 'github.com/brain-score/vision/issues' in message


def test_missing_weights_are_found_through_wrapping_errors():
    try:
        try:
            raise urllib.error.HTTPError('https://x/w.pth', 404, 'Not Found', {}, None)
        except urllib.error.HTTPError as gone:
            raise RuntimeError('could not build model') from gone
    except RuntimeError as wrapped:
        assert 'no longer at the address' in _raise_inside(wrapped)


def test_s3_missing_key_counts_as_gone():
    class ClientError(Exception):
        response = {'Error': {'Code': 'NoSuchKey'}}
    assert 'data are no longer' in _raise_inside(ClientError('missing'), files='data')


def _forbidden(*args, credentials=False, **kwargs):
    """A stand-in for core's brainio fetch of a private file: a signed try (no credentials, or
    credentials with no read access: 403), then an unsigned try (403); it raises both."""
    from botocore.exceptions import ClientError, NoCredentialsError
    forbidden = ClientError({'Error': {'Code': '403', 'Message': 'Forbidden'}}, 'HeadObject')
    try:
        raise forbidden if credentials else NoCredentialsError()
    except Exception as signed:
        try:
            raise ClientError({'Error': {'Code': '403', 'Message': 'Forbidden'}}, 'HeadObject')
        except Exception as unsigned:
            raise Exception([signed, unsigned])


@pytest.mark.parametrize('credentials', [False, True])
def test_a_refused_request_of_an_old_plugin_is_private_not_gone(credentials):
    message = _raise_inside(_raise_from(lambda: _forbidden(credentials=credentials)), files='data')
    assert "the request for its data was refused" in message and 'so the file is private' in message
    assert 'no longer' not in message and 'packaging script of its data folder' in message


def _core_fetch(signed, unsigned):
    """What core's brainio fetch raises when its signed and its unsigned try both fail."""
    try:
        raise signed
    except Exception as first:
        try:
            raise unsigned
        except Exception as second:
            raise Exception([first, second])


def test_a_refusal_alone_counts_as_private_not_a_missing_credential_or_network():
    from botocore.exceptions import ClientError, EndpointConnectionError, NoCredentialsError
    from brainscore import _private
    refused = ClientError({'Error': {'Code': '403', 'Message': 'Forbidden'}}, 'HeadObject')
    offline = EndpointConnectionError(endpoint_url='https://s3.amazonaws.com/x')
    assert _private(_raise_from(lambda: _core_fetch(NoCredentialsError(), refused)))
    assert not _private(NoCredentialsError())
    assert not _private(_raise_from(lambda: _core_fetch(NoCredentialsError(), offline)))
    for error in (NoCredentialsError(), _raise_from(lambda: _core_fetch(NoCredentialsError(), offline))):
        with pytest.raises(type(error)), _explained('things-eeg2', 'unified', 'neural or behavioral data'):
            raise error                     # a unified load keeps the error: it is not a private file
    with pytest.raises(Exception) as caught, _explained('some-data', 'vision', 'data'):
        raise _raise_from(lambda: _core_fetch(NoCredentialsError(), offline))
    assert not isinstance(caught.value, LoadError)          # neither "private" nor "gone"


def test_a_things_eeg2_file_without_credentials_is_asked_unsigned_and_a_refusal_reads_as_private(tmp_path,
                                                                                                    monkeypatch):
    from botocore.exceptions import ClientError, NoCredentialsError
    from brainscore.data.things_eeg2 import data
    asked = []

    class Client:
        def __init__(self, unsigned):
            self.unsigned = unsigned

        def download_file(self, bucket, key, path):
            asked.append(self.unsigned)
            if not self.unsigned:
                raise NoCredentialsError()
            raise ClientError({'Error': {'Code': '403', 'Message': 'Forbidden'}}, 'HeadObject')
    monkeypatch.setattr(data, '_client', lambda unsigned=False: Client(unsigned))
    monkeypatch.setattr(data, '_hosted_sha256', lambda: {'sub-01_test.nc': '0' * 64})
    with pytest.raises(LoadError, match='was refused .* package things-eeg2'):
        brainscore.load_dataset('things-eeg2', 'sub-01', 'test', root=tmp_path)
    assert asked == [False, True]


def test_a_public_things_eeg2_file_loads_without_credentials(tmp_path, monkeypatch):
    import hashlib
    from pathlib import Path
    from botocore.exceptions import NoCredentialsError
    from brainscore.data.things_eeg2 import data
    content = b'public bytes'
    asked = []

    class Client:
        def __init__(self, unsigned):
            self.unsigned = unsigned

        def download_file(self, bucket, key, path):
            asked.append(self.unsigned)
            if not self.unsigned:
                raise NoCredentialsError()
            Path(path).write_bytes(content)
    monkeypatch.setattr(data, '_client', lambda unsigned=False: Client(unsigned))
    monkeypatch.setattr(data, '_hosted_sha256', lambda: {'sub-01_test.nc': hashlib.sha256(content).hexdigest()})
    path = data.packaged_file('sub-01_test.nc', root=tmp_path)
    assert path.read_bytes() == content and asked == [False, True]


def _raise_from(call):
    try:
        call()
    except Exception as error:
        return error


@pytest.mark.parametrize('credentials', [False, True])
def test_a_refused_unified_file_names_its_part_and_the_local_build(monkeypatch, credentials):
    from functools import partial
    from brainscore.data.lebel2023 import hosted
    monkeypatch.setattr(hosted, '_fetch', partial(_forbidden, credentials=credentials))
    with pytest.raises(LoadError) as caught:
        brainscore.load_dataset('LeBel2023-UTS03')
    assert str(caught.value).startswith("'LeBel2023-UTS03' can't load: the request for its neural or behavioral "
                                        "data was refused")
    assert 'python -m brainscore.data package lebel2023' in str(caught.value)
    with pytest.raises(LoadError, match="'LeBel2023-UTS03-words' can't load: the request for its stimulus set "
                                        "was refused .*package lebel2023"):
        brainscore.load_stimulus_set('LeBel2023-UTS03-words')


def test_a_refused_file_with_no_packaging_script_says_so(monkeypatch):
    from brainscore_core.supported_data_standards.brainio import s3
    monkeypatch.setattr(s3, 'load_stimulus_set_from_s3', _forbidden)
    with pytest.raises(LoadError) as caught:
        brainscore.load_stimulus_set('Yeatman2021')
    assert 'the request for its stimulus set was refused' in str(caught.value)
    assert 'the data folder has no packaging script for it yet: No public source is known' in str(caught.value)


def test_missing_package_names_it_and_the_next_step():
    message = _raise_inside(ModuleNotFoundError("No module named 'timm'", name='timm'))
    assert "needs the package 'timm'" in message and 'BS_INSTALL_DEPENDENCIES' in message


def test_dependency_conflict_keeps_the_plugin_explanation():
    from brainscore_core.plugin_management.import_plugin import PluginDependencyError
    assert _raise_inside(PluginDependencyError('conflict explained')) == 'conflict explained'


def test_other_errors_pass_through_unchanged():
    with pytest.raises(ZeroDivisionError), _explained('some-model', 'vision', 'weights'):
        1 / 0

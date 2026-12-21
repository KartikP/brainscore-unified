"""Listing every model and benchmark, and readable reasons when one cannot load."""
import urllib.error

import pytest

import brainscore
from brainscore import LoadError
from brainscore._load_errors import _explained

pytestmark = pytest.mark.unit


def test_listing_covers_every_codebase_without_loading():
    models = brainscore.list_models()
    assert list(models.columns) == ['identifier', 'source']
    assert {'unified', 'vision', 'language'} <= set(models['source'])
    assert 'clip-vit-b-32' in set(models['identifier'])
    assert models['identifier'].is_unique
    assert {'unified', 'vision'} <= set(brainscore.list_benchmarks()['source'])


def test_metrics_and_data_are_listed_without_an_import():
    import subprocess
    import sys
    listed = subprocess.run([sys.executable, '-c', (
        'import sys, brainscore\n'
        'metrics, data = brainscore.list_metrics(), brainscore.list_data()\n'
        'print(sorted(set(metrics.source)), sorted(set(zip(data.loader, data.source))))\n'
        "print(any(name.startswith(('brainscore.metrics.', 'brainscore.data.', 'brainscore_vision.',"
        " 'brainscore_language.')) for name in sys.modules))\n"
        "print(list(metrics.columns), list(data.columns), metrics.identifier.is_unique)")],
        capture_output=True, text=True, timeout=300)
    assert listed.returncode == 0, listed.stderr[-600:]
    sources, imported, columns = listed.stdout.strip().splitlines()[-3:]
    assert sources == ("['unified', 'vision'] [('build only', 'unified'), ('load_dataset', 'language'), "
                       "('load_dataset', 'unified'), "
                       "('load_dataset', 'vision'), ('load_stimulus_set', 'unified'), "
                       "('load_stimulus_set', 'vision')]")
    assert imported == 'False'
    assert columns == "['identifier', 'source'] ['identifier', 'source', 'loader'] True"


@pytest.mark.parametrize('function, first', [
    ('load_model', 'model_identifier'), ('load_benchmark', 'benchmark_identifier'),
    ('load_metric', 'metric_identifier'), ('load_dataset', 'data_identifier'),
    ('load_stimulus_set', 'data_identifier'), ('load_tool', 'tool_identifier'),
    ('score', 'model_identifier'),
])
def test_the_first_argument_of_each_load_function_names_its_kind(function, first):
    import inspect
    assert next(iter(inspect.signature(getattr(brainscore, function)).parameters)) == first


def test_score_names_the_benchmark_identifier_second():
    import inspect
    assert list(inspect.signature(brainscore.score).parameters)[:2] == ['model_identifier', 'benchmark_identifier']


def test_a_data_identifier_that_is_not_found_names_the_list():
    with pytest.raises(KeyError, match=r"Data identifier 'no-such-data-x7' not found .*list_data\(\)"):
        brainscore.load_stimulus_set('no-such-data-x7')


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


def test_a_file_that_the_hub_does_not_have_counts_as_gone():
    """huggingface_hub 2 names it RemoteEntryNotFoundError, 0.36 EntryNotFoundError; the class name counts."""
    for name in ('EntryNotFoundError', 'RemoteEntryNotFoundError'):
        assert 'weights are no longer at the address' in _raise_inside(
            _library_error('huggingface_hub.errors', name)('404 Client Error: Entry Not Found'))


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
    assert 'no longer' not in message and 'packaging script' not in message
    assert message.endswith('It is for the Brain-Score organization only and has no local build. Ask the Brain-Score '
                            'maintainers for access: https://github.com/brain-score/vision/issues')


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
    from brainscore._load_errors import _private
    refused = ClientError({'Error': {'Code': '403', 'Message': 'Forbidden'}}, 'HeadObject')
    offline = EndpointConnectionError(endpoint_url='https://s3.amazonaws.com/x')
    assert _private(_raise_from(lambda: _core_fetch(NoCredentialsError(), refused)))
    assert not _private(NoCredentialsError())
    assert not _private(_raise_from(lambda: _core_fetch(NoCredentialsError(), offline)))
    for domain in ('unified', 'vision'):
        with pytest.raises(NoCredentialsError), _explained('things-eeg2', domain, 'neural or behavioral data'):
            raise NoCredentialsError()      # a missing credential alone: neither private, gone nor offline


def _library_error(module, name):
    """A stand-in error class of a request library: only its module and its name count. requests and httpx are no
    dependency of the package, so the test does not import them."""
    return type(name, (Exception,), {'__module__': module})


def _offline(kind):
    """A connection or timeout error of a request library: what a request raises when a server gives no answer."""
    import botocore.exceptions          # botocore comes with boto3, a dependency of brainscore_core
    return {'botocore': lambda: botocore.exceptions.EndpointConnectionError(endpoint_url='https://s3.amazonaws.com/x'),
            'proxy': lambda: botocore.exceptions.ProxyConnectionError(proxy_url='http://127.0.0.1:9', error='refused'),
            'requests': lambda: _library_error('requests.exceptions', 'ConnectionError')('Max retries exceeded'),
            'httpx': lambda: _library_error('httpx', 'ConnectError')('[Errno 61] Connection refused'),
            'httpx2': lambda: _library_error('httpx2._exceptions', 'ConnectError')('[Errno 61] Connection refused'),
            'httpcore2': lambda: _library_error('httpcore2._exceptions', 'ConnectTimeout')('timed out')}[kind]()


@pytest.mark.parametrize('domain, files', [('vision', 'data'), ('language', 'data'),
                                           ('unified', 'neural or behavioral data'), ('unified', 'weights')])
@pytest.mark.parametrize('kind', ['botocore', 'proxy', 'requests', 'httpx', 'httpx2', 'httpcore2'])
def test_a_request_that_gets_no_answer_gives_a_load_error(domain, files, kind):
    from botocore.exceptions import NoCredentialsError
    offline = _offline(kind)
    with pytest.raises(LoadError) as caught, _explained('MajajHong2015public.IT-pls', domain, files):
        _core_fetch(NoCredentialsError(), offline)
    assert str(caught.value) == (
        f"'MajajHong2015public.IT-pls' can't load: a request to a server got no answer while its {files} loaded "
        f"({type(offline).__name__}; the error above has the address). Next step: check the network connection and "
        f"any proxy setting (HTTPS_PROXY, HTTP_PROXY), or the server that the plugin connects to, then load it again.")
    assert caught.value.__cause__ is not None and not isinstance(caught.value.__cause__, LoadError)


@pytest.mark.parametrize('domain', ['vision', 'unified'])
@pytest.mark.parametrize('reason', [ConnectionRefusedError(61, 'refused'), __import__('socket').gaierror(8, 'no name'),
                                    TimeoutError('timed out'), OSError(__import__('errno').ENETUNREACH, 'unreachable'),
                                    OSError('Tunnel connection failed: 407 Proxy Authentication Required'),
                                    __import__('ssl').SSLError(1, 'handshake failure')],
                         ids=['refused', 'no name', 'timeout', 'unreachable', 'proxy', 'handshake'])
def test_a_urllib_download_that_gets_no_answer_gives_a_load_error(domain, reason):
    """torch.hub downloads with urllib: the weights of alexnet."""
    with pytest.raises(LoadError, match=r'a request to a server got no answer while its weights loaded \(URLError; the '
                                        r'error above has the cause\)\. Next step: check the network') as caught:
        with _explained('alexnet', domain, 'weights'):
            raise urllib.error.URLError(reason)
    assert isinstance(caught.value.__cause__, urllib.error.URLError)


@pytest.mark.parametrize('error', [
    urllib.error.URLError('unknown url type: htp'), urllib.error.URLError(FileNotFoundError(2, 'absent')),
    urllib.error.URLError(NotADirectoryError(20, 'a file in the path')), urllib.error.URLError(OSError(5, 'disk')),
    urllib.error.URLError(OSError('another error')),
    urllib.error.URLError(__import__('ssl').SSLCertVerificationError('self-signed certificate'))],
    ids=['wrong address', 'local file', 'local folder', 'disk', 'no number', 'certificate'])
def test_a_urllib_error_of_another_cause_passes_through_unchanged(error):
    with pytest.raises(urllib.error.URLError) as caught, _explained('some-model', 'unified', 'weights'):
        raise error
    assert caught.value is error


def test_a_local_address_of_urllib_that_fails_stays_the_error_of_the_file(tmp_path):
    import urllib.request
    (tmp_path / 'file').write_text('')
    with pytest.raises(urllib.error.URLError) as caught, _explained('some-model', 'unified', 'weights'):
        urllib.request.urlopen((tmp_path / 'file').as_uri() + '/model.bin')
    assert isinstance(caught.value.reason, OSError)


def _transformers_error(name):
    return OSError(f"Can't load tokenizer for '{name}'. If you were trying to load it from "
                   "'https://huggingface.co/models', make sure you don't have a local directory with the same name.")


@pytest.fixture
def hub_offline(monkeypatch):
    """Sets ``HF_HUB_OFFLINE`` of huggingface_hub, as the variable does at its import."""
    constants = pytest.importorskip('huggingface_hub.constants')
    return lambda value: monkeypatch.setattr(constants, 'HF_HUB_OFFLINE', value)


@pytest.mark.parametrize('offline', [True, False])
@pytest.mark.parametrize('name', ['/data/my-model', './my-model', '~/my-model', 'my-folder', 'a/b/c'])
def test_a_transformers_error_of_a_local_folder_passes_through_unchanged(name, offline, hub_offline, tmp_path, monkeypatch):
    hub_offline(offline)
    (tmp_path / 'my-folder').mkdir()
    monkeypatch.chdir(tmp_path)
    error = _transformers_error(name)
    with pytest.raises(OSError) as caught, _explained('some-model', 'unified', 'weights'):
        raise error
    assert caught.value is error


def test_a_transformers_error_of_a_repository_counts_only_when_the_hub_was_not_asked(hub_offline):
    """Online, the same text says that the repository has no such file."""
    error = _transformers_error('openai/clip-vit-base-patch32')
    hub_offline(False)
    with pytest.raises(OSError) as caught, _explained('some-model', 'unified', 'weights'):
        raise error
    assert caught.value is error


@pytest.mark.parametrize('error', [
    OSError("We couldn't connect to 'https://huggingface.co' to load the files, and couldn't find them in the cached "
            "files. token=hunter2"),
    OSError("Can't load image processor for 'openai/clip-vit-base-patch32'. If you were trying to load it from "
            "'https://huggingface.co/models', make sure you don't have a local directory with the same name."),
    OSError("Can't load the configuration of 'gpt2'. If you were trying to load it from 'https://huggingface.co/models'"),
    _library_error('huggingface_hub.errors', 'LocalEntryNotFoundError')('Cannot find the requested files')],
    ids=['connect', 'processor', 'configuration', 'hub'])
def test_a_hugging_face_file_that_is_nowhere_gives_a_load_error(error, hub_offline):
    hub_offline(True)
    with pytest.raises(LoadError) as caught, _explained('random-vit-b-32', 'unified', 'weights'):
        raise error
    assert str(caught.value) == (
        "'random-vit-b-32' can't load: a file of its weights is not in the local Hugging Face cache and did not come "
        "from the Hugging Face Hub (the error above names the repository). Next step: check the network connection "
        "and any proxy setting (HTTPS_PROXY, HTTP_PROXY), unset HF_HUB_OFFLINE if it is set, then load it again.")
    assert caught.value.__cause__ is error


@pytest.mark.parametrize('domain', ['vision', 'unified'])
@pytest.mark.parametrize('error', [TimeoutError('simulator startup'), ConnectionRefusedError(61, 'policy server'),
                                   OSError('disk'), __import__('socket').gaierror(8, 'no name')],
                         ids=['timeout', 'refused', 'oserror', 'gaierror'])
def test_the_same_error_of_other_code_passes_through_unchanged(domain, error):
    with pytest.raises(type(error)) as caught, _explained('some-model', domain, 'weights'):
        raise error
    assert caught.value is error


def _no_answer_cases():
    return {
        'relative signed path': _library_error('requests.exceptions', 'ConnectionError')(
            "HTTPSConnectionPool(host='bucket.s3.amazonaws.com', port=443): Max retries exceeded with url: "
            "/assy.nc?X-Amz-Signature=0123abcd&X-Amz-Credential=AKIA%2F"),
        'long text with a password': _library_error('requests.exceptions', 'ConnectionError')(
            'Unable to connect ' + 'x' * 500 + " (Caused by ProxyError('http://someone:hunter2@proxy:8080'))"),
        'local policy server': _library_error('httpx', 'ReadTimeout')('timed out waiting for http://127.0.0.1:8000/act?token=hunter2'),
    }


@pytest.mark.parametrize('case', ['relative signed path', 'long text with a password', 'local policy server'])
def test_the_text_shows_only_the_class_of_the_cause_and_the_cause_is_kept(case):
    error = _no_answer_cases()[case]
    with pytest.raises(LoadError) as caught, _explained('some-model', 'unified', 'weights'):
        raise error
    message = str(caught.value)
    assert f'({type(error).__name__}; the error above has the address)' in message
    for secret in ('X-Amz', '0123abcd', 'someone', 'hunter2', '127.0.0.1', 'xxxx', 'download'):
        assert secret not in message
    assert caught.value.__cause__ is error


def test_a_unified_model_or_benchmark_whose_request_gets_no_answer_gives_a_load_error():
    from brainscore import benchmark_registry, model_registry

    def offline():
        raise _offline('botocore')

    def nested():                       # a data set of the benchmark that already gave a LoadError: unchanged
        raise LoadError("'some-data' can't load: ...")
    model_registry['offline-model-x7'] = benchmark_registry['offline-benchmark-x7'] = offline
    benchmark_registry['nested-benchmark-x7'] = nested
    try:
        with pytest.raises(LoadError, match=r"^'offline-model-x7' can't load: a request to a server got no answer while its weights"):
            brainscore.load_model('offline-model-x7')
        with pytest.raises(LoadError, match=r"^'offline-benchmark-x7' can't load: a request to a server got no answer while its data"):
            brainscore.load_benchmark('offline-benchmark-x7')
        with pytest.raises(LoadError, match=r"^'some-data' can't load"):
            brainscore.load_benchmark('nested-benchmark-x7')
    finally:
        del model_registry['offline-model-x7'], benchmark_registry['offline-benchmark-x7']
        del benchmark_registry['nested-benchmark-x7']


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
    monkeypatch.setenv('BRAINSCORE_DATA_HOME', str(tmp_path / 'home'))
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
    monkeypatch.setenv('BRAINSCORE_DATA_HOME', str(tmp_path / 'home'))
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
    assert 'python -m brainscore.data package LeBel2023-UTS03' in str(caught.value)
    with pytest.raises(LoadError, match="'LeBel2023-UTS03-words' can't load: the request for its stimulus set "
                                        "was refused .*package LeBel2023-UTS03-words"):
        brainscore.load_stimulus_set('LeBel2023-UTS03-words')


def test_a_refused_file_with_no_packaging_script_says_so(monkeypatch):
    from brainscore_core.supported_data_standards.brainio import s3
    monkeypatch.setattr(s3, 'load_stimulus_set_from_s3', _forbidden)
    with pytest.raises(LoadError) as caught:
        brainscore.load_stimulus_set('Yeatman2021')
    assert 'the request for its stimulus set was refused' in str(caught.value)
    assert 'It has no local build: docs/guides/data.md names' in str(caught.value)
    assert 'python -m brainscore.data package' not in str(caught.value)


# The registered unified data names whose refusal says that no local build exists, written out here and not read
# from the code; a refusal of each other name prints the command that builds that data identifier.
_NO_LOCAL_BUILD = {'neural or behavioral data': {'Lahner2024-fMRI', 'Yeatman2021'},
                   'stimulus set': {'BOLDMoments', 'Yeatman2021', 'allen2022-nsd', 'allen2022-nsd-1000'}}
# The names that a build writes but that load only with a stimulus set of the Brain-Score organization only.
_NO_LOAD_AFTER_BUILD = {'Lahner2024-fMRI-timeresolved'}
_REGISTERED = {
    'neural or behavioral data': {
        *(f'Algonauts2025-{part}-sub0{n}' for part in ('friends', 'friends-s7', 'ood') for n in (1, 2, 3, 5)),
        'Algonauts2027-mario', 'Algonauts2027-mario3', 'Algonauts2027-shinobi', 'EWoK-core-1.0', 'Lahner2024-fMRI', 'Lahner2024-fMRI-timeresolved', 'Lahner2024-fMRI-timeresolved-events',
        'Lahner2024-fMRI-timeresolved-motion', 'LeBel2023-UTS03', 'Sun2025-second-order-motion', 'Yeatman2021',
        'allen2022-nsd', 'allen2022-nsd-means', 'allen2022-nsd-noise-ceiling', 'cneuromod-mario', 'cneuromod-things',
        'hebart2023-things-fmri', 'things-eeg2'},
    'stimulus set': {
        'Algonauts2025-friends', 'Algonauts2025-friends-s7', 'Algonauts2025-ood', 'Algonauts2027-mario',
        'Algonauts2027-mario3', 'Algonauts2027-shinobi', 'BOLDMoments', 'EWoK-core-1.0',
        'LeBel2023-UTS03', 'LeBel2023-UTS03-words', 'Sun2025-second-order-motion', 'Yeatman2021', 'allen2022-nsd',
        'allen2022-nsd-1000', 'allen2022-nsd-images', 'cneuromod-mario', 'cneuromod-things', 'hebart2023-things-fmri',
        'things-eeg2'},
}


@pytest.mark.parametrize('kind', ['neural or behavioral data', 'stimulus set'])
def test_a_refused_request_of_each_unified_data_name_names_the_command_that_writes_it_or_none(kind):
    from brainscore import data_builder_registry, data_registry, stimulus_set_registry
    from botocore.exceptions import ClientError
    names = sorted((data_registry if kind != 'stimulus set' else stimulus_set_registry).keys())
    assert set(names) == _REGISTERED[kind], 'each registered unified data name is written out here'
    for name in names:
        with pytest.raises(LoadError) as caught, _explained(name, 'unified', kind):
            raise ClientError({'Error': {'Code': '403', 'Message': 'Forbidden'}}, 'HeadObject')
        command = None if name in _NO_LOCAL_BUILD[kind] | _NO_LOAD_AFTER_BUILD else name
        if name in _NO_LOAD_AFTER_BUILD:
            assert 'A local build does not make it load: it loads with the stimulus set BOLDMoments' in \
                str(caught.value) and 'package ' not in str(caught.value), name
        elif command is None:
            assert 'It has no local build' in str(caught.value) and 'package ' not in str(caught.value), name
        if command is None:     # the request for access goes to the issues of the unified repository
            assert 'maintainers for access: https://github.com/KartikP/brainscore-unified/issues' in str(caught.value)
        else:
            assert f'Build it locally with: python -m brainscore.data package {command} (' in str(caught.value), name
            assert command in data_builder_registry and data_builder_registry[command]().build, name


def test_the_builders_that_a_refusal_names_are_those_that_write_the_refused_name():
    from brainscore._load_errors import _local_build
    stimuli = 'stimulus set'
    assert 'It has no local build' in _local_build('allen2022-nsd', stimuli)       # hosted vision image sets
    assert 'It has no local build' in _local_build('allen2022-nsd-1000', stimuli)
    assert 'package allen2022-nsd-images' in _local_build('allen2022-nsd-images', stimuli)
    assert 'package allen2022-nsd ' in _local_build('allen2022-nsd')
    for name in ('cneuromod-things', 'hebart2023-things-fmri', 'things-eeg2'):     # the THINGS images: things-images
        assert _local_build(name, stimuli) == (
            f'Build it locally with: python -m brainscore.data package {name} (its README.md, section Rebuild, '
            f'names the source and its terms). It also needs the THINGS images: python -m brainscore.data package '
            f'things-images --accept-licence shows their licence and puts them in place.')
    assert 'things-images' not in _local_build('things-eeg2') and '--part' not in _local_build('things-eeg2')
    assert _local_build('things-eeg2', command='python -m brainscore.data package things-eeg2 --part sub-03') == (
        'Build it locally with: python -m brainscore.data package things-eeg2 --part sub-03 (its README.md, section '
        'Rebuild, names the source and its terms).')
    assert 'package LeBel2023-UTS03 (' in _local_build('LeBel2023-UTS03', command='rm -rf /')    # only a package command
    assert 'It has no local build' in _local_build('BOLDMoments', stimuli)
    assert 'It has no local build' in _local_build('Lahner2024-fMRI')


def test_missing_package_names_it_and_the_next_step():
    message = _raise_inside(ModuleNotFoundError("No module named 'timm'", name='timm'))
    assert "needs the package 'timm'" in message and 'BS_INSTALL_DEPENDENCIES' in message


SIGNED = 'https://someone:hunter2@host.example/w.pth?X-Amz-Signature=0123abcd'


def _requests_error(status):
    """What ``Response.raise_for_status`` of requests raises: its text holds the whole address."""
    error = _library_error('requests.exceptions', 'HTTPError')(f'{status} Client Error: Not Found for url: {SIGNED}')
    error.response = type('Response', (), {'status_code': status})()
    return error


def _pip_failure(output):
    """What core raises for a plugin whose packages pip cannot install, from the output of pip."""
    from brainscore_core.plugin_management import import_plugin
    return import_plugin.PluginDependencyError(import_plugin._explain_install_failure('some-model', output))


@pytest.mark.parametrize('error, domain, files, told', [
    (_requests_error(403), 'vision', 'data', 'was refused (HTTPError 403; the error above has the address), so'),
    (_requests_error(403), 'unified', 'data', 'was refused (HTTPError 403; the error above has the address), so'),
    (_requests_error(404), 'vision', 'weights', 'recorded for it (HTTPError 404; the error above has the address).'),
    (_library_error('huggingface_hub.errors', 'EntryNotFoundError')(f'404 for {SIGNED}'), 'vision', 'weights',
     'recorded for it (EntryNotFoundError; the error above has the address).'),
    (ModuleNotFoundError(f'install it from {SIGNED}'), 'vision', 'weights', 'needs a package (the error above names it)'),
    (ModuleNotFoundError('absent', name=SIGNED), 'vision', 'weights', 'needs a package (the error above names it)'),
    (_pip_failure(f'ERROR: No matching distribution found for x (from {SIGNED})'), 'vision', 'weights',
     'could not be installed here. The error above has the lines of pip. Next step: load it on Linux'),
    (_pip_failure(f'Looking in indexes: {SIGNED}\nERROR: failed'), 'vision', 'weights',
     'could not be installed here. The error above has the lines of pip. Next step: install them in an environment'),
    (_pip_failure(f'ResolutionImpossible\nThe user requested x @ {SIGNED}\nx {SIGNED} depends on y'), 'vision', 'weights',
     'conflict with the versions of this environment, so nothing was installed. The error above')])
def test_no_load_error_holds_an_address_a_user_a_password_or_a_signature_of_its_cause(error, domain, files, told):
    with pytest.raises(LoadError) as caught, _explained('some-model', domain, files):
        raise error
    message = str(caught.value)
    assert told in message and message.startswith("'some-model' ")
    for secret in ('someone', 'hunter2', 'host.example', 'X-Amz', '0123abcd'):
        assert secret not in message
    assert caught.value.__cause__ is error


def test_a_refused_file_gives_only_a_packaging_command_of_its_loader():
    from brainscore._load_errors import _local_build
    command = 'python -m brainscore.data package things-eeg2 --part sub-03'
    assert command in _local_build('things-eeg2', command=command)
    assert 'hunter2' not in _local_build('things-eeg2', command=f'{command} {SIGNED}')


def test_dependency_conflict_names_the_versions_that_conflict():
    message = _raise_inside(_pip_failure(
        'ERROR: ResolutionImpossible\nThe user requested scipy<1.10,>=1.8\nThe user requested (constraint) scipy==1.13.1'))
    assert message == (
        "'some-model' can't load: the packages that its plugin lists conflict with the versions of this environment, so "
        "nothing was installed (the plugin asks for scipy<1.10,>=1.8; this environment holds scipy==1.13.1). The error "
        "above has the lines of pip. Next step: install them in an environment of its own, so that this one keeps its "
        "versions, and load it there.")


def test_other_errors_pass_through_unchanged():
    with pytest.raises(ZeroDivisionError), _explained('some-model', 'vision', 'weights'):
        1 / 0

"""The data command turns a refused or failed download into one line with the host and the remedy, and the
Lahner time form asks for the `aws` command before any work."""
import shutil
import urllib.error

import pytest

from brainscore.data import __main__ as command


def _line(monkeypatch, capsys, error, name='allen2022-nsd'):
    def fails(*args, **kwargs):
        raise error
    monkeypatch.setattr(command, 'package_data', fails)
    with pytest.raises(SystemExit) as stop:
        command.main(['package', name])
    assert stop.value.code == 2
    printed = capsys.readouterr().err.strip()
    assert '\n' not in printed and 'Traceback' not in printed
    return printed


_NSD = 'https://natural-scenes-dataset.s3.amazonaws.com'


def test_a_refused_nsd_download_is_one_line_with_its_host(monkeypatch, capsys):
    address = f'{_NSD}/nsddata/x.nii.gz'
    printed = _line(monkeypatch, capsys, urllib.error.HTTPError(address, 403, 'Forbidden', {}, None))
    assert printed.startswith(f'allen2022-nsd: the download of {_NSD} failed: the source refused the request')
    assert 'Access line of the plugin README' in printed and 'nsddata' not in printed


def test_a_failed_rajalingham_fetch_through_core_is_one_line_about_the_network(monkeypatch, capsys):
    from botocore.exceptions import EndpointConnectionError, NoCredentialsError
    signed, unsigned = NoCredentialsError(), EndpointConnectionError(endpoint_url='https://brainio-brainscore.s3.amazonaws.com/x')
    printed = _line(monkeypatch, capsys, Exception([signed, unsigned]), name='rajalingham2018-2afc')
    assert printed.startswith('rajalingham2018-2afc: the download of https://brainio-brainscore.s3.amazonaws.com '
                              'failed: no connection to the source')
    assert 'Check the network' in printed and '/x' not in printed


def test_another_error_keeps_its_traceback(monkeypatch):
    def fails(*args, **kwargs):
        raise KeyError('not a download')
    monkeypatch.setattr(command, 'package_data', fails)
    with pytest.raises(KeyError):
        command.main(['package', 'allen2022-nsd'])


def test_the_lahner_time_form_asks_for_the_aws_command_before_any_work(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv('BRAINSCORE_DATA_HOME', str(tmp_path / 'home'))
    monkeypatch.setattr(shutil, 'which', lambda name, *args, **kwargs: None)
    with pytest.raises(SystemExit) as stop:
        command.main(['package', 'Lahner2024-fMRI-timeresolved', '--output', str(tmp_path / 'out')])
    assert stop.value.code == 2
    printed = capsys.readouterr().err
    assert 'the `aws` command is not installed' in printed and 'Nothing was read or written' in printed
    assert not (tmp_path / 'out').exists() and not list((tmp_path / 'home').glob('**/*.nii*'))


_LAHNER = ['aws', 's3', 'ls', '--no-sign-request', '--recursive', 's3://openneuro.org/ds005165/derivatives/sub-01/']


def test_a_refused_aws_call_says_it_was_refused_and_shows_no_error_output(monkeypatch, capsys):
    import subprocess
    error = subprocess.CalledProcessError(1, _LAHNER, output='', stderr='\nAccessDenied: explicit deny\n')
    printed = _line(monkeypatch, capsys, error, name='lahner2024-timeresolved')
    assert printed.startswith('lahner2024-timeresolved: the download of s3://openneuro.org failed: the command `aws` '
                              'stopped with exit status 1: the source refused the request')
    assert 'ds005165' not in printed and 'explicit deny' not in printed and 'Check the network' not in printed


def test_an_aws_call_with_no_network_says_so_and_shows_no_error_output(monkeypatch, capsys):
    import subprocess
    key = 'AK' + 'IA' + ''.join(['ABCD', 'EFGH', 'IJKL', 'MNOP'])  # made up; built at run time
    stderr = (f'\ncredentials {key}\nCould not connect to the endpoint URL: '
              f'"https://openneuro.org.s3.amazonaws.com/?list-type=2&X-Amz-Signature=0a1b2c&X-Amz-Credential={key}"\n')
    error = subprocess.CalledProcessError(255, _LAHNER, output='', stderr=stderr.encode())
    printed = _line(monkeypatch, capsys, error, name='lahner2024-timeresolved')
    assert 'exit status 255: no connection to the source. Check the network' in printed
    assert 'refused' not in printed and 'endpoint URL' not in printed
    _hidden(printed, key, '0a1b2c', 'openneuro.org.s3')


def _secrets():
    """A made-up access key and password, built at run time."""
    return 'AK' + 'IA' + ''.join(['QRST', 'UVWX', 'YZ23', '4567']), 'pass' + 'word' + '-x9'


def _hidden(printed, *secrets):
    assert all(secret not in printed for secret in secrets)
    assert 'Amz-' not in printed and '?' not in printed and '#' not in printed


@pytest.mark.parametrize('code, says', [(403, 'the source refused the request'), (404, 'the file is not at that address')])
def test_a_signed_address_after_a_redirect_is_shown_with_its_host_only(code, says, monkeypatch, capsys):
    key, _ = _secrets()
    signed = f'{_NSD}/nsddata/x.nii.gz?X-Amz-Credential={key}%2F20261213&X-Amz-Signature=' + '0f' * 32 + '#part'
    printed = _line(monkeypatch, capsys, urllib.error.HTTPError(signed, code, 'Forbidden', {}, None))
    assert printed.startswith(f'allen2022-nsd: the download of {_NSD} failed: {says} (HTTP {code})')
    _hidden(printed, key, '0f' * 32, 'nsddata')


def test_a_network_failure_shows_only_the_type_of_its_reason(monkeypatch, capsys):
    key, password = _secrets()
    signature = '9e' * 16
    reason = OSError(f'Tunnel connection failed through http://me:{password}@proxy.example:3128 for '
                     f'https://bucket.s3.amazonaws.com/x?X-Amz-Credential={key}&X-Amz-Signature={signature}')
    printed = _line(monkeypatch, capsys, urllib.error.URLError(reason))
    assert printed == ('allen2022-nsd: the download failed: no connection to the source (OSError). Check the '
                       'network, then run the command again.')
    _hidden(printed, key, password, signature, 'me:', 'proxy.example', 'bucket')


def test_a_botocore_endpoint_with_a_query_is_shown_with_its_host_only(monkeypatch, capsys):
    from botocore.exceptions import EndpointConnectionError
    key, password = _secrets()
    endpoint = f'https://me:{password}@brainio-brainscore.s3.amazonaws.com/x?X-Amz-Credential={key}'
    printed = _line(monkeypatch, capsys, EndpointConnectionError(endpoint_url=endpoint), name='rajalingham2018-2afc')
    assert printed.startswith('rajalingham2018-2afc: the download of https://brainio-brainscore.s3.amazonaws.com '
                              'failed: no connection to the source')
    _hidden(printed, key, password, 'me:', '/x')


def test_an_aws_call_through_a_proxy_shows_no_proxy_password(monkeypatch, capsys):
    import subprocess
    _, password = _secrets()
    words = [*_LAHNER[:-1], f's3://me:{password}@openneuro.org/ds005165/?versionId=7']
    stderr = f'\nFailed to connect to proxy URL: "http://me:{password}@proxy.example:3128"\n'
    printed = _line(monkeypatch, capsys, subprocess.CalledProcessError(255, words, stderr=stderr),
                    name='lahner2024-timeresolved')
    assert printed.startswith('lahner2024-timeresolved: the download of s3://openneuro.org failed: ')
    _hidden(printed, password, 'me:', 'proxy', 'ds005165')


_OTHER = 'stopped with exit status 255. Check the network and the Access line of the plugin README'


def test_a_proxy_password_with_an_apostrophe_in_the_error_output_is_not_shown(monkeypatch, capsys):
    import subprocess
    password = "pa'" + 'ss9'
    stderr = f'\nFailed to connect to proxy URL: "http://me:{password}@proxy.example:3128"\n'
    printed = _line(monkeypatch, capsys, subprocess.CalledProcessError(255, _LAHNER, stderr=stderr),
                    name='lahner2024-timeresolved')
    assert printed.startswith('lahner2024-timeresolved: the download of s3://openneuro.org failed: the command `aws` '
                              + _OTHER)
    _hidden(printed, password, 'ss9', 'me:', 'proxy')


def test_an_address_with_an_apostrophe_and_a_signed_query_is_shown_with_its_host_only(monkeypatch, capsys):
    signature = 'sample' + '123'
    address = "https://example.org/O'Brien.zip?sig=" + signature + '&expires=987'
    printed = _line(monkeypatch, capsys, urllib.error.HTTPError(address, 404, 'Missing', {}, None))
    assert printed.startswith('allen2022-nsd: the download of https://example.org failed: the file is '
                              'not at that address (HTTP 404)')
    _hidden(printed, signature, 'sig=', 'expires', 'Brien')


@pytest.mark.parametrize('address, shown', [
    ('https://me:p@ss' + 'w0rd@host.example/x.zip', 'https://host.example'),
    ('http://me:' + 'pw' + '9@[2001:db8::1]:8080/x?token=' + 'abc' + '42', 'http://[2001:db8::1]:8080'),
    ('https://host.example/f.zip#' + 'tok' + 'en7', 'https://host.example'),
])
def test_an_address_is_shown_with_its_scheme_host_and_port_only(address, shown, monkeypatch, capsys):
    printed = _line(monkeypatch, capsys, urllib.error.HTTPError(address, 403, 'Forbidden', {}, None))
    assert printed.startswith(f'allen2022-nsd: the download of {shown} failed: the source refused the request')
    _hidden(printed, 'me:', 'w0rd', 'pw9', 'abc42', 'token7', '.zip')


@pytest.mark.parametrize('address', ['http://[2001:db8::1/x?sig=' + 'k1', 'http://h.example:port' + 'k1/x',
                                     'host.example/x?sig=' + 'k1', 'https://h.example/a b' + 'k1', 'https:///k1',
                                     'https://h.example/a\tb' + 'k1', 'https://h.example/a\nb' + 'k1'])
def test_an_address_that_does_not_parse_is_not_shown(address, monkeypatch, capsys):
    printed = _line(monkeypatch, capsys, urllib.error.HTTPError(address, 403, 'Forbidden', {}, None))
    assert printed.startswith('allen2022-nsd: the download failed: the source refused the request (HTTP 403)')
    _hidden(printed, 'k1', 'h.example', '2001')


def test_a_session_value_in_the_path_after_a_redirect_is_not_shown(monkeypatch, capsys):
    session, signature = 'sample' + '9876', 'hid' + 'den'
    final = f'https://cdn.example/scan42.nii;jsessionid={session}?sig={signature}'
    printed = _line(monkeypatch, capsys, urllib.error.HTTPError(final, 404, 'Missing', {}, None))
    assert printed.startswith('allen2022-nsd: the download of https://cdn.example failed: the file is not at that '
                              'address (HTTP 404)')
    assert 'Please tell a maintainer, with this line.' in printed
    _hidden(printed, session, signature, 'jsessionid', 'scan42')


def test_an_s3_command_word_shows_its_bucket_as_host_and_no_key(monkeypatch, capsys):
    import subprocess
    key = 'staff' + '/' + 'grades.csv'
    words = ['aws', 's3', 'cp', f's3://some-bucket/{key}', '.']
    printed = _line(monkeypatch, capsys, subprocess.CalledProcessError(1, words, stderr='\nAccessDenied\n'),
                    name='lahner2024-timeresolved')
    assert printed.startswith('lahner2024-timeresolved: the download of s3://some-bucket failed: the command `aws` '
                              'stopped with exit status 1: the source refused the request')
    _hidden(printed, key, 'staff', 'grades')


def test_a_key_in_the_error_output_with_no_address_is_not_shown(monkeypatch, capsys):
    import subprocess
    key, password = _secrets()
    stderr = f'\nAccessDenied for {key} with password={password}\n'
    printed = _line(monkeypatch, capsys, subprocess.CalledProcessError(1, _LAHNER, stderr=stderr),
                    name='lahner2024-timeresolved')
    assert 'stopped with exit status 1: the source refused the request' in printed
    _hidden(printed, key, password, 'AccessDenied')

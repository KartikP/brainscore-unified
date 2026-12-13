"""The data command turns a refused or failed download into one line with the address and the remedy, and the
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


def test_a_refused_nsd_download_is_one_line_with_its_address(monkeypatch, capsys):
    address = 'https://natural-scenes-dataset.s3.amazonaws.com/nsddata/x.nii.gz'
    printed = _line(monkeypatch, capsys, urllib.error.HTTPError(address, 403, 'Forbidden', {}, None))
    assert printed.startswith(f'allen2022-nsd: the download of {address} failed: the source refused the request')
    assert 'Access line of the plugin README' in printed


def test_a_failed_rajalingham_fetch_through_core_is_one_line_about_the_network(monkeypatch, capsys):
    from botocore.exceptions import EndpointConnectionError, NoCredentialsError
    signed, unsigned = NoCredentialsError(), EndpointConnectionError(endpoint_url='https://brainio-brainscore.s3.amazonaws.com/x')
    printed = _line(monkeypatch, capsys, Exception([signed, unsigned]), name='rajalingham2018-2afc')
    assert printed.startswith('rajalingham2018-2afc: the download of https://brainio-brainscore.s3.amazonaws.com/x '
                              'failed: no connection to the source')
    assert 'Check the network' in printed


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
        command.main(['package', 'lahner2024-timeresolved', '--output', str(tmp_path / 'out')])
    assert stop.value.code == 2
    printed = capsys.readouterr().err
    assert 'the `aws` command is not installed' in printed and 'Nothing was read or written' in printed
    assert not (tmp_path / 'out').exists() and not list((tmp_path / 'home').glob('**/*.nii*'))

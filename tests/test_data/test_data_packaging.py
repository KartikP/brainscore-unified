"""``package_data(name)``: every data plugin says how its files are packaged from the source.

The first two tests are an intended gate: a new data plugin fails them until it
registers a ``DataBuilder`` and its README carries the ``## Rebuild`` block of that
declaration, and every builder has a tiny made-up source in ``test_source.py`` of its
plugin folder (also a gate). The others run each builder through the public command on that source, with sockets,
network programs (git, aws) and S3 replaced by stand-ins whose uploads fail.
"""
import dataclasses
import hashlib
import importlib.util
import json
import os
import pathlib
import re
import shlex
import shutil
import socket
import stat
import subprocess
import sys
import types

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import brainscore
import brainscore.data
from brainscore import data_builder_registry
from brainscore.data import DataBuilder, package_data
from brainscore.data import local
from brainscore.data.local import LocalDataMissing

pytestmark = pytest.mark.unit

DATA = pathlib.Path(brainscore.data.__file__).parent
PLUGINS = sorted(p for p in DATA.iterdir() if (p / '__init__.py').exists() and not p.name.startswith('_'))


def _rebuild_blocks(readme: pathlib.Path) -> dict:
    """``{name: block}`` of the ``### <name>`` blocks of a README's ``## Rebuild`` section."""
    text = readme.read_text() if readme.exists() else ''
    if '## Rebuild' not in text:
        return {}
    section = re.split(r'^## (?!Rebuild)', text.split('## Rebuild', 1)[1], flags=re.M)[0]
    return {block.split('\n', 1)[0].strip(): ('### ' + block).strip()
            for block in section.split('### ')[1:]}


@pytest.mark.parametrize('plugin', PLUGINS, ids=lambda p: p.name)
def test_every_data_plugin_states_how_its_data_is_packaged(plugin):
    # Intended gate: a data plugin without these fails, and the message says what to add.
    blocks = _rebuild_blocks(plugin / 'README.md')
    assert blocks, (
        f'{plugin.name} does not say how its data is packaged. Register a factory in '
        f'brainscore/data/{plugin.name}/__init__.py: data_builder_registry[<name>] = lambda: DataBuilder(...) '
        f'(the builder command, or cannot=..., or nothing to package). Then add a section '
        f"'## Rebuild' to its README.md with the text of data_builder_registry[<name>]().readme(<name>). "
        f'See docs/guides/add_data.md.')
    for heading, block in blocks.items():
        name = heading.split(', ')[0]
        assert name in data_builder_registry, f'{plugin.name}/README.md names {name!r}, which no plugin registers'
        expected = data_builder_registry[name]().readme(name)
        assert block == expected, (
            f'{plugin.name}/README.md: the Rebuild block of {name} differs from its declaration. '
            f'Paste this block:\n\n{expected}')


def test_every_declaration_is_in_a_readme_and_answers_package_data():
    documented = {name for plugin in PLUGINS for heading in _rebuild_blocks(plugin / 'README.md')
                  for name in heading.split(', ')}
    for name, factory in data_builder_registry.items():
        builder = factory()
        assert name in documented, f'{name} has no Rebuild block in its plugin README.md'
        assert isinstance(builder, DataBuilder)
        assert not (builder.build and builder.cannot), f'{name} has a builder and says it cannot'
        if builder.build:
            module = builder.build.split('python -m ', 1)[1].split()[0]
            assert importlib.util.find_spec(module) is not None, f'{name}: {module} does not exist'


class _S3:
    """A stand-in S3 client: lists and downloads the objects a test gives; any upload fails."""

    def __init__(self, objects):
        self.objects = objects

    def get_paginator(self, operation):
        objects = self.objects
        return types.SimpleNamespace(paginate=lambda Bucket, Prefix: [
            {'Contents': [{'Key': key} for key in sorted(objects) if key.startswith(Prefix)]}])

    def download_file(self, bucket, key, path):
        pathlib.Path(path).write_bytes(self.objects[key])

    def __getattr__(self, name):           # upload_file, put_object, head_object, ...
        raise AssertionError(f'package_data called S3 {name}: nothing may be uploaded')


_NETWORK_PROGRAMS = {'git', 'aws', 'curl', 'wget', 'pip', 'hf', 'huggingface-cli', 'datalad', 'ssh',
                     'scp', 'rsync', 'gsutil'}


class _Offline:
    """Stand-ins a test fills: S3 objects, and programs other than ffmpeg (git, aws)."""

    def __init__(self):
        self.objects, self.programs = {}, {}


@pytest.fixture
def offline(monkeypatch, tmp_path):
    """No network: sockets fail, S3 is a stand-in whose uploads fail, and a program that
    reaches the network (git, aws, ...) runs only as a stand-in the test gives. The default source and output root
    is a temporary folder."""
    stand_ins = _Offline()

    def refuse(*args, **kwargs):
        raise AssertionError('package_data used the network')
    monkeypatch.setattr(socket.socket, 'connect', refuse)
    monkeypatch.setattr(socket, 'create_connection', refuse)
    real_run = subprocess.run

    def run(argv, *args, **kwargs):
        program = pathlib.Path(str(argv[0] if isinstance(argv, (list, tuple)) else argv)).name
        if program in stand_ins.programs:
            return stand_ins.programs[program](list(map(str, argv)))
        if program in _NETWORK_PROGRAMS:
            raise AssertionError(f'package_data ran {argv}')
        return real_run(argv, *args, **kwargs)
    monkeypatch.setattr(subprocess, 'run', run)
    real_which = shutil.which         # a stand-in program counts as installed
    monkeypatch.setattr(shutil, 'which', lambda name, *args, **kwargs: (
        f'/stand-in/{name}' if name in stand_ins.programs else real_which(name, *args, **kwargs)))
    client = lambda *args, **kwargs: _S3(stand_ins.objects)
    boto3 = types.ModuleType('boto3')
    boto3.client = client
    boto3.session = types.SimpleNamespace(Config=lambda **kwargs: None, UNSIGNED=None)
    botocore = types.ModuleType('botocore')
    botocore.UNSIGNED = None
    botocore_config = types.ModuleType('botocore.config')
    botocore_config.Config = lambda **kwargs: None
    for name, module in (('boto3', boto3), ('botocore', botocore), ('botocore.config', botocore_config)):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setenv('BRAINSCORE_DATA_HOME', str(tmp_path / 'home'))
    monkeypatch.setenv('BRAINIO_HOME', str(tmp_path / 'brainio'))
    return stand_ins


def _tree(folder):
    """Every file under ``folder`` with its sha1: a source must not change."""
    return {str(p.relative_to(folder)): _sha1(p) for p in sorted(folder.rglob('*')) if p.is_file()}


@pytest.mark.parametrize('folder', ['absent', 'empty'])
def test_a_missing_source_says_what_to_get_and_where_to_put_it(tmp_path, offline, folder):
    needs_source = [name for name, factory in data_builder_registry.items()
                    if factory().build and not factory().fetches]
    assert needs_source
    for name in needs_source:
        builder = data_builder_registry[name]()
        source = tmp_path / 'home' / 'sources' / (builder.folder or name)   # the one rule, the same for every plugin
        if folder == 'empty':
            source.mkdir(parents=True, exist_ok=True)
        with pytest.raises(LocalDataMissing) as missing:
            package_data(name, output=tmp_path / 'out' / name)
        message = str(missing.value)
        for fact in (builder.source, builder.access, builder.layout, builder.needs, str(source)):
            assert fact in message, f'{name}: the error lacks {fact!r}'
        assert not (tmp_path / 'out' / name).exists()


def test_a_part_is_refused_by_a_plugin_packaged_whole(tmp_path, monkeypatch):
    monkeypatch.setenv('BRAINSCORE_DATA_HOME', str(tmp_path))
    with pytest.raises(ValueError, match='packaged whole'):
        package_data('Sun2025-second-order-motion', part='sub-01')


def test_a_plugin_with_no_builder_says_so(tmp_path):
    for name, factory in data_builder_registry.items():
        builder = factory()
        if builder.cannot:
            with pytest.raises(NotImplementedError) as refused:
                package_data(name, output=tmp_path / name)
            assert builder.cannot in str(refused.value)
        elif not builder.build:
            assert package_data(name, output=tmp_path / name) is None
        assert not (tmp_path / name).exists()


def _sha1(path):
    return hashlib.sha1(path.read_bytes()).hexdigest()


def _without_record(name, monkeypatch):
    """Made-up data is not the real data: drop the expected record (the declaration's sha1 and expected.json) of the
    build of the data identifier ``name``."""
    from brainscore.data import packaging
    expected = packaging._expected
    builder = data_builder_registry[name]()
    folder = builder.folder or name
    monkeypatch.setattr(packaging, '_expected', lambda record, b: {} if record == folder else expected(record, b))
    if builder.sha1:
        monkeypatch.delitem(data_builder_registry, name)
        monkeypatch.setitem(data_builder_registry, name, lambda: dataclasses.replace(builder, sha1={}))


def test_ewok_packages_from_the_source_folder_of_the_one_rule(tmp_path, monkeypatch, capsys, offline):
    # Synthetic text only; no EWoK sentence is committed to the tests.
    monkeypatch.setenv('BRAINSCORE_DATA_HOME', str(tmp_path))
    source = tmp_path / 'sources' / 'ewok'
    source.mkdir(parents=True)
    pd.DataFrame([dict(Domain='synthetic', MetaTemplateID='1', TemplateID=str(i), Version='0',
                       Context1=f'context A {i}', Context2=f'context B {i}',
                       Target1=f'target A {i}', Target2=f'target B {i}') for i in range(3)]
                 ).to_csv(source / 'native.csv', index=False)
    output = package_data('EWoK-core-1.0')
    # Where the benchmarks read it (here the folder its variable names), with nothing else to do.
    assert output == local.path('ewok-core-1.0') == tmp_path / 'ewok-core-1.0'
    assert len(brainscore.load_dataset('EWoK-core-1.0')) == 3
    printed = capsys.readouterr().out
    assert re.search(rf"items\.json .*sha1 {_sha1(output / 'items.json')} .*items 3", printed)
    assert _sha1(output / 'manifest.json') in printed
    assert printed.splitlines()[-3:] == [
        f'The data is now in: {output}', 'The benchmarks read it there. No more steps.',
        'Check: 2 no expected record.']


def test_a_second_ewok_run_is_refused_until_the_output_is_deleted_and_then_builds_from_the_changed_source(
        tmp_path, monkeypatch, offline):
    import shutil
    from brainscore.data.ewok.data import load_prepared
    monkeypatch.setenv('BRAINSCORE_DATA_HOME', str(tmp_path))
    source = tmp_path / 'sources' / 'ewok'
    source.mkdir(parents=True)
    row = dict(Domain='synthetic', MetaTemplateID='1', TemplateID='0', Version='0', Context1='context A',
               Context2='context B', Target1='target A', Target2='target B')
    pd.DataFrame([row]).to_csv(source / 'native.csv', index=False)
    output = package_data('EWoK-core-1.0')
    pd.DataFrame([{**row, 'Target1': 'target C'}]).to_csv(source / 'native.csv', index=False)
    with pytest.raises(FileExistsError, match=re.escape(f'The output {output} exists. To build again, delete the '
                                                        f'folder {output}, then run the command again.')):
        package_data('EWoK-core-1.0')
    assert len(load_prepared()[0]) == 1 and 'target C' not in (output / 'items.json').read_text()
    shutil.rmtree(output)                       # the remedy, then the command
    package_data('EWoK-core-1.0')
    assert len(load_prepared()[0]) == 1 and 'target C' in (output / 'items.json').read_text()


def test_rajalingham_checks_a_rebuild_against_the_files_its_tool_reads(tmp_path, monkeypatch, capsys, offline):
    original = data_builder_registry['rajalingham2018-2afc']()
    _source_of('rajalingham2018-2afc')(tmp_path, monkeypatch, offline)
    # The made-up rebuild differs from the registered files, which ship in the plugin folder: the check fails.
    with pytest.raises(ValueError, match=r'trials\.csv: its content differs from the registered copy .*rows'):
        package_data('rajalingham2018-2afc', output=tmp_path / 'first')
    assert not (tmp_path / 'first').exists()
    monkeypatch.setitem(data_builder_registry, 'rajalingham-fixture',
                        lambda: dataclasses.replace(original, sha1={}))
    first = package_data('rajalingham-fixture', output=tmp_path / 'first')
    printed = capsys.readouterr().out
    for file in ('trials.csv', 'tokens.csv'):
        rows = len(pd.read_csv(first / file))
        assert re.search(rf'{file} .*sha1 {_sha1(first / file)} .*rows {rows}\)', printed)
        assert f'check: no expected record: rows {rows}' in printed


def _made_up_plugin(tmp_path, monkeypatch, files, sha1=None, reads=''):
    """A plugin whose script copies its source folder: the test chooses the built files.

    Its ``data_packaging`` folder is ``tmp_path / 'scripts'``; its plugin folder is ``tmp_path``.
    """
    scripts = tmp_path / 'scripts'
    scripts.mkdir(exist_ok=True)
    (scripts / 'made_up_copy.py').write_text(
        'import shutil, sys\nshutil.copytree(sys.argv[1], sys.argv[2], dirs_exist_ok=True)\n')
    monkeypatch.syspath_prepend(str(scripts))
    source = tmp_path / 'source'
    shutil.rmtree(source, ignore_errors=True)
    source.mkdir()
    for file, content in files.items():
        (source / file).write_bytes(content) if isinstance(content, bytes) else content.to_netcdf(source / file)
    if 'made-up' in data_builder_registry:
        return source
    monkeypatch.setitem(data_builder_registry, 'made-up', lambda: DataBuilder(
        source='made up', access='public', layout='any files', needs='nothing', writes='the same files',
        build='python -m made_up_copy {source} {output}', sha1=sha1 or {}, reads=reads))
    return source


def test_a_file_equal_to_its_registered_sha1_is_identical(tmp_path, monkeypatch, capsys, offline):
    table = b'x,y\n1.0,a\n2.0,b\n'
    source = _made_up_plugin(tmp_path, monkeypatch, {'table.csv': table},
                             sha1={'table.csv': hashlib.sha1(table).hexdigest()})
    package_data('made-up', source=source, output=tmp_path / 'out')
    assert re.search(r'table\.csv .*\n    check: identical\n', capsys.readouterr().out)


def _array(values, coordinate=None, dtype=float):
    """A one-variable netCDF assembly."""
    coordinate = list(range(len(values))) if coordinate is None else coordinate
    return xr.DataArray(np.array(values, dtype=dtype), dims=['presentation'],
                        coords={'stimulus_id': ('presentation', coordinate)}, name='data').to_dataset()


def _table(**columns):
    return pd.DataFrame(columns).to_csv(index=False).encode()


# (file, registered content, built content, the check passes): every pair has other bytes.
CONTENT_PAIRS = {
    'netcdf order': ('a.nc', _array([1, 2, 4, 3]), _array([1, 3, 2, 4]), False),
    'netcdf values': ('a.nc', _array([1, 4, 4]), _array([2, 2, 5]), False),
    'netcdf missing location': ('a.nc', _array([np.nan, 0]), _array([0, np.nan]), False),
    'netcdf one value outside its tolerance': ('a.nc', _array([1e6, 0]), _array([1e6, 0.4]), False),
    'netcdf coordinate type': ('a.nc', _array([1, 2], [1, 2]), _array([1, 2], ['1', '2']), False),
    'json float location': ('a.json', {'a': 1.0}, {'b': 1.0}, False),
    'json container type': ('a.json', {'a': []}, {'a': {}}, False),
    'json path': ('a.json', {'a/b': 1}, {'a': {'b': 1}}, False),
    'csv NA text': ('a.csv', b'x,y\nNA,1\nfoo,2\n', b'x,y\nnull,1\nfoo,2\n', False),
    'csv separator': ('a.csv', _table(x=['a\x1fb', 'c']), _table(x=['a', 'b\x1fc']), False),
    'csv integers as floats': ('a.csv', b'x\n1\n2\n', b'x\n1.0\n2.0\n', False),
    'csv equal content': ('a.csv', b'x,y\n1.0,a\n2.0,b\n', b'x,y\n1.00,a\n2.0000000001,b\n', True),
    'netcdf equal content': ('a.nc', _array([1.0, 2.0], [0.0, 1.0]), _array([1.0, 2.0000000001], [-0.0, 1.0]), True),
    'json equal content': ('a.json', {'a': [1.0, 'x']}, {'a': [1.0000000001, 'x']}, True),
    'netcdf infinity against a finite value': ('a.nc', _array([np.inf]), _array([0.0]), False),
    'netcdf opposite infinities': ('a.nc', _array([np.inf]), _array([-np.inf]), False),
    'json null equal content': ('a.json', b'null', b' null\n', True),
}


def _bytes(content, folder):
    """The bytes of a made-up file: given, a JSON structure, or a netCDF data set."""
    if isinstance(content, bytes):
        return content
    if isinstance(content, dict):
        return json.dumps(content).encode()
    content.to_netcdf(folder / 'written.nc')
    return (folder / 'written.nc').read_bytes()


@pytest.mark.parametrize('pair', sorted(CONTENT_PAIRS))
def test_other_bytes_pass_only_with_the_same_content_as_the_registered_copy(
        pair, tmp_path, monkeypatch, capsys, offline):
    file, registered, built, passes = CONTENT_PAIRS[pair]
    registered, built = _bytes(registered, tmp_path), _bytes(built, tmp_path)
    assert registered != built
    sha1 = hashlib.sha1(registered).hexdigest()
    (tmp_path / 'brainio' / sha1).mkdir(parents=True)          # the registered copy in the brainio cache
    (tmp_path / 'brainio' / sha1 / file).write_bytes(registered)
    source = _made_up_plugin(tmp_path, monkeypatch, {file: built}, sha1={file: sha1})
    if passes:
        package_data('made-up', source=source, output=tmp_path / 'out')
        assert 'check: same content, bytes differ' in capsys.readouterr().out
    else:
        with pytest.raises(ValueError, match=f'{file}: its content differs from the registered copy'):
            package_data('made-up', source=source, output=tmp_path / 'out')
        assert not (tmp_path / 'out').exists()


@pytest.mark.parametrize('passes', [True, False])
def test_with_no_copy_a_recorded_digest_decides(passes, tmp_path, monkeypatch, capsys, offline):
    source = _made_up_plugin(tmp_path, monkeypatch, {'a.nc': _bytes(_array([0.1, 0.2]), tmp_path)})
    first = package_data('made-up', source=source, output=tmp_path / 'first')
    # The record a cloud run copies from build.json into data_packaging/expected.json; no copy is here.
    record = json.loads((first / 'build.json').read_text())['files']
    record['a.nc']['sha1'] = '0' * 40
    (tmp_path / 'scripts' / 'expected.json').write_text(json.dumps({'made-up': record}))
    _made_up_plugin(tmp_path, monkeypatch, {'a.nc': _bytes(_array([0.1, 0.2 if passes else 0.2000001]), tmp_path)})
    if passes:
        package_data('made-up', source=source, output=tmp_path / 'second')
        assert 'check: same content, bytes differ' in capsys.readouterr().out
    else:
        with pytest.raises(ValueError, match='its content differs from the record, and no registered copy is on '
                                             'this machine to measure the difference'):
            package_data('made-up', source=source, output=tmp_path / 'second')
        assert not (tmp_path / 'second').exists()


def test_the_recorded_digest_does_not_depend_on_the_order_of_the_variables(tmp_path, monkeypatch, capsys, offline):
    def assembly(*names):
        return xr.Dataset({name: ('row', np.array(values)) for name, values in
                           (('a', [1.0, 2.0]), ('b', [3.0, 4.0])) if name in names}
                          )[list(names)]
    source = _made_up_plugin(tmp_path, monkeypatch, {'a.nc': _bytes(assembly('a', 'b'), tmp_path)})
    first = package_data('made-up', source=source, output=tmp_path / 'first')
    record = json.loads((first / 'build.json').read_text())['files']
    record['a.nc']['sha1'] = '0' * 40               # no registered copy: the digest decides
    (tmp_path / 'scripts' / 'expected.json').write_text(json.dumps({'made-up': record}))
    _made_up_plugin(tmp_path, monkeypatch, {'a.nc': _bytes(assembly('b', 'a'), tmp_path)})
    package_data('made-up', source=source, output=tmp_path / 'second')
    assert 'check: same content, bytes differ' in capsys.readouterr().out


def _hosted(tmp_path, monkeypatch, files):
    """A made-up plugin whose files are hosted: each registered sha1 is the sha1 of the built file."""
    sha1 = {file: hashlib.sha1(content).hexdigest() for file, content in files.items()}
    return _made_up_plugin(tmp_path, monkeypatch, files, sha1=sha1, reads='brainio'), sha1


@pytest.mark.parametrize('occupant', ['other bytes', 'folder', 'broken link'])
def test_an_occupied_cache_name_that_is_not_the_registered_file_is_refused_and_kept(
        occupant, tmp_path, monkeypatch, offline):
    source, sha1 = _hosted(tmp_path, monkeypatch, {'a.bin': b'registered'})
    place = tmp_path / 'brainio' / sha1['a.bin'] / 'a.bin'
    place.parent.mkdir(parents=True)
    {'other bytes': lambda: place.write_bytes(b'mine'), 'folder': place.mkdir,
     'broken link': lambda: place.symlink_to(tmp_path / 'absent')}[occupant]()
    with pytest.raises(FileExistsError, match=re.escape(str(place))):
        package_data('made-up', source=source)
    assert os.path.lexists(place) and (occupant != 'other bytes' or place.read_bytes() == b'mine')
    assert not (tmp_path / 'brainio' / 'packaged' / 'made-up').exists()


def _occupy_during_the_build(monkeypatch, places):
    """Put a file of the user at each place after the check, before the publication."""
    from brainscore.data import packaging
    check = packaging._check

    def occupying(*args, **kwargs):
        for place in places:
            place.parent.mkdir(parents=True, exist_ok=True)
            place.write_bytes(b'mine')
        return check(*args, **kwargs)
    monkeypatch.setattr(packaging, '_check', occupying)


def test_a_cache_name_occupied_during_the_build_is_not_replaced(tmp_path, monkeypatch, offline):
    source, sha1 = _hosted(tmp_path, monkeypatch, {'a.bin': b'registered'})
    place = tmp_path / 'brainio' / sha1['a.bin'] / 'a.bin'
    _occupy_during_the_build(monkeypatch, [place])
    with pytest.raises(FileExistsError, match=re.escape(str(place))):
        package_data('made-up', source=source)
    assert place.read_bytes() == b'mine'


@pytest.mark.parametrize('failure', ['none', 'second publication', 'record folder'])
def test_a_failure_after_a_publication_deletes_or_replaces_nothing_under_brainio_home(
        failure, tmp_path, monkeypatch, offline):
    source, sha1 = _hosted(tmp_path, monkeypatch, {'a.bin': b'registered a', 'b.bin': b'registered b'})
    places = {file: tmp_path / 'brainio' / value / file for file, value in sha1.items()}
    if failure == 'second publication':           # a user puts a file at the second name during the build
        _occupy_during_the_build(monkeypatch, [places['b.bin']])
    if failure == 'record folder':
        def refuse(*args):
            raise OSError('the record folder cannot be renamed')
        monkeypatch.setattr(os, 'rename', refuse)
    if failure == 'none':
        package_data('made-up', source=source)
        assert all(stat.S_IMODE(place.stat().st_mode) == 0o600 for place in places.values())   # private
        return
    with pytest.raises(RuntimeError, match='published by this call') as failed:
        package_data('made-up', source=source)
    assert str(places['a.bin']) in str(failed.value)
    assert places['a.bin'].read_bytes() == b'registered a'                 # the registered file stays
    if failure == 'second publication':
        assert places['b.bin'].read_bytes() == b'mine'                     # the user's file is untouched
    assert not (tmp_path / 'brainio' / 'packaged' / 'made-up').exists()


def test_a_staging_unlink_error_after_a_link_names_the_published_file(tmp_path, monkeypatch, offline):
    source, sha1 = _hosted(tmp_path, monkeypatch, {'a.bin': b'registered a'})
    place = tmp_path / 'brainio' / sha1['a.bin'] / 'a.bin'
    unlink = os.unlink

    def refuse(path, *args, **kwargs):
        if '.brainscore-build-' in str(path) and not str(path).endswith('.lock'):    # not the lock file
            raise OSError('staging unlink denied')
        return unlink(path, *args, **kwargs)
    monkeypatch.setattr(os, 'unlink', refuse)
    with pytest.raises(RuntimeError, match='staging unlink denied') as failed:
        package_data('made-up', source=source)
    assert str(place) in str(failed.value) and place.read_bytes() == b'registered a'


def test_an_interrupt_after_a_publication_names_the_published_file(tmp_path, monkeypatch, offline):
    source, sha1 = _hosted(tmp_path, monkeypatch, {'a.bin': b'registered a'})
    place = tmp_path / 'brainio' / sha1['a.bin'] / 'a.bin'

    def interrupt(*args):
        raise KeyboardInterrupt
    monkeypatch.setattr(os, 'rename', interrupt)
    with pytest.raises(KeyboardInterrupt) as interrupted:
        package_data('made-up', source=source)
    assert str(place) in '\n'.join(getattr(interrupted.value, '__notes__', []))
    assert place.read_bytes() == b'registered a'


def test_a_second_run_into_the_default_output_of_hosted_files_is_refused_until_it_is_deleted(tmp_path, monkeypatch,
                                                                                            offline):
    import shutil
    source, sha1 = _hosted(tmp_path, monkeypatch, {'a.bin': b'registered a'})
    place, default = tmp_path / 'brainio' / sha1['a.bin'] / 'a.bin', tmp_path / 'brainio' / 'packaged' / 'made-up'
    package_data('made-up', source=source)
    with pytest.raises(FileExistsError, match=re.escape(f'delete the folder {default}, then run the command again')):
        package_data('made-up', source=source)
    shutil.rmtree(default)                          # the remedy, then the command
    package_data('made-up', source=source)
    assert place.read_bytes() == b'registered a' and (default / 'build.json').is_file()


def test_a_relative_brainio_home_is_printed_as_an_absolute_place(tmp_path, monkeypatch, capsys, offline):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('BRAINIO_HOME', 'relative-cache')
    source, sha1 = _hosted(tmp_path, monkeypatch, {'a.bin': b'registered'})
    package_data('made-up', source=source)
    assert f"    {pathlib.Path.cwd() / 'relative-cache' / sha1['a.bin'] / 'a.bin'}\n" in capsys.readouterr().out


@pytest.mark.parametrize('same_bytes', [True, False])
def test_an_explicit_hosted_output_states_the_step_its_outcome_allows(same_bytes, tmp_path, monkeypatch, capsys, offline):
    registered, built = b'x\n1.0\n', b'x\n1.0\n' if same_bytes else b'x\n1.00\n'
    sha1 = hashlib.sha1(registered).hexdigest()
    (tmp_path / 'brainio' / sha1).mkdir(parents=True)
    (tmp_path / 'brainio' / sha1 / 'a.csv').write_bytes(registered)
    source = _made_up_plugin(tmp_path, monkeypatch, {'a.csv': built}, sha1={'a.csv': sha1}, reads='brainio')
    package_data('made-up', source=source, output=tmp_path / 'out')
    printed = capsys.readouterr().out
    assert ('run again without --output' in printed) == same_bytes
    assert ('no packaging run makes a.csv readable' in printed) != same_bytes


def test_the_ewok_error_gives_the_command_that_writes_where_it_reads(offline):
    from brainscore.data.ewok.data import load_prepared
    with pytest.raises(FileNotFoundError) as missing:
        load_prepared()
    assert str(local.REGISTRY['ewok-core-1.0'].resolved()) in str(missing.value)
    assert 'package EWoK-core-1.0' in str(missing.value) and '--output' not in str(missing.value)


def test_a_failed_check_keeps_the_build_and_a_new_run_builds_again(tmp_path, monkeypatch, offline):
    registered = b'x,y\n1.0,a\n'
    sha1 = hashlib.sha1(registered).hexdigest()
    source = _made_up_plugin(tmp_path, monkeypatch, {'table.csv': b'x,y\n1.00,a\n'}, sha1={'table.csv': sha1})

    def kept_folder():
        with pytest.raises(ValueError) as failed:      # no registered copy here: the check fails
            package_data('made-up', source=source, output=tmp_path / 'out')
        lines = str(failed.value).splitlines()
        kept = pathlib.Path(lines[lines.index(next(line for line in lines if 'kept in this folder' in line)) + 1].strip())
        assert 'A new run of the command builds again' in str(failed.value)
        assert 'rm ' not in str(failed.value)                                  # no removal command
        return kept
    first = kept_folder()
    assert first.is_absolute() and stat.S_IMODE(first.stat().st_mode) == 0o700
    assert (first / 'table.csv').read_bytes() == b'x,y\n1.00,a\n'
    assert not (tmp_path / 'out').exists()                                    # the read place is untouched
    second = kept_folder()                                                    # a new run builds again
    assert second != first and sorted(path.name for path in second.iterdir()) == ['table.csv']


def test_a_failure_after_the_check_passed_keeps_no_build(tmp_path, monkeypatch, offline):
    source = _made_up_plugin(tmp_path, monkeypatch, {'table.csv': b'x\n1\n'})
    write_text = pathlib.Path.write_text

    def refuse(self, *args, **kwargs):
        if 'build.json' in self.name:       # the record, or the new file that takes its place
            raise OSError('the record cannot be written')
        return write_text(self, *args, **kwargs)
    monkeypatch.setattr(pathlib.Path, 'write_text', refuse)
    with pytest.raises(OSError, match='the record cannot be written'):
        package_data('made-up', source=source, output=tmp_path / 'out')
    assert not list(tmp_path.glob('.brainscore-*')) and not (tmp_path / 'out').exists()


def test_an_interrupt_during_the_check_names_the_kept_build(tmp_path, monkeypatch, offline):
    from brainscore.data import packaging
    source = _made_up_plugin(tmp_path, monkeypatch, {'table.csv': b'x\n1\n'})

    def interrupt(path):
        raise KeyboardInterrupt
    monkeypatch.setattr(packaging, '_read', interrupt)
    with pytest.raises(KeyboardInterrupt) as interrupted:
        package_data('made-up', source=source, output=tmp_path / 'out')
    kept, = tmp_path.glob('.brainscore-build-*')
    assert str(kept) in '\n'.join(getattr(interrupted.value, '__notes__', []))
    assert (kept / 'table.csv').exists() and not (tmp_path / 'out').exists()


def _fail_at(failure, monkeypatch):
    """Make the build fail inside the builder: in its script, at its check or at its publication."""
    from brainscore.data import packaging
    if failure == 'script':
        def run(command, source, output, work, *args):
            (output / 'half.csv').write_text('x\n')
            raise RuntimeError('made_up_copy stopped: 1')
        monkeypatch.setattr(packaging, '_run', run)
    elif failure == 'check':
        monkeypatch.setattr(packaging, '_check', lambda *args: ('', 'differs'))
    else:
        def rename(*args):
            raise OSError('the publication stopped')
        monkeypatch.setattr(packaging.os, 'rename', rename)


@pytest.mark.parametrize('failure', ['script', 'check', 'publish'])
@pytest.mark.parametrize('output', ['none', 'default', 'other', 'absent'])
def test_a_failure_inside_the_builder_leaves_the_output_as_it_found_it(output, failure, tmp_path, monkeypatch,
                                                                       offline):
    source = _made_up_plugin(tmp_path, monkeypatch, {'table.csv': b'x\n1\n'})
    folder = tmp_path / 'home' / 'packaged' / 'made-up'
    given = {'none': None, 'default': folder, 'other': tmp_path / 'other', 'absent': tmp_path / 'absent'}[output]
    if output == 'other':                          # another empty folder given as output: refused
        given.mkdir()
        given.chmod(0o700)
        folder, before = given, (given.stat().st_ino, 0o700)
    _fail_at(failure, monkeypatch)
    with pytest.raises((RuntimeError, ValueError, OSError)):
        package_data('made-up', source=source, output=given)
    if output != 'other':                          # the call made no folder that stays
        assert not os.path.lexists(given or folder)
    else:
        assert (folder.stat().st_ino, stat.S_IMODE(folder.stat().st_mode)) == before and not any(folder.iterdir())
    if failure != 'check':                         # only a build that a failed check stopped is kept
        assert not list(tmp_path.glob('**/.brainscore-*'))


def test_a_readme_of_a_script_not_written_yet_has_no_record_and_a_missing_dependency_is_raised(
        tmp_path, monkeypatch):
    absent = DataBuilder(source='s', access='a', layout='l', needs='n', writes='w',
                         build='python -m brainscore.data.ewok.data_packaging.not_written_yet {output}')
    assert 'no sha1 is recorded' in absent.readme('absent')               # the package exists, the script not
    (tmp_path / 'plugin_with_a_need').mkdir()
    (tmp_path / 'plugin_with_a_need' / '__init__.py').write_text('import a_package_that_is_not_installed\n')
    monkeypatch.syspath_prepend(str(tmp_path))
    needs = dataclasses.replace(absent, build='python -m plugin_with_a_need.script {output}')
    with pytest.raises(ModuleNotFoundError, match='a_package_that_is_not_installed'):
        needs.readme('needs')


def test_a_file_with_no_expected_record_states_its_counts(tmp_path, monkeypatch, capsys, offline):
    source = _made_up_plugin(tmp_path, monkeypatch, {'table.csv': b'x\n1\n2\n'})
    output = package_data('made-up', source=source, output=tmp_path / 'out')
    assert 'check: no expected record: rows 2' in capsys.readouterr().out
    assert json.loads((output / 'build.json').read_text())['files']['table.csv']['check'] == \
        'no expected record: rows 2'


@pytest.mark.parametrize('listed', [True, False], ids=['builds', 'fails'])
def test_lahner_time_series_reads_the_source_and_never_changes_it(tmp_path, monkeypatch, offline, listed):
    _without_record('Lahner2024-fMRI-timeresolved', monkeypatch)
    lahner = _source_module('lahner2024')
    lahner.stand_in_nibabel(monkeypatch)
    source = tmp_path / 'ds005165'
    key = lahner.make_run(source)
    before = _tree(source)
    # The bucket listing names the run (or nothing); a download of a file the source holds fails.
    def aws(argv):
        if argv[1:3] != ['s3', 'ls']:
            pytest.fail(f'downloaded a file the source holds: {argv}')
        named = listed and argv[-1].endswith('/sub-01/') and 'task-test' in key
        return types.SimpleNamespace(stdout=f'2026-01-01 00:00:00 1 {key}\n' if named else '', returncode=0)
    offline.programs['aws'] = aws
    built = [tmp_path / 'out']
    if listed:
        output = package_data('Lahner2024-fMRI-timeresolved', source=source, output=built[0])
        assert (output / 'assy_Lahner2024-fMRI-timeresolved.nc').exists()
    else:
        with pytest.raises(RuntimeError):
            package_data('Lahner2024-fMRI-timeresolved', source=source, output=built[0])
        assert not built[0].exists()
    assert _tree(source) == before
    assert not list(tmp_path.glob('.brainscore-*'))


def test_algonauts_fails_as_a_whole_when_a_participant_lacks_its_input(tmp_path, offline):
    _source_module('algonauts2025').make_source(tmp_path / 'native', participants=(1, 3, 5))
    with pytest.raises(LocalDataMissing) as missing:
        package_data('Algonauts2025-friends', source=tmp_path / 'native', output=tmp_path / 'out')
    assert 'algonauts2025_friends_sub02.nc' in str(missing.value)
    assert data_builder_registry['Algonauts2025-friends']().access in str(missing.value)
    assert not (tmp_path / 'out').exists()


@pytest.mark.skipif(__import__('shutil').which('ffmpeg') is None, reason='ffmpeg is needed')
def test_algonauts_builds_every_file_the_registered_benchmarks_read(tmp_path, monkeypatch, offline):
    _without_record('Algonauts2025-friends', monkeypatch)
    from brainscore.data.algonauts2025 import per_scan_stimuli, scans_per_stimulus
    algonauts = _source_module('algonauts2025')
    algonauts.make_source(tmp_path / 'native', film=algonauts.make_film(tmp_path / 'film.mkv'))
    output = package_data('Algonauts2025-friends', source=tmp_path / 'native', output=tmp_path / 'out')
    # Read the result as the benchmarks do: the registered loaders, then the media table of each variant.
    for participant, media in ((1, ['frames']), (1, ['clips']), (1, ['clips', 'sound']), (2, ['frames']),
                               (3, ['frames']), (5, ['frames'])):
        assembly = brainscore.load_dataset(f'Algonauts2025-friends-sub{participant:02d}', root=output)
        films = brainscore.load_stimulus_set('Algonauts2025-friends', root=output)
        table = per_scan_stimuli(films, scans_per_stimulus(assembly), media, 'friends', participant, output)
        assert len(table) == assembly.sizes['presentation'] == 3


@pytest.mark.skipif(__import__('shutil').which('ffmpeg') is None, reason='ffmpeg is needed')
def test_the_algonauts_recovery_command_reads_the_folder_the_benchmark_names(tmp_path, monkeypatch, offline):
    _without_record('Algonauts2025-friends', monkeypatch)
    from brainscore.data.__main__ import main
    # The competition files are in the one source folder.
    algonauts = _source_module('algonauts2025')
    algonauts.make_source(tmp_path / 'home' / 'sources' / 'algonauts2025',
                          film=algonauts.make_film(tmp_path / 'film.mkv'))
    prepared = local.REGISTRY['algonauts2025-prepared'].resolved()
    with pytest.raises(LocalDataMissing) as missing:
        local.check_benchmark_assets('Algonauts2025-friends-sub01')
    # Run the command the message gives, as written, with the folder it names.
    command = str(missing.value).split('Then run:')[1].split('\n')[1].strip()
    assert main(shlex.split(command)[3:]) == 0
    local.check_benchmark_assets('Algonauts2025-friends-sub01')
    assert brainscore.load_dataset('Algonauts2025-friends-sub01', root=prepared).sizes['presentation'] == 3


@pytest.mark.skipif(__import__('shutil').which('ffmpeg') is None, reason='ffmpeg is needed')
def test_algonauts_packaged_from_the_common_source_folder_passes_the_benchmark_check(
        tmp_path, monkeypatch, offline):
    _without_record('Algonauts2025-friends', monkeypatch)
    # Two steps: the source in the one source folder, package_data, then the benchmark's pre-check.
    source = _source_of('Algonauts2025-friends')(tmp_path, monkeypatch, offline)
    (tmp_path / 'home' / 'sources').mkdir(parents=True)
    source.rename(tmp_path / 'home' / 'sources' / 'algonauts2025')
    package_data('Algonauts2025-friends')
    assert (tmp_path / 'home' / 'algonauts2025-prepared').is_dir()
    local.check_benchmark_assets('Algonauts2025-friends-sub01')


@pytest.mark.skipif(__import__('shutil').which('ffmpeg') is None, reason='ffmpeg is needed')
def test_the_lahner_sound_manifest_names_files_that_exist_after_the_build(tmp_path, monkeypatch, offline):
    import json
    _source_module('lahner2024').make_clips(tmp_path / 'clips', monkeypatch)
    output = package_data('lahner2024-sound', output=tmp_path / 'sound')
    manifest = json.loads((output / 'manifest.json').read_text())
    assert len(manifest['entries']) == 2
    for entry in manifest['entries']:
        assert (output / entry['audio_path']).is_file()


# --- every builder through the public command --------------------------------------

def _made_up_sources(plugins, package='brainscore.data') -> dict:
    """``{data identifier: its made-up source}``: ``SOURCES`` of the ``test_source.py`` of each plugin folder."""
    return {name: source for plugin in plugins if (plugin / 'test_source.py').exists()
            for name, source in getattr(importlib.import_module(f'{package}.{plugin.name}.test_source'),
                                        'SOURCES', {}).items()}


def _without_a_source(registry, plugins, sources) -> list:
    """What to add, and where, for each build that no made-up source runs."""
    builds = {}         # the data identifiers of each build: the keys of one factory
    for name, factory in registry.items():
        if factory().build:
            builds.setdefault(id(factory), []).append(name)
    folders = {name: plugin for plugin in plugins
               for name in re.findall(r"data_builder_registry\['([^']+)'\]", (plugin / '__init__.py').read_text())}
    return [f'{", ".join(names)}: add a tiny made-up source to '
            f'{folders.get(names[0], "the plugin folder")}/test_source.py: '
            f"SOURCES = {{'{names[0]}': make_source}}, where make_source(tmp_path, monkeypatch, offline) writes the "
            f'source under tmp_path and returns its folder. See docs/guides/add_data.md, "The made-up source".'
            for names in builds.values() if not set(names) & set(sources)]


def _by_identifier(registry, sources) -> dict:
    """``{data identifier: the made-up source of its build}``: a source holds for each data identifier of its build,
    whichever of them ``SOURCES`` names."""
    found = {id(registry[name]): source for name, source in sources.items() if name in registry}
    return {name: found[id(factory)] for name, factory in registry.items() if id(factory) in found}


SOURCES = _made_up_sources(PLUGINS)
SOURCE_OF = _by_identifier(data_builder_registry, SOURCES)      # made here: a test may replace a factory
# One absent source fails one test, the gate, which says what to add; a test that needs the source is skipped.
ABSENT = 'no made-up source: see test_every_builder_has_a_made_up_source_in_its_plugin_folder'


def _source_of(name):
    return SOURCE_OF[name] if name in SOURCE_OF else pytest.skip(f'{name}: {ABSENT}')


def _source_module(plugin):
    """The ``test_source.py`` of a plugin folder, for a test that uses its helpers."""
    if not (DATA / plugin / 'test_source.py').exists():
        pytest.skip(f'{plugin}: {ABSENT}')
    return importlib.import_module(f'brainscore.data.{plugin}.test_source')


UPLOAD_FLAGS = {'LeBel2023-UTS03': '--upload', 'Lahner2024-fMRI-timeresolved': '--upload-to-s3',
                'Lahner2024-fMRI-timeresolved-motion': '--upload-to-s3'}


def test_every_builder_has_a_made_up_source_in_its_plugin_folder():
    # Intended gate: a new builder gets a tiny made-up source, so the test below runs it.
    wrong = _without_a_source(data_builder_registry, PLUGINS, SOURCES)
    wrong += [f'SOURCES of a test_source.py names {name!r}, which no plugin registers as a build'
              for name in sorted(set(SOURCES) - set(data_builder_registry))]
    assert not wrong, '\n'.join(wrong)


def _run_with_other_sources(tmp_path, change, tests):
    """This file, run on a copy of the package whose ``test_source.py`` files ``change(data folder)`` changed: the
    exit code, the counts of pytest and the output."""
    shutil.copytree(DATA.parent, tmp_path / 'brainscore', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    change(tmp_path / 'brainscore' / 'data')
    # The first -p imports the copy (from the working folder) before pytest puts the checkout on the path.
    done = subprocess.run([sys.executable, '-m', 'pytest', '-p', 'brainscore.validation.cpu_profile', '-q', '-p',
                           'no:cacheprovider', '-k', f'({tests}) and not through_the_public_command', __file__],
                          cwd=tmp_path, capture_output=True, text=True, timeout=300)
    counts = {kind: int(n) for n, kind in re.findall(r'(\d+) (\w+)', done.stdout.strip().splitlines()[-1])}
    return done.returncode, counts, done.stdout + done.stderr


def test_absent_and_misspelled_sources_fail_only_the_gate_which_names_each_file(tmp_path):
    def change(data):
        for path in data.glob('*/test_source.py'):
            path.unlink()
        (data / 'ewok' / 'test_source.py').write_text("SOURCES = {'EWoK-core': None}\n")
    code, counts, output = _run_with_other_sources(
        tmp_path, change, 'every_builder or planted or rajalingham or lahner or algonauts or lebel or rebuilt')
    assert code == 1 and counts['failed'] == 1 and 'error' not in counts and 'errors' not in counts, output
    for plugin, name in (('lebel2023', 'LeBel2023-UTS03'), ('algonauts2025', 'Algonauts2025-friends'),
                         ('rajalingham2018_2afc', 'rajalingham2018-2afc'), ('ewok', 'EWoK-core-1.0')):
        folder = tmp_path / 'brainscore' / 'data' / plugin
        assert f"{folder}/test_source.py: SOURCES = {{'{name}': make_source}}" in output
    assert "names 'EWoK-core', which no plugin registers as a build" in output


def test_a_source_under_any_data_identifier_of_a_build_serves_each_test_of_the_build(tmp_path):
    def change(data):
        for plugin, name, other in (('lebel2023', 'LeBel2023-UTS03', 'LeBel2023-UTS03-words'),
                                    ('lahner2024', 'Lahner2024-fMRI-timeresolved', 'Lahner2024-fMRI-timeresolved-events')):
            path = data / plugin / 'test_source.py'
            text = path.read_text()
            assert f"'{name}': " in text
            path.write_text(text.replace(f"'{name}': ", f"'{other}': "))
    code, counts, output = _run_with_other_sources(
        tmp_path, change, 'test_every_builder_has or test_a_planted_upload or test_the_lebel_source or test_a_rebuilt_hosted')
    assert code == 0 and set(counts) <= {'passed', 'deselected', 'warning', 'warnings'}, output
    assert counts['passed'] == 3 + len(UPLOAD_FLAGS), output       # the gate, the two LeBel tests, the uploads


def test_a_plugin_loads_without_its_made_up_source():
    code = ('import sys, brainscore\n'
            'for registry in (brainscore.data_registry, brainscore.stimulus_set_registry): len(registry)\n'
            'for factory in brainscore.data_builder_registry.values(): factory()\n'
            "print([name for name in sys.modules if name.endswith('.test_source')])")
    done = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert done.stdout.strip().splitlines()[-1:] == ['[]'], done.stdout + done.stderr


def test_the_gate_covers_a_plugin_made_from_the_template_with_edits_in_its_own_folder_only(
        tmp_path, monkeypatch, offline):
    from brainscore.new import make
    for name in ('data_registry', 'stimulus_set_registry', 'data_builder_registry'):
        monkeypatch.setattr(brainscore, name, {})
    package = tmp_path / 'made_up_lab'
    package.mkdir()
    (package / '__init__.py').touch()
    plugin = make('data', 'made-up-data', package=package, templates=pathlib.Path(__file__).parents[2] / 'templates')
    # What an author adds in the folder: a script, and its command in the builder.
    (plugin / 'data_packaging').mkdir()
    (plugin / 'data_packaging' / 'package.py').write_text(
        'import shutil, sys\nshutil.copytree(sys.argv[1], sys.argv[2], dirs_exist_ok=True)\n')
    registration = (plugin / '__init__.py').read_text()
    command = 'python -m made_up_lab.data.made_up_data.data_packaging.package {source} {output}'
    (plugin / '__init__.py').write_text(registration.replace(
        "    needs='none.',\n", f"    needs='none.',\n    build='{command}',\n"))
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.import_module('made_up_lab.data.made_up_data')
    registered = brainscore.data_builder_registry
    sources = _made_up_sources([plugin], 'made_up_lab.data')
    assert _without_a_source(registered, [plugin], sources) == []
    for name, factory in registered.items():
        monkeypatch.setitem(data_builder_registry, name, factory)
    source = sources['made-up-data'](tmp_path, monkeypatch, offline)
    output = package_data('made-up-data', source=source, output=tmp_path / 'out')
    assert (output / 'responses.csv').read_bytes() == (source / 'responses.csv').read_bytes()
    (plugin / 'test_source.py').unlink()
    lacking, = _without_a_source(registered, [plugin], _made_up_sources([plugin], 'made_up_lab.data'))
    assert f"{plugin}/test_source.py: SOURCES = {{'made-up-data': make_source}}" in lacking


def _package(name, tmp_path, monkeypatch, offline):
    from brainscore.data.__main__ import main
    source = _source_of(name)(tmp_path, monkeypatch, offline)
    _without_record(name, monkeypatch)
    arguments = ['package', name, '--output', str(tmp_path / 'out')] + (
        ['--accept-licence'] if '{accept}' in data_builder_registry[name]().build else [])
    return main(arguments + (['--source', str(source)] if source else []))


@pytest.mark.skipif(__import__('shutil').which('ffmpeg') is None, reason='ffmpeg is needed')
@pytest.mark.parametrize('name', sorted(
    name for name in SOURCES if name in SOURCE_OF and data_builder_registry[name]().build))
def test_every_builder_runs_through_the_public_command_and_uploads_nothing(name, tmp_path, monkeypatch, offline):
    assert _package(name, tmp_path, monkeypatch, offline) == 0
    written = [p for p in (tmp_path / 'out').rglob('*') if p.is_file() and p.name != 'build.json']
    assert written, f'{name} wrote nothing'


@pytest.mark.parametrize('name', sorted(UPLOAD_FLAGS))
def test_a_planted_upload_fails(name, tmp_path, monkeypatch, offline):
    builder = data_builder_registry[name]()
    monkeypatch.delitem(data_builder_registry, name)
    monkeypatch.setitem(data_builder_registry, name,
                        lambda: dataclasses.replace(builder, build=f'{builder.build} {UPLOAD_FLAGS[name]}'))
    with pytest.raises(AssertionError, match='nothing may be uploaded'):
        _package(name, tmp_path, monkeypatch, offline)
    assert not (tmp_path / 'out').exists()


def test_the_lebel_source_pickle_is_read_in_the_source_folder_of_the_data_home(tmp_path, monkeypatch, offline):
    from brainscore.data.lebel2023 import data
    with pytest.raises(LocalDataMissing, match=re.escape(str(tmp_path / 'home' / 'sources' / 'lebel2023'))):
        data.build()
    source = _source_of('LeBel2023-UTS03')(tmp_path, monkeypatch, offline)
    (tmp_path / 'home' / 'sources').mkdir(parents=True)
    source.rename(tmp_path / 'home' / 'sources' / 'lebel2023')     # the folder package_data reads
    stimuli, assembly = data.build()
    assert len(stimuli) == assembly.sizes['presentation'] == 6


def test_a_rebuilt_hosted_file_goes_where_the_loader_reads_it(tmp_path, monkeypatch, capsys, offline):
    from brainscore.data.lebel2023 import hosted
    from brainscore_core.supported_data_standards.brainio import fetch
    from brainscore_core.supported_data_standards.brainio.s3 import get_path
    builder = data_builder_registry['LeBel2023-UTS03']()
    assert _package('LeBel2023-UTS03', tmp_path, monkeypatch, offline) == 0     # --output: learn the made-up sha1
    built = {file: _sha1(tmp_path / 'out' / file) for file in builder.sha1}
    monkeypatch.delitem(data_builder_registry, 'LeBel2023-UTS03')
    monkeypatch.setitem(data_builder_registry, 'LeBel2023-UTS03', lambda: dataclasses.replace(builder, sha1=built))
    capsys.readouterr()
    record = package_data('LeBel2023-UTS03', source=tmp_path / 'lebel')
    assert record == tmp_path / 'brainio' / 'packaged' / 'lebel2023'
    assert sorted(p.name for p in record.iterdir()) == ['build.json']
    printed = capsys.readouterr().out
    for file, sha1 in built.items():
        assert f"    {tmp_path / 'brainio' / sha1 / file}" in printed
    assert 'The loader reads each placed file there in place of the download. No more steps.' in printed
    # The loader reads it with no download.
    monkeypatch.setattr(fetch, 'get_local_data_path', lambda: str(tmp_path / 'brainio'))
    file = f'stimulus_{hosted.TR_STIMULI_ID}.csv'
    path = get_path(hosted.TR_STIMULI_ID, 'csv', hosted.BUCKET, hosted.VERSION_ID['TR stimuli'], built[file],
                    filename_prefix='stimulus_', folder_name=hosted.FOLDER)
    assert _sha1(pathlib.Path(path)) == built[file]


@pytest.mark.skipif(__import__('shutil').which('ffmpeg') is None, reason='ffmpeg is needed')
def test_algonauts_fails_as_a_whole_when_an_assembly_names_an_absent_film(tmp_path, offline):
    import h5py
    source = _source_of('Algonauts2025-friends')(tmp_path, None, offline)
    # The fMRI of every participant also holds a second film, whose file the source lacks.
    for h5_path in source.glob('fmri/sub-0*/func/*.h5'):
        with h5py.File(h5_path, 'a') as h5:
            h5['ses-001_task-s01e02a'] = np.zeros((3, 1000), dtype=np.float32)
    before = _tree(source)
    with pytest.raises(LocalDataMissing) as missing:
        package_data('Algonauts2025-friends', source=source, output=tmp_path / 'out')
    assert 'friends_s01e02a' in str(missing.value)
    assert not (tmp_path / 'out').exists()
    assert not list(tmp_path.glob('.brainscore-*'))
    assert _tree(source) == before


def test_missing_prepared_data_names_its_place_in_the_data_home_and_the_command(tmp_path, offline):
    with pytest.raises(LocalDataMissing) as missing:
        local.check_benchmark_assets('Algonauts2025-friends-sub01')
    assert str(tmp_path / 'home' / 'algonauts2025-prepared') in str(missing.value)
    command = str(missing.value).split('Then run:')[1].split('\n')[1].strip()
    assert command == 'python -m brainscore.data package Algonauts2025-friends'


@pytest.mark.parametrize('record', sorted(DATA.glob('*/data_packaging/expected.json')),
                         ids=lambda path: path.parts[-3])
def test_every_expected_record_holds_what_the_check_reads(record):
    # The entries a cloud run copied from build.json: each is keyed by a registered name, then by a file.
    entries = json.loads(record.read_text())
    assert entries
    folders = {factory().folder or name for name, factory in data_builder_registry.items()}
    for name, files in entries.items():
        assert name in folders, f'{record}: {name} is not the folder of a registered build'
        assert files, f'{record}: {name} records no file'
        for file, entry in files.items():
            assert re.fullmatch(r'[0-9a-f]{40}', entry['sha1']), f'{record}: {file} has no sha1'
            # An exact digest or a reference record, not both: the digest decides first, so a record beside it
            # would never be read.
            assert entry.get('digest') is None or re.fullmatch(r'[0-9a-f]{40}', entry['digest']), \
                f'{record}: {file} has no exact digest'
            assert entry.get('record') is None or (isinstance(entry['record'], dict) and entry.get('digest') is None
                                                   and entry['record'].get('sample') == 20_000), \
                f'{record}: {file} has a reference record beside a digest, or not of 20,000 sampled values'


def test_the_package_ships_each_data_file_of_the_data_plugins(tmp_path):
    # The Rebuild gate above reads the READMEs from the imported package, and the plugins read their tables and
    # records (such as things_eeg2/osf_source.csv and packaged.sha256) at run time, so the wheel must hold each
    # file of brainscore/data that is not Python.
    from tests.test_harnesses.test_coggym_packaging import _packaged_files
    names = _packaged_files(tmp_path)
    wanted = [f'brainscore/data/{plugin.name}/README.md' for plugin in PLUGINS]
    wanted += [path.relative_to(DATA.parents[1]).as_posix() for path in sorted(DATA.rglob('*'))
               if path.is_file() and path.suffix not in ('.py', '.pyc') and not path.name.startswith('.')
               and '__pycache__' not in path.parts]
    assert 'brainscore/data/things_eeg2/packaged.sha256' in wanted
    assert [name for name in wanted if name not in names] == []


def test_a_printed_command_quotes_every_path(tmp_path, monkeypatch, offline):
    # Folders with spaces: a command line that names one must quote it, or the message prints no command.
    shared = tmp_path / 'shared data'
    monkeypatch.setenv('BRAINSCORE_DATA_HOME', str(shared / 'home'))
    registered = b'x\n1.0\n'
    source = _made_up_plugin(tmp_path, monkeypatch, {'table.csv': b'x\n1.00\n'},
                             sha1={'table.csv': hashlib.sha1(registered).hexdigest()})
    messages = []
    with pytest.raises(ValueError) as failed:                     # a failed check
        package_data('made-up', source=source, output=shared / 'out')
    messages.append(str(failed.value))
    with pytest.raises(LocalDataMissing) as missing:              # a missing source
        package_data('EWoK-core-1.0', source=shared / 'no source')
    messages.append(str(missing.value))
    for asset in local.REGISTRY.values():                         # a missing local asset
        messages.append(asset.instructions())
    # The one message whose command takes a real path: the Algonauts missing-media message.
    from brainscore.data.algonauts2025 import per_scan_stimuli
    root = shared / "lab's prepared"
    film = shared / 'm1.mkv'
    film.write_bytes(b'')
    with pytest.raises(FileNotFoundError) as media:
        per_scan_stimuli(pd.DataFrame({'stimulus_id': ['m1'], 'video_path': [str(film)]}), {'m1': 2},
                         ['frames'], 'friends', 1, root)
    arguments = shlex.split(str(media.value).split('`')[1])
    assert arguments[arguments.index('--prepared-root') + 1] == str(root)
    for message in messages:
        for line in message.splitlines():
            if re.search(r'\b(python -m|rm|mv|cp|mkdir)\s', line):
                for path in re.findall(rf"{re.escape(str(shared))}[^'\n]*", line):
                    assert shlex.quote(path.rstrip('.')) in line, f'unquoted path in: {line}'


def test_each_data_identifier_of_a_build_reaches_its_one_build_and_the_text_names_them_all(
        tmp_path, monkeypatch, capsys):
    from brainscore.data import packaging
    monkeypatch.setenv('BRAINSCORE_DATA_HOME', str(tmp_path / 'home'))
    monkeypatch.setenv('BRAINIO_HOME', str(tmp_path / 'brainio'))
    monkeypatch.setattr(packaging, '_lacks', lambda source, patterns: '')
    reached = {}
    monkeypatch.setattr(packaging, '_package', lambda name, builder, native, destination, *rest: (name, destination,
                                                                                                    rest[-1]))
    builds = {}
    for identifier, factory in data_builder_registry.items():
        builds.setdefault(id(factory), []).append(identifier)
        builder = factory()
        if builder.cannot:
            with pytest.raises(NotImplementedError) as refused:
                package_data(identifier)
            reached[identifier] = str(refused.value).split(' cannot be packaged')[0]
        elif not builder.build:
            assert package_data(identifier) is None
            reached[identifier] = capsys.readouterr().out.split(': nothing to package')[0]
        else:
            reached[identifier] = package_data(identifier, source=tmp_path, accept_licence=True)
    assert any(len(names) > 1 for names in builds.values())
    for names in builds.values():
        assert len({str(reached[name]) for name in names}) == 1, f'{names} reach different builds'
        result = reached[names[0]]
        shown = result if isinstance(result, str) else ', '.join(result[2])
        assert sorted(shown.split(', ')) == sorted(names), f'{names}: the text names {shown}'


def test_a_build_folder_or_a_local_asset_that_is_not_a_data_identifier_is_refused_with_the_near_names(capsys):
    from brainscore.data.__main__ import main
    folders = {factory().folder for factory in data_builder_registry.values()} - set(data_builder_registry) - {''}
    assert {'lebel2023', 'ewok', 'cneuromod-mario-timeseries'} <= folders
    for folder in folders:
        with pytest.raises(ValueError, match=f"Data identifier '{folder}' not found .* Near names: "):
            package_data(folder)
        with pytest.raises(SystemExit) as stopped:
            main(['package', folder])
        assert stopped.value.code == 2
    assets = set(local.REGISTRY) - set(data_builder_registry)
    assert 'ewok-core-1.0' in assets
    for name in folders | assets:
        capsys.readouterr()
        assert main([name]) == 1
        assert f"Data identifier '{name}' not found" in capsys.readouterr().out
    assert 'ewok-core-1.0 (stimuli) is required' in (main(['EWoK-core-1.0']), capsys.readouterr().out)[1]

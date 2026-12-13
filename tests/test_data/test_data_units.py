"""The command in each state of the default output: a unit (the whole output of a builder with no parts, or one
part) comes from one run. Each row ends in a readable output, or in a refusal whose remedy the test runs."""
import json
import re

import pytest

from brainscore.data import package_data
from brainscore.data._local_build import intact
from tests.test_data.test_data_packaging import _made_up_plugin, offline  # noqa: F401
from tests.test_data.test_data_parts import source  # noqa: F401

pytestmark = pytest.mark.unit

STATES = ['absent', 'intact', 'one listed file absent', 'one listed file changed', 'one unlisted file',
          'shared table differs', 'staging left by a killed run', 'a part of another source']


def _readable(default, expected):
    """Every file that build.json lists agrees with it, and the files are ``expected`` (relative path to text)."""
    record = json.loads((default / 'build.json').read_text())
    assert all(intact(default / relative, entry) for relative, entry in record['files'].items())
    assert {relative: (default / relative).read_text() for relative in record['files']} == expected
    return record


def _killed_run(default):
    """What a killed run leaves: its lock, and its staging folder with a stale file and an unfinished one."""
    staging = default.with_name(f'.brainscore-build-{default.name}')
    (staging / 'b').mkdir(parents=True)
    (staging / 'b' / 'values.csv').write_text('stale\n')
    (staging / '.values.csv.x1y2.part').write_text('half')
    default.with_name(f'.brainscore-build-{default.name}.lock').write_text('')


def _inodes(folder) -> dict:
    """The inode of each file under ``folder``."""
    return {path.relative_to(folder).as_posix(): path.stat().st_ino for path in folder.rglob('*') if path.is_file()}


def _remedy(error) -> list:
    """The arguments of the command that a refusal names."""
    return re.search(r'`python -m brainscore\.data (package [^`]+)`', str(error)).group(1).split()


@pytest.mark.parametrize('state', STATES)
def test_the_whole_command_of_a_builder_with_no_parts_in_each_state(state, tmp_path, monkeypatch, capsys, offline):
    from brainscore.data.__main__ import main
    files = {'a.csv': b'x\n1\n', 'b.csv': b'x\n2\n'}
    source = _made_up_plugin(tmp_path, monkeypatch, files)
    default = tmp_path / 'home' / 'packaged' / 'made-up'
    if state == 'a part of another source':     # no parts: the output of another source with a file absent
        other = tmp_path / 'other'
        other.mkdir()
        (other / 'a.csv').write_bytes(b'x\n7\n')
        (other / 'b.csv').write_bytes(b'x\n8\n')
        package_data('made-up', source=other)
        (default / 'b.csv').unlink()
    elif state == 'staging left by a killed run':
        default.parent.mkdir(parents=True)
        _killed_run(default)
    elif state != 'absent':
        package_data('made-up', source=source)
    inode = default.exists() and (default / 'a.csv').exists() and (default / 'a.csv').stat().st_ino
    {'one listed file absent': lambda: (default / 'b.csv').unlink(),
     'one listed file changed': lambda: (default / 'b.csv').write_text('x\n9\n'),
     'one unlisted file': lambda: (default / 'notes.txt').write_text('mine\n'),
     'shared table differs': lambda: (source / 'b.csv').write_bytes(b'x\n3\n')}.get(state, lambda: None)()
    capsys.readouterr()
    if state == 'staging left by a killed run':
        with pytest.raises(FileExistsError, match='delete .*lock and run again'):
            package_data('made-up', source=source)
        default.with_name('.brainscore-build-made-up.lock').unlink()       # the step that the refusal names
    assert main(['package', 'made-up', '--source', str(source)]) == 0
    printed = capsys.readouterr().out
    expected = {'a.csv': 'x\n1\n', 'b.csv': 'x\n2\n'}
    if state == 'shared table differs':          # no shared tables: the output is intact, of one earlier run
        assert 'nothing to do' in printed
    _readable(default, expected)
    if state in ('intact', 'one unlisted file', 'shared table differs'):
        assert 'nothing to do' in printed and (default / 'a.csv').stat().st_ino == inode
    if state in ('one listed file absent', 'one listed file changed', 'a part of another source'):
        assert 'the output is built again from this run' in printed
    if state == 'one listed file changed':
        assert (default / 'a.csv').stat().st_ino != inode           # each file of the unit from this run
    if state == 'one unlisted file':
        assert (default / 'notes.txt').read_text() == 'mine\n' and 'left where they are: notes.txt' in printed
    assert not list(default.parent.glob('.brainscore-*'))


def _setup_parts(state, source, default, command, tmp_path, monkeypatch):
    """The state of the default output of the made-up builder with parts (a, b and the shared table shared.csv)."""
    if state == 'staging left by a killed run':
        default.parent.mkdir(parents=True)
        _killed_run(default)
        return
    if state == 'a part of another source':     # the part a of a source whose shared table differs
        other = tmp_path / 'other'
        other.mkdir()
        for file, text in (('shared.csv', 'y\n2\n'), ('a.txt', '7'), ('b.txt', '8')):
            (other / file).write_text(text)
        package_data('made-up-parts', source=other, part='a')
        return
    if state == 'absent':
        return
    if command == 'whole':
        package_data('made-up-parts', source=source)
    else:
        for part in ('a',) if state == 'shared table differs' else ('a', 'b'):
            package_data('made-up-parts', source=source, part=part)
    {'one listed file absent': lambda: (default / 'b' / 'values.csv').unlink(),
     'one listed file changed': lambda: (default / 'b' / 'values.csv').write_text('x\n9\n'),
     'one unlisted file': lambda: (default / 'notes.txt').write_text('mine\n'),
     'shared table differs': lambda: (source / 'shared.csv').write_text('y\n3\n')}.get(state, lambda: None)()


@pytest.mark.parametrize('state', STATES)
@pytest.mark.parametrize('command', ['whole', 'part'])
def test_each_command_of_a_builder_with_parts_in_each_state(command, state, source, tmp_path, monkeypatch, capsys):
    from brainscore.data.__main__ import main
    monkeypatch.setenv('BRAINIO_HOME', str(tmp_path / 'brainio'))
    default = tmp_path / 'home' / 'packaged' / 'made-up-parts'
    _setup_parts(state, source, default, command, tmp_path, monkeypatch)
    before = _inodes(default)
    capsys.readouterr()
    arguments = ['package', 'made-up-parts', '--source', str(source), *(['--part', 'b'] if command == 'part' else [])]
    if state == 'staging left by a killed run':
        with pytest.raises(FileExistsError, match='delete .*lock and run again'):
            package_data('made-up-parts', source=source, part='b' if command == 'part' else None)
        default.with_name('.brainscore-build-made-up-parts.lock').unlink()     # the step that the refusal names
    refused = command == 'part' and state in ('shared table differs', 'a part of another source')
    if refused:                                  # the part makes a shared table that differs: nothing is changed
        with pytest.raises(ValueError, match='shared tables that differ.*Nothing is changed') as error:
            package_data('made-up-parts', source=source, part='b')
        assert _inodes(default) == before
        assert _remedy(error.value) == ['package', 'made-up-parts', '--source', str(source)]
        arguments = _remedy(error.value)         # the whole command, which the refusal names
    assert main(arguments) == 0
    printed = capsys.readouterr().out
    shared = 'y\n3\n' if state == 'shared table differs' else 'y\n1\n'
    both = command == 'whole' or refused or state not in ('absent', 'staging left by a killed run')
    expected = {'shared.csv': shared, 'b/values.csv': 'x\n2\n', 'b/done.json': '{}',
                **({'a/values.csv': 'x\n1\n', 'a/done.json': '{}'} if both else {})}
    record = _readable(default, expected)
    if state in ('intact', 'one unlisted file'):
        assert 'nothing to do' in printed and _inodes(default) == before      # nothing is changed
    if state == 'one unlisted file':
        assert (default / 'notes.txt').read_text() == 'mine\n' and 'left where they are: notes.txt' in printed
    if command == 'whole' or refused:
        assert 'parts' not in record             # every part of one run
    assert not list(default.parent.glob('.brainscore-*'))


def test_an_intact_part_empties_the_staging_folder_that_an_earlier_run_left(source, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv('BRAINIO_HOME', str(tmp_path / 'brainio'))
    default = tmp_path / 'home' / 'packaged' / 'made-up-parts'
    for part in ('a', 'b'):
        package_data('made-up-parts', source=source, part=part)
    staging = default.with_name(f'.brainscore-build-{default.name}')
    (staging / 'b').mkdir(parents=True)
    (staging / 'b' / 'values.csv').write_text('stale\n')
    before = _inodes(default)
    capsys.readouterr()
    package_data('made-up-parts', source=source, part='b')
    assert 'nothing to do' in capsys.readouterr().out and _inodes(default) == before
    assert not staging.exists()

"""``package_data(name, part=...)``: a part is added to an existing output, a unit (a part, or the
whole output) is built again in full, and no run continues the staging files of a stopped run. A
made-up plugin whose script writes one folder per part, and the NSD plugin on its made-up store."""
import json
import os
import sys

import numpy as np
import pytest

from brainscore import data_builder_registry
from brainscore.data import DataBuilder, package_data

pytestmark = pytest.mark.unit

SCRIPT = '''
import json, os, pathlib, sys
source, out, part = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else ''
log = source / 'built.txt'
(out / 'shared.csv').write_text((source / 'shared.csv').read_text())
for name in [part] if part else ['a', 'b']:
    if (out / name.lower() / 'done.json').is_file():
        continue
    if name == os.environ.get('MADE_UP_STOP_AT'):
        raise SystemExit('stopped')
    (out / name.lower() / 'values.csv').parent.mkdir(parents=True, exist_ok=True)
    (out / name.lower() / 'values.csv').write_text('x\\n' + (source / (name.split('/')[0].lower() + '.txt')).read_text() + '\\n')
    (out / name.lower() / 'done.json').write_text('{}')
    log.write_text(log.read_text() + name if log.exists() else name)
'''


@pytest.fixture
def source(tmp_path, monkeypatch):
    from brainscore.data import packaging
    monkeypatch.setenv('BRAINSCORE_DATA_HOME', str(tmp_path / 'home'))
    monkeypatch.setattr(packaging, '_expected', lambda name, builder: {})
    scripts = tmp_path / 'scripts'
    scripts.mkdir()
    (scripts / 'made_up_parts.py').write_text(SCRIPT)
    monkeypatch.syspath_prepend(str(scripts))
    monkeypatch.setitem(data_builder_registry, 'made-up-parts', lambda: DataBuilder(
        source='made up', access='public', layout='any', needs='nothing', writes='a folder per part: a, b',
        build='python -m made_up_parts {source} {output} {part}'))
    folder = tmp_path / 'source'
    folder.mkdir()
    for file, text in (('shared.csv', 'y\n1\n'), ('a.txt', '1'), ('b.txt', '2')):
        (folder / file).write_text(text)
    return folder


def _built(source):
    return (source / 'built.txt').read_text() if (source / 'built.txt').exists() else ''


def test_a_second_part_is_added_to_the_output_of_the_first(source, tmp_path):
    out = tmp_path / 'out'
    package_data('made-up-parts', source=source, output=out, part='a')
    package_data('made-up-parts', source=source, output=out, part='b')
    record = json.loads((out / 'build.json').read_text())
    assert record['parts'] == ['a', 'b']
    assert {'shared.csv', 'a/values.csv', 'b/values.csv'} <= set(record['files'])
    assert (out / 'a' / 'values.csv').read_text() == 'x\n1\n' and (out / 'b' / 'values.csv').read_text() == 'x\n2\n'
    assert not list(tmp_path.glob('.brainscore-*'))


def test_a_listed_part_is_not_built_again_and_an_output_built_whole_holds_every_part(source, tmp_path, capsys):
    package_data('made-up-parts', source=source, output=tmp_path / 'out', part='a')
    package_data('made-up-parts', source=source, output=tmp_path / 'out', part='a')
    assert 'packaged already' in capsys.readouterr().out and _built(source) == 'a'
    package_data('made-up-parts', source=source, output=tmp_path / 'whole')
    assert 'parts' not in json.loads((tmp_path / 'whole' / 'build.json').read_text())
    package_data('made-up-parts', source=source, output=tmp_path / 'whole', part='b')
    assert _built(source) == 'aab'


def test_a_stopped_whole_run_leaves_no_output_and_the_next_run_builds_again(source, tmp_path, monkeypatch):
    monkeypatch.setenv('MADE_UP_STOP_AT', 'b')
    with pytest.raises(RuntimeError, match='stopped'):
        package_data('made-up-parts', source=source, output=tmp_path / 'out')
    assert not (tmp_path / 'out').exists() and not list(tmp_path.glob('.brainscore-*'))
    monkeypatch.delenv('MADE_UP_STOP_AT')
    package_data('made-up-parts', source=source, output=tmp_path / 'out')
    assert _built(source) == 'aab'                             # a is built again: one run makes the unit
    assert {p.name for p in (tmp_path / 'out').iterdir()} == {'a', 'b', 'shared.csv', 'build.json'}
    assert not list(tmp_path.glob('.brainscore-*'))


def test_a_file_in_a_part_folder_that_no_record_lists_is_left_and_named(source, tmp_path, capsys):
    out = tmp_path / 'out'
    package_data('made-up-parts', source=source, output=out, part='a')
    (out / 'b').mkdir()
    (out / 'b' / 'notes.txt').write_text('mine\n')           # a file of the user, or of a move that stopped
    package_data('made-up-parts', source=source, output=out, part='b')
    assert sorted(p.name for p in (out / 'b').iterdir()) == ['done.json', 'notes.txt', 'values.csv']
    assert (out / 'b' / 'notes.txt').read_text() == 'mine\n' and 'left where they are: b/notes.txt' in \
        capsys.readouterr().out
    record = json.loads((out / 'build.json').read_text())
    assert record['parts'] == ['a', 'b'] and record['files']['b/values.csv']['part'] == 'b'
    assert 'part' not in record['files']['shared.csv']


def test_a_shared_file_that_differs_stops_the_part_and_changes_nothing(source, tmp_path):
    out = tmp_path / 'out'
    package_data('made-up-parts', source=source, output=out, part='a')
    before = (out / 'build.json').read_text()
    (source / 'shared.csv').write_text('y\n2\n')
    with pytest.raises(ValueError, match='shared.csv'):
        package_data('made-up-parts', source=source, output=out, part='b')
    assert not (out / 'b').exists() and (out / 'build.json').read_text() == before


def test_an_output_of_other_data_and_a_second_run_at_the_same_time_are_refused(source, tmp_path):
    (tmp_path / 'other').mkdir()
    with pytest.raises(FileExistsError, match='not a packaged output of made-up-parts'):
        package_data('made-up-parts', source=source, output=tmp_path / 'other', part='a')
    (tmp_path / '.brainscore-build-out.lock').write_text('')
    with pytest.raises(FileExistsError, match='another run'):
        package_data('made-up-parts', source=source, output=tmp_path / 'out', part='a')


def test_nsd_packages_one_participant_after_the_other(tmp_path, monkeypatch):
    import nibabel
    from brainscore.data import packaging
    from tests.nsd_stand_in import make_source
    monkeypatch.setenv('BRAINSCORE_DATA_HOME', str(tmp_path / 'home'))
    monkeypatch.setattr(packaging, '_expected', lambda name, builder: {})
    make_source(tmp_path / 'nsd', nibabel, participants=2)
    out = tmp_path / 'out'
    package_data('allen2022-nsd', source=tmp_path / 'nsd', output=out, part='subj01')
    first = np.load(out / 'subj01' / 'betas_mean.npy')
    package_data('allen2022-nsd', source=tmp_path / 'nsd', output=out, part='subj02')
    assert json.loads((out / 'build.json').read_text())['parts'] == ['subj01', 'subj02']
    assert (out / 'subj02' / 'done.json').is_file() and (out / 'vertices.npz').is_file()
    np.testing.assert_array_equal(np.load(out / 'subj01' / 'betas_mean.npy'), first)
    whole = package_data('allen2022-nsd', source=tmp_path / 'nsd', output=tmp_path / 'whole')
    for participant in ('subj01', 'subj02'):
        np.testing.assert_array_equal(np.load(whole / participant / 'betas_mean.npy'),
                                      np.load(out / participant / 'betas_mean.npy'))


@pytest.mark.parametrize('part', ['b/', '/b', 'b//c', './b', 'b/..', '..'])
def test_a_part_that_is_not_a_plain_relative_folder_name_is_refused_before_the_build(part, source, tmp_path):
    package_data('made-up-parts', source=source, output=tmp_path / 'out', part='a')
    before = (tmp_path / 'out' / 'build.json').read_text()
    with pytest.raises(ValueError, match='a part is'):
        package_data('made-up-parts', source=source, output=tmp_path / 'out', part=part)
    assert (tmp_path / 'out' / 'build.json').read_text() == before and _built(source) == 'a'


def test_a_part_the_script_writes_under_another_folder_name_is_refused_also_first(source, tmp_path):
    # The script writes part 'B' under the folder 'b' (an alias); the part must name its folder.
    with pytest.raises(ValueError, match='wrote no file of the part B'):
        package_data('made-up-parts', source=source, output=tmp_path / 'out', part='B')
    assert not (tmp_path / 'out').exists()


def test_one_lock_for_the_output_refuses_a_run_of_another_part_at_the_same_time(source, tmp_path):
    package_data('made-up-parts', source=source, output=tmp_path / 'out', part='a')
    (tmp_path / '.brainscore-build-out.lock').write_text('')
    with pytest.raises(FileExistsError, match='another run'):
        package_data('made-up-parts', source=source, output=tmp_path / 'out', part='b')
    assert json.loads((tmp_path / 'out' / 'build.json').read_text())['parts'] == ['a']


@pytest.mark.parametrize('stop_at', ['build.json', 'a/done.json'])
def test_a_stop_while_a_parent_part_moves_in_leaves_listed_files_and_the_next_run_completes(stop_at, source,
                                                                                             tmp_path, monkeypatch):
    # The part a holds the part a/x: its run is the unit and replaces each file that build.json lists under a/.
    out = tmp_path / 'out'
    package_data('made-up-parts', source=source, output=out, part='a/x')
    replace = os.replace

    def stop(src, dst):
        if str(dst) == str(out / stop_at):
            raise OSError('stopped while the part moves in')
        return replace(src, dst)
    monkeypatch.setattr(os, 'replace', stop)
    with pytest.raises(OSError, match='stopped'):
        package_data('made-up-parts', source=source, output=out, part='a')
    monkeypatch.setattr(os, 'replace', replace)
    listed = set(json.loads((out / 'build.json').read_text())['files'])
    assert {path.relative_to(out).as_posix() for path in out.rglob('*') if path.is_file()} - listed == {'build.json'}
    package_data('made-up-parts', source=source, output=out, part='a')      # a new run completes
    record = json.loads((out / 'build.json').read_text())
    assert record['parts'] == ['a'] and set(record['files']) == {'shared.csv', 'a/values.csv', 'a/done.json'}
    assert not (out / 'a' / 'x').exists() or not any((out / 'a' / 'x').iterdir())
    assert not list(tmp_path.glob('.brainscore-*'))


def test_a_stale_record_and_an_unfinished_file_in_a_kept_folder_do_not_reach_the_output(source, tmp_path):
    staging = tmp_path / '.brainscore-build-out'
    staging.mkdir()
    (staging / 'build.json').write_text('{"stale": true}')
    package_data('made-up-parts', source=source, output=tmp_path / 'out')
    assert 'build.json' not in json.loads((tmp_path / 'out' / 'build.json').read_text())['files']
    staging = tmp_path / '.brainscore-build-other'      # a killed run left an unfinished file: it is removed
    staging.mkdir()
    (staging / 'c').mkdir()
    (staging / 'c' / 'values.part.npy').write_text('half')
    package_data('made-up-parts', source=source, output=tmp_path / 'other')
    assert not list(tmp_path.glob('.brainscore-*')) and not (tmp_path / 'other' / 'c').exists()


def test_npz_files_with_missing_values_and_other_bytes_are_the_same_file(tmp_path):
    from brainscore.data.packaging import _same_file
    values = np.array([1.0, np.nan])
    np.savez(tmp_path / 'one.npz', a=values, b=np.arange(2))
    np.savez(tmp_path / 'two.npz', b=np.arange(2), a=values)
    assert _same_file(tmp_path / 'one.npz', tmp_path / 'two.npz')
    np.savez(tmp_path / 'three.npz', b=np.arange(2), a=np.array([1.0, 2.0]))
    assert not _same_file(tmp_path / 'one.npz', tmp_path / 'three.npz')


def test_the_command_of_a_stopped_build_keeps_no_staging_folder(source, tmp_path, monkeypatch, capsys):
    from brainscore.data.__main__ import main
    monkeypatch.setenv('MADE_UP_STOP_AT', 'b')
    with pytest.raises(SystemExit):
        main(['package', 'made-up-parts', '--source', str(source), '--output', str(tmp_path / 'out')])
    assert 'stopped' in capsys.readouterr().err and not list(tmp_path.glob('.brainscore-*'))


def test_a_damaged_record_is_refused(source, tmp_path):
    (tmp_path / 'out').mkdir()
    (tmp_path / 'out' / 'build.json').write_text('{"name": "made-up-parts", "fi')
    with pytest.raises(FileExistsError, match='build.json'):
        package_data('made-up-parts', source=source, output=tmp_path / 'out', part='a')


def test_two_builds_that_fetch_their_source_take_turns(source, tmp_path, monkeypatch):
    import dataclasses
    builder = data_builder_registry['made-up-parts']()
    monkeypatch.delitem(data_builder_registry, 'made-up-parts')
    monkeypatch.setitem(data_builder_registry, 'made-up-parts', lambda: dataclasses.replace(builder, fetches=True))
    lock = tmp_path / 'home' / 'sources' / '.brainscore-fetch.lock'
    lock.parent.mkdir(parents=True)
    lock.write_text('')
    with pytest.raises(FileExistsError, match='another run'):
        package_data('made-up-parts', source=source, output=tmp_path / 'one', part='a')
    lock.unlink()
    package_data('made-up-parts', source=source, output=tmp_path / 'one', part='a')
    assert not lock.exists()


def _files(folder):
    """Each file under ``folder`` with its text and modification time."""
    return {path.relative_to(folder).as_posix(): (path.read_text(), path.stat().st_mtime_ns)
            for path in sorted(folder.rglob('*')) if path.is_file() and path.name != 'build.json'}


@pytest.mark.parametrize('state', ['absent', 'intact', 'one file absent', 'one file changed', 'one unknown file',
                                   'a part listed', 'a part not listed'])
def test_the_command_on_each_state_of_the_default_output(state, source, tmp_path, capsys):
    default = tmp_path / 'home' / 'packaged' / 'made-up-parts'
    if state != 'absent':
        package_data('made-up-parts', source=source, part='a' if state.startswith('a part') else None)
    before = _files(default) if default.exists() else {}
    if state == 'one file absent':
        (default / 'b' / 'values.csv').unlink()
    elif state == 'one file changed':
        (default / 'b' / 'values.csv').write_text('x\n9\n')
    elif state == 'one unknown file':
        (default / 'notes.txt').write_text('mine\n')
    capsys.readouterr()
    assert package_data('made-up-parts', source=source,
                        part={'a part listed': 'a', 'a part not listed': 'b'}.get(state)) == default
    printed, after = capsys.readouterr().out, _files(default)
    record = json.loads((default / 'build.json').read_text())
    # The whole command of a builder with parts makes the shared tables again also on an intact output.
    built = {'absent': 'ab', 'intact': 'abab', 'one file absent': 'abab', 'one file changed': 'abab',
             'one unknown file': 'abab', 'a part listed': 'a', 'a part not listed': 'ab'}[state]
    assert _built(source) == built
    assert record.get('parts') == {'a part listed': ['a'], 'a part not listed': ['a', 'b']}.get(state)
    assert {file: text for file, (text, _) in after.items()} == {
        'shared.csv': 'y\n1\n', 'a/values.csv': 'x\n1\n', 'a/done.json': '{}', 'b/values.csv': 'x\n2\n',
        'b/done.json': '{}', **({'notes.txt': 'mine\n'} if state == 'one unknown file' else {})} if state not in (
        'a part listed',) else {'shared.csv': 'y\n1\n', 'a/values.csv': 'x\n1\n', 'a/done.json': '{}'}
    if state in ('intact', 'one unknown file', 'a part listed'):
        assert 'nothing to do' in printed and {f: after[f] for f in before} == before
    if state == 'one unknown file':
        assert 'left where they are: notes.txt' in printed
    if state in ('one file absent', 'one file changed'):        # every part again, from one run
        assert 'the output is built again from this run: 5 files that build.json listed for it are replaced by 5 ' \
            'files.' in printed
    assert not list(tmp_path.glob('home/packaged/.brainscore-*'))


def test_a_given_output_that_exists_is_still_refused_for_a_whole_run(source, tmp_path):
    package_data('made-up-parts', source=source, output=tmp_path / 'out')
    with pytest.raises(FileExistsError, match='already exists'):
        package_data('made-up-parts', source=source, output=tmp_path / 'out')
    assert _built(source) == 'ab'


@pytest.mark.parametrize('occupant', ['a link to a file', 'a folder'])
def test_a_file_place_that_build_json_does_not_list_is_refused_and_kept(occupant, source, tmp_path):
    out, mine = tmp_path / 'out', tmp_path / 'mine.csv'
    package_data('made-up-parts', source=source, output=out, part='a')
    mine.write_text('mine\n')
    (out / 'b').mkdir()
    if occupant == 'a folder':
        (out / 'b' / 'values.csv').mkdir()
    else:
        (out / 'b' / 'values.csv').symlink_to(mine)      # neither the link nor its target is changed
    with pytest.raises(FileExistsError, match='is a folder, not a file' if occupant == 'a folder' else
                       'lists no entry for files that this run makes \\(1\\)'):
        package_data('made-up-parts', source=source, output=out, part='b')
    assert not (out / 'b' / 'done.json').exists() and json.loads((out / 'build.json').read_text())['parts'] == ['a']
    assert mine.read_text() == 'mine\n' and os.path.lexists(out / 'b' / 'values.csv')
    os.rename(out / 'b' / 'values.csv', tmp_path / 'moved')     # the remedy: move it away, then the command
    package_data('made-up-parts', source=source, output=out, part='b')
    assert (out / 'b' / 'values.csv').read_text() == 'x\n2\n'


def test_a_part_folder_that_is_a_link_is_refused_and_nothing_is_written_through_it(source, tmp_path):
    import re
    out, elsewhere = tmp_path / 'out', tmp_path / 'elsewhere'
    package_data('made-up-parts', source=source, output=out, part='a')
    elsewhere.mkdir()
    (elsewhere / 'values.csv').write_text('mine\n')
    (out / 'b').symlink_to(elsewhere)                       # the folder of the part b is a link
    before = (out / 'build.json').read_text()
    with pytest.raises(FileExistsError, match=re.escape(str(out / 'b')) + ' is a link'):
        package_data('made-up-parts', source=source, output=out, part='b')
    assert sorted(path.name for path in elsewhere.iterdir()) == ['values.csv']
    assert (elsewhere / 'values.csv').read_text() == 'mine\n' and (out / 'build.json').read_text() == before
    assert (out / 'b').is_symlink() and (out / 'shared.csv').read_text() == 'y\n1\n'

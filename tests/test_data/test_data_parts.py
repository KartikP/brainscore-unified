"""``package_data(name, part=...)``: a part that ``build.json`` does not list is added to an output that exists,
and any other run into an output that exists, the command without a part included, is refused with one text, whose
remedies (delete the folder, run again; add one part with ``--part``) the tests run. A made-up plugin whose script writes one
folder per part, and the NSD plugin on its made-up store."""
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


def test_a_stopped_whole_run_leaves_no_output_and_the_next_run_builds_again(source, tmp_path, monkeypatch):
    monkeypatch.setenv('MADE_UP_STOP_AT', 'b')
    with pytest.raises(RuntimeError, match='stopped'):
        package_data('made-up-parts', source=source, output=tmp_path / 'out')
    assert not (tmp_path / 'out').exists() and not list(tmp_path.glob('.brainscore-*'))
    monkeypatch.delenv('MADE_UP_STOP_AT')
    package_data('made-up-parts', source=source, output=tmp_path / 'out')
    assert _built(source) == 'aab'                             # a is built again: nothing of a stopped run is kept
    assert {p.name for p in (tmp_path / 'out').iterdir()} == {'a', 'b', 'shared.csv', 'build.json'}
    assert not list(tmp_path.glob('.brainscore-*'))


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


def test_nsd_adds_a_participant_from_a_larger_source_after_the_refused_whole_command(tmp_path, monkeypatch):
    import nibabel
    from brainscore.data import packaging
    from tests.nsd_stand_in import make_source
    monkeypatch.setenv('BRAINSCORE_DATA_HOME', str(tmp_path / 'home'))
    monkeypatch.setattr(packaging, '_expected', lambda name, builder: {})
    make_source(tmp_path / 'one', nibabel, participants=1)
    make_source(tmp_path / 'two', nibabel, participants=2)
    out = tmp_path / 'out'
    package_data('allen2022-nsd', source=tmp_path / 'one', output=out, part='subj01')
    before = _snapshot(out)
    with pytest.raises(FileExistsError, match=_refused(out, parts=True)):
        package_data('allen2022-nsd', source=tmp_path / 'one', output=out)
    assert _snapshot(out) == before
    package_data('allen2022-nsd', source=tmp_path / 'two', output=out, part='subj02')
    assert json.loads((out / 'build.json').read_text())['parts'] == ['subj01', 'subj02']
    assert np.load(out / 'subj02' / 'betas_mean.npy').size and (out / 'subj02' / 'done.json').is_file()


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


def _refused(out, parts=False):
    """The one text of a run into an output that exists; ``parts``: of the command without a part."""
    import re
    return (re.escape(f'The output {out} exists') + '.*'
            + re.escape(f'To build {"all of it " if parts else ""}again, delete the folder {out}, then run the command '
                        'again.' + (' To add one part, run the command with --part <part>.' if parts else '')))


def _snapshot(out):
    return {path.relative_to(out).as_posix(): path.read_bytes() for path in out.rglob('*') if path.is_file()}


def _delete(out):
    import shutil
    shutil.rmtree(out)


def test_a_whole_output_that_exists_is_refused_and_its_remedy_builds_it_again(source, tmp_path):
    out = tmp_path / 'out'
    package_data('made-up-parts', source=source, output=out)
    (source / 'a.txt').write_text('3')
    for part in (None, 'a', 'b'):        # an output built whole holds every part
        with pytest.raises(FileExistsError, match=_refused(out, parts=part is None)):
            package_data('made-up-parts', source=source, output=out, part=part)
    assert _built(source) == 'ab' and (out / 'a' / 'values.csv').read_text() == 'x\n1\n'
    _delete(out)
    package_data('made-up-parts', source=source, output=out)
    assert (out / 'a' / 'values.csv').read_text() == 'x\n3\n'


def test_the_same_part_asked_again_is_refused_and_its_remedy_builds_it_again(source, tmp_path):
    out = tmp_path / 'out'
    package_data('made-up-parts', source=source, output=out, part='a')
    with pytest.raises(FileExistsError, match=_refused(out)) as refused:
        package_data('made-up-parts', source=source, output=out, part='a')
    assert 'its build.json lists the part a' in str(refused.value)
    assert _built(source) == 'a'
    _delete(out)
    package_data('made-up-parts', source=source, output=out, part='a')
    assert _built(source) == 'aa' and (out / 'a' / 'values.csv').read_text() == 'x\n1\n'


def test_the_whole_command_on_an_output_with_parts_is_refused_and_each_remedy_runs(source, tmp_path):
    out = tmp_path / 'out'
    package_data('made-up-parts', source=source, output=out, part='a')
    before = _snapshot(out)
    with pytest.raises(FileExistsError, match=_refused(out, parts=True)):
        package_data('made-up-parts', source=source, output=out)
    assert _snapshot(out) == before and _built(source) == 'a'
    package_data('made-up-parts', source=source, output=out, part='b')        # add one part
    assert json.loads((out / 'build.json').read_text())['parts'] == ['a', 'b']
    assert (out / 'b' / 'values.csv').read_text() == 'x\n2\n'
    _delete(out)                                                                # build all of it again
    package_data('made-up-parts', source=source, output=out)
    assert 'parts' not in json.loads((out / 'build.json').read_text())
    assert (out / 'a' / 'values.csv').read_text() == 'x\n1\n' and (out / 'b' / 'values.csv').read_text() == 'x\n2\n'


@pytest.mark.parametrize('change', ['differs', 'absent'])
def test_a_shared_file_that_differs_or_is_absent_is_refused_before_any_change_and_its_remedy_runs(change, source,
                                                                                                   tmp_path):
    out = tmp_path / 'out'
    package_data('made-up-parts', source=source, output=out, part='a')
    before = (out / 'build.json').read_text()
    if change == 'differs':
        (source / 'shared.csv').write_text('y\n2\n')
    else:
        (out / 'shared.csv').unlink()
    with pytest.raises(FileExistsError, match=_refused(out)):
        package_data('made-up-parts', source=source, output=out, part='b')
    assert not (out / 'b').exists() and (out / 'build.json').read_text() == before
    _delete(out)
    package_data('made-up-parts', source=source, output=out, part='b')
    assert (out / 'b' / 'values.csv').read_text() == 'x\n2\n'


def test_a_part_run_stopped_during_its_placement_is_built_again_by_the_same_command(source, tmp_path, monkeypatch):
    out = tmp_path / 'out'
    package_data('made-up-parts', source=source, output=out, part='a')
    replace = os.replace

    def stop(src, dst):
        if str(dst) == str(out / 'b' / 'done.json'):
            raise OSError('stopped while the part moves in')
        return replace(src, dst)
    monkeypatch.setattr(os, 'replace', stop)
    with pytest.raises(OSError, match='stopped'):
        package_data('made-up-parts', source=source, output=out, part='b')
    monkeypatch.setattr(os, 'replace', replace)
    assert json.loads((out / 'build.json').read_text())['parts'] == ['a']        # b is not complete
    package_data('made-up-parts', source=source, output=out, part='b')
    record = json.loads((out / 'build.json').read_text())
    assert record['parts'] == ['a', 'b'] and (out / 'b' / 'values.csv').read_text() == 'x\n2\n'
    assert not list(tmp_path.glob('.brainscore-*'))


def test_an_output_of_other_data_is_refused_with_the_one_text(source, tmp_path):
    (tmp_path / 'other').mkdir()
    (tmp_path / 'other' / 'build.json').write_text('{"name": "made-up-parts", "fi')
    with pytest.raises(FileExistsError, match='no build.json of made-up-parts'):
        package_data('made-up-parts', source=source, output=tmp_path / 'other', part='a')
    _delete(tmp_path / 'other')
    package_data('made-up-parts', source=source, output=tmp_path / 'other', part='a')
    assert (tmp_path / 'other' / 'a' / 'values.csv').read_text() == 'x\n1\n'

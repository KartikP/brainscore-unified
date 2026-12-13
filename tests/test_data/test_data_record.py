"""A local build agrees with a reference record when no registered copy is on the machine.

Made-up files only: no real record, no download. The record of a file holds its structure, exact
digests of coordinates and arrays that are not float, and for each float array the places of its
missing values and infinities, four statistics and the values at seeded positions.
"""
import hashlib
import json
import re

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from brainscore.data import package_data, packaging
from brainscore.data.lebel2023 import hosted
from brainscore.data.packaging import TOLERANCE
from tests.test_data import test_data_packaging as base
from tests.test_data.test_data_packaging import offline  # noqa: F401

pytestmark = pytest.mark.unit

LARGE = 50_000      # more values than the sample holds


def _positions(size):
    return set(np.random.default_rng(0).choice(size, min(size, packaging._SAMPLE), replace=False).tolist())


def _outside_the_sample(size):
    return min(set(range(size)) - _positions(size))


def _assembly(values, coordinate=None):
    values = np.asarray(values)
    coordinate = np.arange(values.shape[0]) if coordinate is None else coordinate
    return xr.DataArray(values, dims=['presentation'] + [f'dim{i}' for i in range(1, values.ndim)],
                        coords={'stimulus_id': ('presentation', coordinate)}, name='data').to_dataset()


def _agrees(built, expected) -> list:
    return packaging._record_differences(built, json.loads(json.dumps(packaging._content_record(expected))))


def test_the_record_is_deterministic_json():
    content = _assembly(np.random.default_rng(1).normal(size=LARGE))
    assert json.dumps(packaging._content_record(content)) == json.dumps(packaging._content_record(content.copy(deep=True)))


@pytest.mark.parametrize('content', [
    _assembly(np.random.default_rng(1).normal(size=LARGE).astype(np.float32)),
    _assembly(np.random.default_rng(1).normal(size=(30, 3))),
    _assembly([np.nan, np.nan, np.nan]),
    _assembly([1.0, np.inf, -np.inf, np.nan]),
    _assembly(np.array([1, 2, 3])),                                         # no float array
    pd.DataFrame({'word': ['NA', 'a'], 'onset': [0.1, 0.2], 'index': [0, 1]}),
], ids=['float32', 'float64 two dimensions', 'only missing values', 'infinities', 'no float array', 'table'])
def test_the_record_of_a_file_agrees_with_the_file(content):
    assert _agrees(content, content) == []


def test_float_noise_below_the_tolerance_agrees():
    values = np.random.default_rng(1).normal(scale=1000, size=LARGE)
    noise = np.random.default_rng(2).uniform(-0.5, 0.5, LARGE) * TOLERANCE * np.maximum(1, np.abs(values))
    assert _agrees(_assembly(values + noise), _assembly(values)) == []


@pytest.mark.parametrize('change', ['coordinate', 'missing value in the sample', 'missing value outside the sample',
                                    'sampled value', 'value outside the sample', 'infinity', 'shape', 'type kind',
                                    'variable name'])
def test_a_change_is_refused(change):
    values = np.random.default_rng(1).normal(size=LARGE)
    values[0] = np.inf
    expected, built = _assembly(values), values.copy()
    inside, outside = min(_positions(LARGE) - {0}), _outside_the_sample(LARGE)
    coordinate = None
    if change == 'coordinate':
        coordinate = np.arange(LARGE)
        coordinate[outside] = -1
    elif change.startswith('missing value'):
        position = inside if 'in the sample' in change else outside
        built[position], built[position + 1] = np.nan, built[position]
        expected = _assembly(np.where(np.arange(LARGE) == position + 1, np.nan, values))
    elif change == 'sampled value':
        built[inside] += 10 * TOLERANCE * max(1, abs(built[inside]))
    elif change == 'value outside the sample':
        built[outside] = 1e3            # the maximum moves
    elif change == 'infinity':
        built[0] = np.finfo(np.float64).max
    content = _assembly(built, coordinate)
    if change == 'shape':
        content = _assembly(built[:-1])
    elif change == 'type kind':
        content = _assembly(built.astype(np.complex128))
    elif change == 'variable name':
        content = content.rename({'data': 'other'})
    assert _agrees(content, expected) != []


def test_a_value_outside_the_sample_that_moves_no_statistic_is_not_seen():
    # The limit that the documents state.
    values = np.random.default_rng(1).normal(size=LARGE)
    built = values.copy()
    outside = _outside_the_sample(LARGE)
    built[outside] += 1e-9 * LARGE      # above the tolerance at the value; the mean moves by 1e-9
    assert _agrees(_assembly(built), _assembly(values)) == []


def test_the_record_of_an_array_is_equal_when_made_in_pieces(monkeypatch):
    values = np.random.default_rng(1).normal(size=(300, 170)).astype(np.float32)
    values[[3, 40, 299], [5, 0, 169]] = np.nan, np.inf, -np.inf
    content = _assembly(values)
    whole = packaging._content_record(content)
    monkeypatch.setattr(packaging, '_PIECE', 1000)        # 51 pieces, the last one short
    pieces = packaging._content_record(content)
    statistics = ('mean', 'deviation')                    # another order of float64 sums: equal to rounding
    for part, made in zip(whole['parts'], pieces['parts']):
        assert {k: v for k, v in made.items() if k not in statistics} == {
            k: v for k, v in part.items() if k not in statistics}
        if 'mean' in part:
            assert [made[k] for k in statistics] == pytest.approx([part[k] for k in statistics], rel=1e-12)
    assert 'mean' in whole['parts'][1]
    assert _agrees(_assembly(values.T.copy().T), content) == []        # an array that is not contiguous


def test_a_statistic_that_is_not_a_number_is_refused(monkeypatch):
    content = _assembly(np.random.default_rng(1).normal(size=100))
    record = json.loads(json.dumps(packaging._content_record(content)))
    statistics = packaging._statistics
    monkeypatch.setattr(packaging, '_statistics', lambda values: {**statistics(values), 'mean': float('nan')})
    assert packaging._record_differences(content, record) == [
        f"variable data: mean nan != {record['parts'][1]['mean']} (bound 2.71e-06)"]


def test_the_size_of_the_record_of_one_float_array_of_a_million_values():
    record = json.dumps(packaging._content_record(_assembly(np.random.default_rng(1).normal(size=1_000_000))))
    print(f'record of 1,000,000 float values: {len(record)} bytes')
    assert len(record) < 230_000                # 20,000 float64 values in base64, and the header


def _record_in_expected(tmp_path, content, sha1='0' * 40, digest=None):
    record = {'sha1': sha1, 'digest': digest, 'record': packaging._content_record(content)}
    (tmp_path / 'scripts' / 'expected.json').write_text(json.dumps({'made-up': {'a.nc': record}}))


def test_a_build_with_other_bytes_that_agrees_with_the_record_passes(tmp_path, monkeypatch, capsys, offline):
    values = np.random.default_rng(1).normal(size=100)
    source = base._made_up_plugin(tmp_path, monkeypatch, {'a.nc': _assembly(values + TOLERANCE / 10)})
    _record_in_expected(tmp_path, _assembly(values))
    output = package_data('made-up', source=source, output=tmp_path / 'out')
    printed = capsys.readouterr().out
    assert re.search(r'check: agrees with the record \(the largest sampled difference 1e-07\)', printed)
    entry = json.loads((output / 'build.json').read_text())['files']['a.nc']
    assert entry['check'] == 'agrees with the record' and entry['largest sampled difference'] == pytest.approx(1e-7)


def test_a_build_that_differs_from_the_record_is_refused(tmp_path, monkeypatch, offline):
    source = base._made_up_plugin(tmp_path, monkeypatch, {'a.nc': _assembly([1.0, 2.0])})
    _record_in_expected(tmp_path, _assembly([1.0, 2.5]))
    with pytest.raises(ValueError, match='its content differs from the reference record, and no registered copy'):
        package_data('made-up', source=source, output=tmp_path / 'out')
    assert not (tmp_path / 'out').exists()


def test_a_record_never_passes_a_build_that_the_registered_copy_refuses(tmp_path, monkeypatch, offline):
    registered = base._bytes(_assembly([1.0, 2.5]), tmp_path)
    sha1 = hashlib.sha1(registered).hexdigest()
    (tmp_path / 'brainio' / sha1).mkdir(parents=True)
    (tmp_path / 'brainio' / sha1 / 'a.nc').write_bytes(registered)
    source = base._made_up_plugin(tmp_path, monkeypatch, {'a.nc': _assembly([1.0, 2.0])})
    _record_in_expected(tmp_path, _assembly([1.0, 2.0]), sha1)     # a wrong record that the build agrees with
    with pytest.raises(ValueError, match='its content differs from the registered copy'):
        package_data('made-up', source=source, output=tmp_path / 'out')


def test_a_record_never_passes_a_build_that_an_exact_digest_refuses(tmp_path, monkeypatch, offline):
    source = base._made_up_plugin(tmp_path, monkeypatch, {'a.nc': _assembly([1.0, 2.0])})
    digest = packaging._content_digest(_assembly([1.0, 2.0 + TOLERANCE / 10]))    # other content, within the record
    _record_in_expected(tmp_path, _assembly([1.0, 2.0]), digest=digest)
    with pytest.raises(ValueError, match='its content differs from the record, and no registered copy'):
        package_data('made-up', source=source, output=tmp_path / 'out')
    assert not (tmp_path / 'out').exists()


def _placed(tmp_path, name, file, check, content=b'built\n'):
    """A file in the default output of ``name``, listed in its build.json with ``check``."""
    folder = tmp_path / 'brainio' / 'packaged' / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / file).write_bytes(content)
    record = json.loads((folder / 'build.json').read_text()) if (folder / 'build.json').exists() else {
        'name': name, 'files': {}}
    record['files'][file] = {'bytes': len(content), 'sha1': hashlib.sha1(content).hexdigest(), 'check': check}
    (folder / 'build.json').write_text(json.dumps(record))
    return folder / file


def test_a_hosted_build_that_agrees_is_kept_where_its_loader_reads_it(tmp_path, monkeypatch, capsys, offline):
    values = np.random.default_rng(1).normal(size=100)
    source = base._made_up_plugin(tmp_path, monkeypatch, {'a.nc': _assembly(values)}, sha1={'a.nc': '0' * 40},
                             reads='brainio')
    _record_in_expected(tmp_path, _assembly(values))
    monkeypatch.setattr(packaging, '_READS_LOCAL_BUILD', ('made-up',))
    output = package_data('made-up', source=source)
    assert output == tmp_path / 'brainio' / 'packaged' / 'made-up'
    assert f'The loader reads a.nc in {output} before it asks for the hosted file' in capsys.readouterr().out


LEBEL = 'python -m brainscore.data package lebel2023'


WORDS = 'stimulus_LeBel2023-UTS03-words.csv'


def _words(tmp_path, check, content=b'stimulus_id,word\ns_w00000,cat\n'):
    return _placed(tmp_path, 'lebel2023', WORDS, check, content)


def _read_words(monkeypatch):
    """The words that the loader reads, or 'hosted' when it asks for the hosted file."""
    def hosted_file(*args, **kwargs):
        raise LookupError('hosted')
    from brainscore_core.supported_data_standards.brainio import s3
    monkeypatch.setattr(s3, 'get_path', hosted_file)
    try:
        return list(hosted.word_stimulus_set()['word'])
    except LookupError as error:
        return str(error).strip("'")


@pytest.mark.parametrize('check, read', [('identical', ['cat']), ('same content, bytes differ', ['cat']),
                                         ('agrees with the record', ['cat']), ('failed', 'hosted'),
                                         ('no expected record: rows 1', 'hosted')])
def test_a_loader_reads_a_placed_build_only_after_a_check_that_passed(check, read, tmp_path, monkeypatch, offline):
    _words(tmp_path, check)
    assert _read_words(monkeypatch) == read


def test_a_placed_file_of_another_size_is_refused_and_a_file_that_build_json_does_not_list_is_not_read(
        tmp_path, monkeypatch, offline):
    path = _words(tmp_path, 'agrees with the record')
    path.write_bytes(b'stimulus_id,word\ns_w00000,changed\n')
    with pytest.raises(ValueError, match=re.escape(f'Run `{LEBEL}`: it builds it again.')):
        _read_words(monkeypatch)
    path.rename(path.with_name('other.csv'))
    record = json.loads((path.parent / 'build.json').read_text())
    record['files'] = {'other.csv': record['files'][WORDS]}
    (path.parent / 'build.json').write_text(json.dumps(record))
    assert _read_words(monkeypatch) == 'hosted'


def test_a_placed_table_with_a_changed_word_of_the_same_length_is_refused_and_not_replaced(tmp_path, monkeypatch,
                                                                                         offline):
    path = _placed(tmp_path, 'lebel2023', 'stimulus_LeBel2023-UTS03-words.csv', 'agrees with the record',
                   b'stimulus_id,word\ns_w00000,cat\n')
    path.write_bytes(b'stimulus_id,word\ns_w00000,dog\n')        # the same size: only the sha1 shows it
    with pytest.raises(ValueError, match=f'is not read: it is not the file that its build wrote.*{LEBEL}'):
        _read_words(monkeypatch)


@pytest.mark.parametrize('occupant', ['a link', 'a folder'])
def test_a_link_where_the_loader_reads_is_replaced_and_a_folder_there_is_refused(occupant, tmp_path, monkeypatch,
                                                                               offline):
    from brainscore import data_builder_registry
    cat = b'stimulus_id,word\ns_w00000,cat\n'
    source, sha1 = base._hosted(tmp_path, monkeypatch, {WORDS: cat})
    monkeypatch.setattr(packaging, '_builder', lambda name: data_builder_registry['made-up']())   # as lebel2023
    monkeypatch.setitem(hosted.SHA1, 'word stimuli', sha1[WORDS])
    place, mine = tmp_path / 'brainio' / 'packaged' / 'lebel2023' / WORDS, tmp_path / 'mine.csv'
    place.parent.mkdir(parents=True)
    mine.write_bytes(b'stimulus_id,word\ns_w00000,dog\n')
    if occupant == 'a folder':
        place.mkdir()
        with pytest.raises(FileExistsError, match='is a folder, not a file'):
            package_data('lebel2023', source=source)
        assert place.is_dir() and not (place.parent / 'build.json').exists()
    else:
        place.symlink_to(mine)
        package_data('lebel2023', source=source)
        assert not place.is_symlink() and _read_words(monkeypatch) == ['cat']
    assert mine.read_bytes() == b'stimulus_id,word\ns_w00000,dog\n'


def test_a_placed_assembly_with_a_changed_value_is_refused(tmp_path, monkeypatch, offline):
    import brainscore.data.lahner2024 as lahner
    file = 'assy_Lahner2024-fMRI-timeresolved.nc'
    built = xr.DataArray(np.zeros((2, 3)), dims=['presentation', 'neuroid'], name='data')
    built.to_netcdf(tmp_path / 'built.nc')
    path = _placed(tmp_path, 'lahner2024-timeresolved', file, 'agrees with the record',
                   (tmp_path / 'built.nc').read_bytes())
    built[0, 0] = 1.5
    built.to_netcdf(tmp_path / 'changed.nc')
    path.write_bytes((tmp_path / 'changed.nc').read_bytes())
    assert path.stat().st_size == json.loads((path.parent / 'build.json').read_text())['files'][file]['bytes']
    _no_download(monkeypatch)
    with pytest.raises(ValueError, match=f'{file} is not read.*python -m brainscore.data package '
                                         'lahner2024-timeresolved'):
        lahner.load_lahner2024_timeresolved_assembly()


def _counted(monkeypatch):
    """The files that sha1 reads, and the clock 10 s ahead: the change time of a file just written is settled."""
    import hashlib
    import time
    reads, sha1, clock = [], hashlib.sha1, time.time_ns

    class Counted:
        def __init__(self, *args, **kwargs):
            reads.append(1)
            self._sha1 = sha1(*args, **kwargs)

        def __getattr__(self, name):
            return getattr(self._sha1, name)
    monkeypatch.setattr(hashlib, 'sha1', Counted)
    return reads, lambda: monkeypatch.setattr(time, 'time_ns', lambda: clock() + 10 ** 10)


def test_the_sha1_of_a_placed_build_is_read_once_for_each_process_and_file(tmp_path, monkeypatch, offline):
    _words(tmp_path, 'identical')
    reads, settle = _counted(monkeypatch)
    assert _read_words(monkeypatch) == ['cat']              # changed now: its change time is not settled
    settle()
    assert _read_words(monkeypatch) == _read_words(monkeypatch) == ['cat']
    assert len(reads) == 2


def test_a_placed_table_overwritten_in_place_with_its_time_kept_is_refused(tmp_path, monkeypatch, offline):
    import os
    path = _words(tmp_path, 'agrees with the record')
    _counted(monkeypatch)[1]()
    assert _read_words(monkeypatch) == ['cat']              # its sha1 result is kept
    before = path.stat()
    with path.open('r+b') as handle:                        # in place: the same inode and size
        handle.write(b'stimulus_id,word\ns_w00000,dog\n')
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    after = path.stat()
    assert (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns) == (
        before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
    with pytest.raises(ValueError, match='it is not the file that its build wrote'):
        _read_words(monkeypatch)


def _no_download(monkeypatch):
    from brainscore_core.supported_data_standards.brainio import s3

    def refuse(*args, **kwargs):
        raise AssertionError('the loader asked for the hosted file')
    monkeypatch.setattr(s3, 'get_path', refuse)
    monkeypatch.setattr(s3, 'load_assembly_from_s3', refuse)


def test_the_lebel_loader_reads_the_placed_build_before_the_hosted_file(tmp_path, monkeypatch, offline):
    from brainscore.data.lebel2023 import hosted
    rows = b'stimulus_id,sentence\ns_w00000,NA\n'
    _placed(tmp_path, 'lebel2023', 'stimulus_LeBel2023-UTS03-words.csv', 'agrees with the record', rows)
    _no_download(monkeypatch)
    assert list(hosted.word_stimulus_set()['sentence']) == ['NA']
    with pytest.raises(AssertionError, match='asked for the hosted file'):
        hosted.tr_stimulus_set()                # nothing placed for it


def test_a_failed_placed_build_is_not_read_by_the_lebel_loader(tmp_path, monkeypatch, offline):
    from brainscore.data.lebel2023 import hosted
    _placed(tmp_path, 'lebel2023', 'stimulus_LeBel2023-UTS03-words.csv', 'failed')
    _no_download(monkeypatch)
    with pytest.raises(AssertionError, match='asked for the hosted file'):
        hosted.word_stimulus_set()


def test_the_lahner_time_form_loaders_read_the_placed_build(tmp_path, monkeypatch, offline):
    import brainscore
    import brainscore.data.lahner2024 as lahner
    from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet
    _placed(tmp_path, 'lahner2024-timeresolved', 'Lahner2024-fMRI-timeresolved-events.csv', 'agrees with the record',
            b'stimulus_id,onset\nstimulus_0001,0.0\n')
    _placed(tmp_path, 'lahner2024-motion', 'Lahner2024-fMRI-timeresolved-motion.csv', 'same content, bytes differ',
            b'trans_x\n0.5\n')
    responses = xr.DataArray(np.zeros((2, 3)), dims=['presentation', 'neuroid'],
                             coords={'stimulus_id': ('presentation', ['a', 'b']), 'neuroid_id': ('neuroid', [0, 1, 2])})
    responses.to_netcdf(tmp_path / 'assy.nc')
    _placed(tmp_path, 'lahner2024-timeresolved', 'assy_Lahner2024-fMRI-timeresolved.nc', 'agrees with the record',
            (tmp_path / 'assy.nc').read_bytes())
    stimuli = StimulusSet(pd.DataFrame({'stimulus_id': ['a', 'b']}))
    stimuli.identifier = lahner.STIMULUS_ID
    monkeypatch.setattr(brainscore, 'load_stimulus_set', lambda identifier: stimuli)
    _no_download(monkeypatch)
    assert list(lahner.load_lahner2024_timeresolved_events()['stimulus_id']) == ['stimulus_0001']
    assert list(lahner.load_lahner2024_timeresolved_motion()['trans_x']) == [0.5]
    assembly = lahner.load_lahner2024_timeresolved_assembly()
    assert assembly.shape == (2, 3) and assembly.attrs['identifier'] == lahner.TIMERESOLVED_ASSEMBLY_ID
    assert assembly.attrs['stimulus_set'] is stimuli

@pytest.mark.parametrize('cache', ['empty', 'the registered file'])
@pytest.mark.parametrize('local', ['not listed', 'listed and changed'])
def test_a_repair_leaves_the_file_that_the_loader_reads_equal_to_its_new_entry(local, cache, tmp_path, monkeypatch,
                                                                            capsys, offline):
    from brainscore import data_builder_registry
    cat = b'stimulus_id,word\ns_w00000,cat\n'
    source, sha1 = base._hosted(tmp_path, monkeypatch, {WORDS: cat})
    monkeypatch.setattr(packaging, '_builder', lambda name: data_builder_registry['made-up']())   # as lebel2023
    monkeypatch.setitem(hosted.SHA1, 'word stimuli', sha1[WORDS])
    if local == 'not listed':                       # a file of the default output with no record
        folder = tmp_path / 'brainio' / 'packaged' / 'lebel2023'
        folder.mkdir(parents=True)
        (folder / WORDS).write_bytes(b'stimulus_id,word\ns_w00000,dog\n')
    else:
        _words(tmp_path, 'identical', cat).write_bytes(b'stimulus_id,word\ns_w00000,dog\n')
    if cache == 'the registered file':
        (tmp_path / 'brainio' / sha1[WORDS]).mkdir(parents=True)
        (tmp_path / 'brainio' / sha1[WORDS] / WORDS).write_bytes(cat)
    package_data('lebel2023', source=source)
    out = capsys.readouterr().out
    assert _read_words(monkeypatch) == ['cat']      # the real loader, no hosted file asked
    assert (f'build.json did not list them): {WORDS}' in out) == (local == 'not listed')
    assert (tmp_path / 'brainio' / sha1[WORDS] / WORDS).read_bytes() == cat


def test_after_a_repair_the_local_file_and_the_cache_entry_are_two_files(tmp_path, monkeypatch, capsys, offline):
    import os
    from brainscore import data_builder_registry
    cat = b'stimulus_id,word\ns_w00000,cat\n'
    source, sha1 = base._hosted(tmp_path, monkeypatch, {WORDS: cat})
    monkeypatch.setattr(packaging, '_builder', lambda name: data_builder_registry['made-up']())   # as lebel2023
    monkeypatch.setitem(hosted.SHA1, 'word stimuli', sha1[WORDS])
    local = tmp_path / 'brainio' / 'packaged' / 'lebel2023' / WORDS
    local.parent.mkdir(parents=True)
    local.write_bytes(b'stimulus_id,word\ns_w00000,dog\n')     # not listed; the cache is empty
    package_data('lebel2023', source=source)
    cache = tmp_path / 'brainio' / sha1[WORDS] / WORDS
    assert _read_words(monkeypatch) == ['cat'] and local.stat().st_ino != cache.stat().st_ino
    with local.open('r+b') as handle:               # a local edit in place
        handle.write(b'stimulus_id,word\ns_w00000,rat\n')
    assert cache.read_bytes() == cat
    with pytest.raises(ValueError, match='it is not the file that its build wrote'):
        _read_words(monkeypatch)

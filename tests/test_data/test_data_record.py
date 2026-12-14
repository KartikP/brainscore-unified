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


LEBEL = 'python -m brainscore.data package LeBel2023-UTS03'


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


def _no_download(monkeypatch):
    from brainscore_core.supported_data_standards.brainio import s3

    def refuse(*args, **kwargs):
        raise AssertionError('the loader asked for the hosted file')
    monkeypatch.setattr(s3, 'get_path', refuse)
    monkeypatch.setattr(s3, 'load_assembly_from_s3', refuse)


def test_the_lebel_loader_reads_the_placed_build_before_the_hosted_file(tmp_path, monkeypatch, offline):
    from brainscore.data.lebel2023 import hosted
    rows = b'stimulus_id,sentence\ns_w00000,NA\n'
    path = _placed(tmp_path, 'lebel2023', 'stimulus_LeBel2023-UTS03-words.csv', 'agrees with the record', rows)
    _no_download(monkeypatch)
    assert list(hosted.word_stimulus_set()['sentence']) == ['NA']
    (path.parent / 'build.json').unlink()       # a receipt for a person: the loader does not read it
    assert list(hosted.word_stimulus_set()['sentence']) == ['NA']
    with pytest.raises(AssertionError, match='asked for the hosted file'):
        hosted.tr_stimulus_set()                # nothing placed for it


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
def test_a_lebel_build_goes_where_its_loader_reads_it_and_a_second_run_is_refused_until_the_folder_is_deleted(
        cache, tmp_path, monkeypatch, capsys, offline):
    import shutil
    from brainscore import data_builder_registry
    cat = b'stimulus_id,word\ns_w00000,cat\n'
    source, sha1 = base._hosted(tmp_path, monkeypatch, {WORDS: cat})
    monkeypatch.setattr(packaging, '_builder', lambda name: __import__('dataclasses').replace(
        data_builder_registry['made-up'](), folder='lebel2023'))     # as the build of LeBel2023-UTS03
    monkeypatch.setitem(hosted.SHA1, 'word stimuli', sha1[WORDS])
    folder = tmp_path / 'brainio' / 'packaged' / 'lebel2023'
    if cache == 'the registered file':
        (tmp_path / 'brainio' / sha1[WORDS]).mkdir(parents=True)
        (tmp_path / 'brainio' / sha1[WORDS] / WORDS).write_bytes(cat)
    package_data('LeBel2023-UTS03', source=source)
    entry = json.loads((folder / 'build.json').read_text())['files'][WORDS]
    assert entry['sha1'] == sha1[WORDS] and entry['check'] == 'identical'
    assert (tmp_path / 'brainio' / sha1[WORDS] / WORDS).read_bytes() == cat      # where the loader reads it
    with pytest.raises(FileExistsError, match=re.escape(f'To build again, delete the folder {folder}, then run the '
                                                        'command again.')):
        package_data('LeBel2023-UTS03', source=source)
    shutil.rmtree(folder)                       # the remedy, then the command
    package_data('LeBel2023-UTS03', source=source)
    assert json.loads((folder / 'build.json').read_text())['files'][WORDS]['sha1'] == sha1[WORDS]


def test_a_refused_lebel_read_names_the_command_of_its_data_identifier_which_builds_what_the_load_reads(
        tmp_path, monkeypatch, offline):
    import dataclasses
    import brainscore
    from brainscore import LoadError, data_builder_registry
    from brainscore.data.__main__ import main
    from brainscore_core.supported_data_standards.brainio import fetch, s3
    from tests.test_package.test_listing_and_load_errors import _forbidden
    cat = b'stimulus_id,word\ns_w00000,cat\n'
    source, sha1 = base._hosted(tmp_path, monkeypatch, {WORDS: cat})
    monkeypatch.setattr(packaging, '_builder', lambda name: dataclasses.replace(
        data_builder_registry['made-up'](), folder='lebel2023'))     # as the build of LeBel2023-UTS03
    monkeypatch.setitem(hosted.SHA1, 'word stimuli', sha1[WORDS])
    get_path = s3.get_path
    monkeypatch.setattr(s3, 'get_path', _forbidden)
    with pytest.raises(LoadError) as refused:
        brainscore.load_stimulus_set('LeBel2023-UTS03-words')
    command = str(refused.value).split('Build it locally with: ')[1].split(' (')[0]
    assert command == 'python -m brainscore.data package LeBel2023-UTS03-words'
    assert main(command.split()[3:] + ['--source', str(source)]) == 0
    monkeypatch.setattr(s3, 'get_path', get_path)
    monkeypatch.setattr(fetch, 'get_local_data_path', lambda: str(tmp_path / 'brainio'))
    assert list(brainscore.load_stimulus_set('LeBel2023-UTS03-words')['word']) == ['cat']

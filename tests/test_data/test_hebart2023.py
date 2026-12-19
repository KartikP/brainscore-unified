"""THINGS-fMRI packaging and loading on a made-up source (no download): the values are those of the source in trial
order; the checks of the release stop the build; the loader gives every brain-mask voxel and checks the hosted files; the
images are read only at the things-images place."""
import hashlib
import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import brainscore
from brainscore.data import package_data
from brainscore.data.hebart2023 import data
from brainscore.data.hebart2023.data_packaging import source
from brainscore.data.hebart2023.data_packaging.package import package
from brainscore.data.hebart2023.data_packaging.source import PARTICIPANTS, file_name
from brainscore.data.local import LocalDataMissing
from tests.hebart2023_stand_in import MASK_SHAPE, PINNED, SESSIONS, TEST_IMAGES, make_source, pin, write_mask

pytestmark = pytest.mark.unit

@pytest.fixture(autouse=True)
def pinned(monkeypatch, tmp_path):
    """The made-up release, and no record of the real packaged files: made-up data is not the real data, so the build
    check and the loader read no entry of ``data_packaging/expected.json`` (its own test reads the file)."""
    from brainscore.data import packaging
    PINNED.clear()
    monkeypatch.setattr(source, 'openneuro_record', lambda: dict(PINNED))
    monkeypatch.setenv('BRAINSCORE_DATA_HOME', str(tmp_path / 'home'))
    recorded = packaging._expected
    monkeypatch.setattr(packaging, '_expected', lambda name, builder: {} if name == data.NAME else recorded(name, builder))
    monkeypatch.setattr(data, 'expected', lambda: {})
    return PINNED


@pytest.mark.parametrize('voxels_first', [True, False])
def test_the_packaged_sessions_are_the_source_values_in_trial_order(tmp_path, voxels_first):
    values = make_source(tmp_path / 'source', voxels_first=voxels_first)['sub-02']
    package(tmp_path / 'source', tmp_path / 'out', tmp_path / 'work', part='sub-02', rows=7)
    source = pd.read_csv(tmp_path / 'source' / file_name('sub-02', 'trials'))
    for session in (1, 12):
        packaged = xr.open_dataarray(tmp_path / 'out' / 'sub-02' / f'ses-{session:02d}' / 'trials.nc')
        rows = source[source['session'] == session].sort_values('trial_id')
        assert packaged.dims == ('presentation', 'neuroid') and packaged.dtype == np.float64
        assert np.array_equal(packaged['trial_id'].values, rows['trial_id'].to_numpy())
        assert np.array_equal(packaged.values, values[:, rows['trial_id'].to_numpy()].T)
        assert list(packaged['stimulus_id'].values) == [s[:-4] for s in rows['stimulus']]
        assert np.array_equal(packaged['voxel_id'].values, np.arange(20))
    assert not list((tmp_path / 'work').iterdir())        # the trials x voxels file is deleted
    layout = json.loads((tmp_path / 'out' / 'sub-02' / 'layout.json').read_text())
    assert layout['coordinates are the mask places in C order'] is True
    assert layout['responses']['rows'] == ('voxels' if voxels_first else 'trials')


def test_a_test_image_is_never_a_fit_row_and_has_its_12_repeats(tmp_path):
    make_source(tmp_path / 'source', participants=('sub-01',))
    package(tmp_path / 'source', tmp_path / 'out', tmp_path / 'work', part='sub-01')
    sessions = xr.concat([xr.open_dataarray(path) for path in
                          sorted((tmp_path / 'out' / 'sub-01').glob('ses-*/trials.nc'))], dim='presentation')
    test = sessions.isel(presentation=sessions['split'].values == 'test')
    fit = sessions.isel(presentation=sessions['split'].values == 'fit')
    assert not set(test['stimulus_id'].values) & set(fit['stimulus_id'].values)
    for image in TEST_IMAGES:
        rows = test.isel(presentation=test['stimulus_id'].values == image)
        assert sorted(rows['repetition'].values) == list(range(1, 13))
        assert sorted(rows['session'].values) == list(range(1, 13))
    assert set(fit['repetition'].values) == {1}
    stimuli = pd.read_csv(tmp_path / 'out' / 'stimuli.csv')
    assert list(stimuli.columns) == ['stimulus_id', 'concept', 'split']      # identifiers only, no path
    assert set(stimuli.loc[stimuli['split'] == 'test', 'stimulus_id']) == set(TEST_IMAGES)


def _drop_a_repeat(participant, kind, table):
    if kind == 'trials':
        table.drop(table.index[(table['stimulus'] == 'mango_13s.jpg') & (table['session'] == 5)], inplace=True)
        table['trial_id'] = np.arange(len(table))


def _drop_a_session(participant, kind, table):
    if kind == 'trials':        # every trial of session 12, the test trials too: each test image has 11 sessions
        table.drop(table.index[table['session'] == 12], inplace=True)
        table['trial_id'] = np.arange(len(table))


def _catch(participant, kind, table):
    if kind == 'trials':
        table.loc[0, 'trial_type'] = 'catch'


def _fit_twice(participant, kind, table):
    if kind == 'trials':
        first, second = table.index[table['trial_type'] == 'train'][:2]
        table.loc[second, ['stimulus', 'concept']] = table.loc[first, ['stimulus', 'concept']].to_numpy()


def _test_as_fit(participant, kind, table):
    if kind == 'trials':
        table.loc[table.index[table['trial_type'] == 'train'][0], ['stimulus', 'concept']] = ['mango_13s.jpg', 'mango']


def _membership(participant, kind, table):
    if kind == 'voxels':
        table['V2'] = table['V2'].astype(float)
        table.loc[0, 'V2'] = 0.5


def _voxel_order(participant, kind, table):
    if kind == 'voxels':
        table['voxel_id'] = table['voxel_id'][::-1].to_numpy()


@pytest.mark.parametrize('change, message', [
    (_drop_a_repeat, r'test image mango_13s is shown in sessions \[1, 2, 3, 4, 6, .*the build stops'),
    (_drop_a_session, r'the sessions \[1, 2, .*, 11\], not the 12 sessions .*it fills in no session'),
    (_catch, r"trial types \['catch', 'test', 'train'\]"),
    (_fit_twice, 'fit images are shown more than once'),
    (_test_as_fit, 'both fit and test images'),
    (_membership, r"region columns \['V2'\] hold values other than 0 and 1"),
    (_voxel_order, 'voxel_id is not 0..19 in the row order'),
])
def test_a_release_that_breaks_a_rule_stops_the_build(tmp_path, change, message):
    make_source(tmp_path / 'source', participants=('sub-01',), change=change)
    with pytest.raises(ValueError, match=message):
        package(tmp_path / 'source', tmp_path / 'out', tmp_path / 'work', part='sub-01')
    assert not (tmp_path / 'out' / 'stimuli.csv').exists()


def test_a_mask_with_another_voxel_count_stops_the_build(tmp_path):
    make_source(tmp_path / 'source', participants=('sub-01',))
    mask = tmp_path / 'source' / file_name('sub-01', 'mask')
    write_mask(mask, np.ones(MASK_SHAPE))
    pin(mask)
    with pytest.raises(ValueError, match='60 brain-mask voxels, 20 rows in the voxel table'):
        package(tmp_path / 'source', tmp_path / 'out', tmp_path / 'work', part='sub-01')


def _swap_two_places(participant, kind, table):
    if kind == 'voxels':
        table.loc[[0, 1], ['voxel_x', 'voxel_y', 'voxel_z']] = table.loc[[1, 0], ['voxel_x', 'voxel_y', 'voxel_z']].to_numpy()


def _a_place_outside_the_mask(participant, kind, table):
    if kind == 'voxels':
        table.loc[0, ['voxel_x', 'voxel_y', 'voxel_z']] = [99, 0, 0]


@pytest.mark.parametrize('change, in_order, one_to_one', [(None, True, True), (_swap_two_places, False, True),
                                                          (_a_place_outside_the_mask, False, False)])
def test_the_layout_records_whether_the_coordinates_follow_the_mask(tmp_path, change, in_order, one_to_one):
    make_source(tmp_path / 'source', participants=('sub-01',), change=change)
    package(tmp_path / 'source', tmp_path / 'out', tmp_path / 'work', part='sub-01')
    layout = json.loads((tmp_path / 'out' / 'sub-01' / 'layout.json').read_text())
    assert layout['coordinates are the mask places in C order'] is in_order
    assert layout['first voxel that differs'] == (None if in_order else 0)
    assert layout['coordinates map one to one onto the mask voxels'] is one_to_one


def test_a_wrong_checksum_stops_the_build(tmp_path):
    make_source(tmp_path / 'source', participants=('sub-01',))
    name = file_name('sub-01', 'responses')
    PINNED[name]['checksum'] = 'md5:' + '0' * 32
    with pytest.raises(RuntimeError, match=f'{name}: md5 .*, not the 0{{32}} that OpenNeuro states'):
        package(tmp_path / 'source', tmp_path / 'out', tmp_path / 'work', part='sub-01')
    assert not (tmp_path / 'out' / 'sub-01' / 'ses-01').exists()


def test_the_regions_take_the_first_label_of_the_order_and_keep_every_membership(tmp_path):
    make_source(tmp_path / 'source', participants=('sub-01',))
    package(tmp_path / 'source', tmp_path / 'out', tmp_path / 'work', part='sub-01')
    table = pd.read_csv(tmp_path / 'out' / 'sub-01' / 'voxels.csv')
    assert list(table.loc[[5, 6, 7, 8, 9, 0], 'region']) == ['V1', 'V1', 'V3b', 'V3b', 'other', 'other']
    assert table.loc[6, 'lFFA'] == 1 and table.loc[7, 'IT'] == 1 and 'glasser-p9-46v' in table.columns
    assert 'stored' not in table.columns and len(table) == 20       # every voxel is a row; no rule of the benchmark


def _built(tmp_path, monkeypatch, participants=PARTICIPANTS):
    make_source(tmp_path / 'source', participants=participants)
    for participant in participants:
        package_data('hebart2023-things-fmri', source=tmp_path / 'source', output=tmp_path / 'out', part=participant)
    return tmp_path / 'out'


def test_the_build_is_resumable_by_participant(tmp_path, monkeypatch):
    make_source(tmp_path / 'source')
    package_data('hebart2023-things-fmri', source=tmp_path / 'source', output=tmp_path / 'out', part='sub-01')
    before = (tmp_path / 'out' / 'sub-01' / 'ses-01' / 'trials.nc').read_bytes()
    write = xr.DataArray.to_netcdf

    def stopped(self, path, *args, **kwargs):     # the run stops in the third session of sub-02
        if self.attrs.get('participant') == 'sub-02' and 'ses-03' in str(path):
            raise KeyboardInterrupt('stopped during sub-02')
        return write(self, path, *args, **kwargs)
    monkeypatch.setattr(xr.DataArray, 'to_netcdf', stopped)
    with pytest.raises(KeyboardInterrupt, match='stopped during sub-02'):
        package_data('hebart2023-things-fmri', source=tmp_path / 'source', output=tmp_path / 'out', part='sub-02')
    monkeypatch.setattr(xr.DataArray, 'to_netcdf', write)
    assert not (tmp_path / 'out' / 'sub-02').exists()
    package_data('hebart2023-things-fmri', source=tmp_path / 'source', output=tmp_path / 'out', part='sub-02')
    record = json.loads((tmp_path / 'out' / 'build.json').read_text())
    assert record['parts'] == ['sub-01', 'sub-02']
    assert (tmp_path / 'out' / 'sub-01' / 'ses-01' / 'trials.nc').read_bytes() == before


def test_the_loader_gives_every_voxel_of_every_session(tmp_path, monkeypatch):
    values = make_source(tmp_path / 'source', participants=('sub-03',))['sub-03']
    package_data('hebart2023-things-fmri', source=tmp_path / 'source', output=tmp_path / 'out', part='sub-03')
    trials = brainscore.load_dataset('hebart2023-things-fmri', 'sub-03', root=tmp_path / 'out')
    assert trials.sizes == {'presentation': 4 * SESSIONS, 'neuroid': 20}     # voxels at and below 10 percent too
    assert np.array_equal(trials['voxel_id'].values, np.arange(20))
    assert list(trials['nc_testset'].values[[0, 3]]) == [0.0, 10.0]
    assert list(trials['session'].values[[0, -1]]) == [1, 12]
    assert np.array_equal(trials.values, values[:, trials['trial_id'].values].T)
    voxels = data.load_voxels('sub-03', root=tmp_path / 'out')
    assert len(voxels) == 20 and 'IT' in voxels.columns
    one = data.load_session('sub-03', 'ses-12', root=tmp_path / 'out')
    assert np.array_equal(one.values, trials.isel(presentation=trials['session'].values == 12).values)
    with pytest.raises(ValueError, match='ses-01 to ses-12'):
        data.load_session('sub-03', 'ses-13', root=tmp_path / 'out')


def test_a_file_with_no_record_names_the_command_and_a_hosted_file_is_checked(tmp_path, monkeypatch):
    with pytest.raises(LocalDataMissing, match='package hebart2023-things-fmri --part sub-01'):
        data.packaged_file('sub-01/voxels.csv')
    record = {'sub-01/voxels.csv': {'sha1': hashlib.sha1(b'voxel_id\n0\n').hexdigest(), 'bytes': 11}}
    monkeypatch.setattr(data, 'expected', lambda: record)
    served = {}

    def download(url, path, name=None, expected_bytes=None, check=None, resume=False):
        part = path.with_name(path.name + '.part')
        part.parent.mkdir(parents=True, exist_ok=True)
        part.write_bytes(served[url])
        check(part)
        part.rename(path)
        return path
    monkeypatch.setattr('brainscore.model_helpers.downloads.download', download)
    served[data.HOSTED_URL + 'sub-01/voxels.csv'] = b'voxel_id\n1\n'
    with pytest.raises(ValueError, match='sha1 .*, not the recorded'):
        data.packaged_file('sub-01/voxels.csv')
    served[data.HOSTED_URL + 'sub-01/voxels.csv'] = b'voxel_id\n0\n'
    assert data.packaged_file('sub-01/voxels.csv').read_bytes() == b'voxel_id\n0\n'


def _images(tmp_path, monkeypatch, out):
    images = tmp_path / 'home' / 'things-images'
    table = pd.read_csv(out / 'stimuli.csv')
    rows = []
    for image, concept in zip(table['stimulus_id'], table['concept']):
        path = images / concept / f'{image}.jpg'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(image.encode())
        rows.append({'stimulus_id': image, 'sha1': hashlib.sha1(image.encode()).hexdigest()})
    pd.DataFrame(rows[:5]).to_csv(tmp_path / 'shared_sha1.csv', index=False)       # as the CNeuroMod list
    pd.DataFrame(rows[5:]).to_csv(tmp_path / 'own_sha1.csv', index=False)
    monkeypatch.setattr(data, 'IMAGE_CHECKSUMS', (tmp_path / 'shared_sha1.csv', tmp_path / 'own_sha1.csv'))
    return images


def test_the_stimulus_set_reads_every_image_at_the_things_images_place_only(tmp_path, monkeypatch):
    out = _built(tmp_path, monkeypatch, participants=('sub-01',))
    images = _images(tmp_path, monkeypatch, out)
    stimuli = brainscore.load_stimulus_set('hebart2023-things-fmri', root=out)
    assert len(stimuli) == len(pd.read_csv(out / 'stimuli.csv')) and stimuli.identifier == 'hebart2023-things-fmri'
    assert all(images in __import__('pathlib').Path(path).parents for path in stimuli['image_path'])
    assert stimuli.stimulus_paths['mango_13s'] == str(images / 'mango' / 'mango_13s.jpg')
    for path in out.rglob('*'):         # no packaged file names an image path or the place of the images
        if path.suffix in ('.csv', '.json'):
            text = path.read_text()
            assert '.jpg' not in text and str(images) not in text, path
        elif path.suffix == '.nc':
            assert b'.jpg' not in path.read_bytes(), path


def test_a_missing_unrecorded_or_changed_image_is_refused_by_name(tmp_path, monkeypatch):
    out = _built(tmp_path, monkeypatch, participants=('sub-01',))
    images = _images(tmp_path, monkeypatch, out)
    (images / 'mango' / 'mango_13s.jpg').write_bytes(b'resized')
    with pytest.raises(ValueError, match='differ from the THINGS database bytes'):
        brainscore.load_stimulus_set('hebart2023-things-fmri', root=out)
    monkeypatch.setattr(data, 'IMAGE_CHECKSUMS', (tmp_path / 'shared_sha1.csv',))
    with pytest.raises(ValueError, match='have no recorded sha1'):
        brainscore.load_stimulus_set('hebart2023-things-fmri', root=out)
    (images / 'mango' / 'mango_13s.jpg').unlink()
    with pytest.raises(LocalDataMissing, match='1 of .* THINGS images are not in'):
        brainscore.load_stimulus_set('hebart2023-things-fmri', root=out)


def test_the_record_of_the_real_build_holds_every_packaged_file_of_the_three_participants():
    """``data_packaging/expected.json``, copied from the lines of the cloud build: for each participant the layout, the
    brain mask, the voxel table (one row per brain-mask voxel) and 12 sessions of 820 trials, and the two shared
    tables; each file with its sha1, its size and an exact digest of its values (none for the mask, read as bytes)."""
    record = json.loads(data.EXPECTED.read_text())
    assert list(record) == [data.NAME]
    files = record[data.NAME]
    voxels = {'sub-01': 211_339, 'sub-02': 226_950, 'sub-03': 189_164}
    wanted = ['files.csv', 'stimuli.csv']
    for participant in PARTICIPANTS:
        wanted += [f'{participant}/layout.json', f'{participant}/{participant}_space-T1w_mask.nii.gz',
                   f'{participant}/voxels.csv'] + [f'{participant}/ses-{n:02d}/trials.nc' for n in range(1, 13)]
    assert sorted(files) == sorted(wanted) and len(files) == 47
    for name, entry in files.items():
        assert set(entry) == {'bytes', 'counts', 'digest', 'sha1'} and entry['bytes'] > 0, name
        assert len(entry['sha1']) == 40 and int(entry['sha1'], 16) >= 0, name
        assert (entry['digest'] is None) == name.endswith('.nii.gz'), name
    assert files['stimuli.csv']['counts'] == 'rows 8740' and files['files.csv']['counts'] == 'rows 12'
    for participant, count in voxels.items():
        assert files[f'{participant}/voxels.csv']['counts'] == f'rows {count}'
        sessions = [files[f'{participant}/ses-{n:02d}/trials.nc'] for n in range(1, 13)]
        assert {entry['counts'] for entry in sessions} == {f'presentation 820, neuroid {count}'}
        assert len({entry['sha1'] for entry in sessions}) == 12


def test_the_image_list_of_this_plugin_records_each_other_image_once():
    """``things_images_sha1.csv``, copied from the lines of the cloud run that checked the images of images_THINGS.zip:
    the 4,420 images of THINGS-fMRI that the CNeuroMod list (exemplars 01 to 06) does not record, each once with a
    sha1; with that list, the loader has a sha1 for each of the 8,740 images of the stimulus set and none twice."""
    own = pd.read_csv(data.OWN_IMAGE_CHECKSUMS)
    shared = pd.read_csv(data.IMAGE_CHECKSUMS[0])
    assert list(own.columns) == ['stimulus_id', 'sha1'] and len(own) == 4_420 and own['stimulus_id'].is_unique
    assert own['sha1'].str.fullmatch(r'[0-9a-f]{40}').all()
    assert own['stimulus_id'].str.fullmatch(r'[a-z0-9_-]+_\d\d[a-z]').all()
    assert not set(own['stimulus_id']) & set(shared['stimulus_id'])
    assert (own['stimulus_id'].str[-3:-1].astype(int) >= 7).all()        # the exemplars after those of CNeuroMod
    assert len(data.image_checksums()) == len(shared) + len(own) == 8_740

"""THINGS-fMRI packaging on a made-up source (no download): the values are those of the source in trial order; the
checks of the release stop the build; the build is resumable by participant."""
import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from brainscore.data import package_data
from brainscore.data.hebart2023.data_packaging import source
from brainscore.data.hebart2023.data_packaging.package import package
from brainscore.data.hebart2023.data_packaging.source import file_name
from tests.hebart2023_stand_in import MASK_SHAPE, PINNED, SESSIONS, TEST_IMAGES, make_source, pin, write_mask

pytestmark = pytest.mark.unit

@pytest.fixture(autouse=True)
def pinned(monkeypatch, tmp_path):
    PINNED.clear()
    monkeypatch.setattr(source, 'openneuro_record', lambda: dict(PINNED))
    monkeypatch.setenv('BRAINSCORE_DATA_HOME', str(tmp_path / 'home'))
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
    assert not table.loc[3, 'stored'] and table['stored'].sum() == int((np.linspace(0, 40, 20) > 10).sum())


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

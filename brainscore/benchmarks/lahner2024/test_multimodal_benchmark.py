"""Lahner2024 with the sound track: which subjects it takes, and which voxels it scores.

Synthetic data behind the registered loaders (``tests/lahner_synthetic.py``);
real forward passes run on EC2.
"""
import sys

import numpy as np
import pytest
import xarray as xr

import brainscore
from brainscore.benchmarks.lahner2024._util import read_stimulus_ids
from tests.lahner_synthetic import N_VOXELS, Recorder, install, unit_values


def _tr_multimodal():
    from brainscore.benchmarks.lahner2024.benchmark_timeresolved import (
        Lahner2024BOLDMoments_timeresolved, RunBlocks)
    return Lahner2024BOLDMoments_timeresolved(
        channels=('vision:image', 'vision:video', 'audio'), folds=RunBlocks(2), identifier='Lahner2024-fMRI-naturalistic-timeresolved')


@pytest.mark.parametrize('build', [
    lambda: brainscore.load_benchmark('Lahner2024-fMRI-naturalistic-multimodal-visualROI'),
    _tr_multimodal,
], ids=['glm', 'tr'])
def test_both_classes_give_one_answer_for_a_subject_that_takes_one_stream(
        monkeypatch, tmp_path, build):
    """Pre-flight alone decides: a subject without ``neural:A1`` is N/A, and a
    subject that takes the clips but no sound runs as a partial match; its one
    session requests both regions. Its score names the inputs scored and carries
    no two-stream label."""
    from brainscore_core.compatibility import CompatibilityError, check_compatibility
    install(monkeypatch, tmp_path)
    benchmark = build()
    with pytest.raises(CompatibilityError, match='cannot produce output channels'):
        check_compatibility(Recorder({'vision:video'}), benchmark)
    subject = Recorder({'vision:video'}, regions=('IT', 'A1'))
    score = brainscore.score(subject, benchmark, check_mem=False)
    assert score.attrs['compatibility']['match'] == 'partial'
    assert score.attrs['compatibility']['dropped_inputs'] == ['audio', 'vision:image']
    assert score.attrs['scored_inputs'] == ['vision:video']
    assert 'mode' not in score.attrs and 'n_features_audio' not in score.attrs
    assert 'multimodal' not in score.attrs['pipeline']
    assert [outputs for _, outputs, _, _ in subject.seen] == [['neural:IT', 'neural:A1']]


@pytest.mark.parametrize('identifier, source', [
    ('Lahner2024-fMRI-naturalistic-multimodal-visualROI', None),
    ('Lahner2024-fMRI-naturalistic-multimodal-auditoryROI', 'build_auditory_mask'),
])
def test_roi_registry_lines_score_their_voxels(monkeypatch, tmp_path, identifier, source):
    install(monkeypatch, tmp_path)
    score = brainscore.load_benchmark(identifier)(
        Recorder({'vision:video', 'audio'}, regions=('IT', 'A1')))
    assert score.attrs['voxel_mask_n_total'] == N_VOXELS
    assert 0 < score.attrs['voxel_mask_n_kept'] < N_VOXELS
    assert score.attrs.get('voxel_mask_source') == source
    assert ('reliability_threshold' in score.attrs) is (source is None)


def test_one_voxel_mask_part_at_a_time():
    from brainscore.benchmarks.lahner2024.benchmark import Lahner2024BOLDMoments
    from brainscore.benchmarks.lahner2024 import build_auditory_mask
    with pytest.raises(ValueError, match='not both'):
        Lahner2024BOLDMoments(reliability_threshold=0.3, voxel_mask_fn=build_auditory_mask, identifier='Lahner2024-fMRI-naturalistic')


def test_read_stimulus_ids_from_multiindex():
    """Works whether the presentation dim is a MultiIndex or a plain coord."""
    arr = xr.DataArray(
        np.zeros((2, 3)), dims=('presentation', 'neuroid'),
        coords={'stimulus_id': ('presentation', ['s0', 's1']),
                'extra': ('presentation', ['a', 'b'])},
    )
    assert list(read_stimulus_ids(arr.set_index(presentation=['stimulus_id', 'extra']))) == ['s0', 's1']
    assert list(read_stimulus_ids(arr)) == ['s0', 's1']


# A response with a value that is not a number is an error of the run (Contract Rule 6.2), on both routes.

_MULTIMODAL = ['Lahner2024-fMRI-naturalistic-multimodal', 'Lahner2024-fMRI-naturalistic-multimodal-visualROI',
               'Lahner2024-fMRI-naturalistic-multimodal-auditoryROI']
_ROUTES = {'sound': {'vision:video', 'audio'}, 'one-stream': {'vision:video'}}


@pytest.mark.parametrize('route', list(_ROUTES))
@pytest.mark.parametrize('identifier', _MULTIMODAL)
def test_a_finite_response_in_two_equal_time_bins_gives_the_value_without_time_bins(monkeypatch, tmp_path,
                                                                                    identifier, route):
    install(monkeypatch, tmp_path)
    benchmark = brainscore.load_benchmark(identifier)      # one object: the synthetic auditory mask is drawn per load
    plain = brainscore.score(Recorder(_ROUTES[route], regions=('IT', 'A1')), benchmark, check_mem=False)
    binned = Recorder(_ROUTES[route], regions=('IT', 'A1'), values=lambda stimulus_id, channel: np.repeat(
        unit_values(stimulus_id, channel), 2, axis=0), time_bins=2)
    assert float(brainscore.score(binned, benchmark, check_mem=False)).hex() == float(plain).hex()


@pytest.mark.parametrize('route', list(_ROUTES))
@pytest.mark.parametrize('identifier', _MULTIMODAL)
def test_a_nan_in_one_time_bin_is_an_error_of_the_run_not_a_score(monkeypatch, tmp_path, identifier, route):
    """On the sound route the NaN is in the response to the sound; on the one-stream route in the clips."""
    install(monkeypatch, tmp_path)
    spoiled = []

    def values(stimulus_id, channel):
        block = unit_values(stimulus_id, channel, n_bins=3)
        if 'audio' in subject.seen[-1][0] or route == 'one-stream':
            if not spoiled:
                block[1, 0] = np.nan
                spoiled.append(stimulus_id)
        return block
    subject = Recorder(_ROUTES[route], regions=('IT', 'A1'), values=values, time_bins=3)
    with pytest.raises(ValueError) as error:
        brainscore.score(subject, brainscore.load_benchmark(identifier), check_mem=False)
    message = str(error.value)
    assert 'synthetic-recorder' in message and 'holds 1 values that are not numbers' in message
    assert 'in 1 of 3 time bins' in message and spoiled[0] in message


# The atlas files of the auditory mask are checked by their sha256; the check only reads them.

def test_an_atlas_file_with_another_sha256_is_an_error_and_the_files_are_only_read(monkeypatch, tmp_path):
    install(monkeypatch, tmp_path)
    folder = tmp_path / 'destrieux-atlas' / 'destrieux_surface'
    before = {path.name: path.read_bytes() for path in folder.iterdir()}
    subject = lambda: Recorder({'vision:video', 'audio'}, regions=('IT', 'A1'))
    name = 'Lahner2024-fMRI-naturalistic-multimodal-auditoryROI'
    assert np.isfinite(float(brainscore.score(subject(), brainscore.load_benchmark(name), check_mem=False)))
    assert {path.name: path.read_bytes() for path in folder.iterdir()} == before
    (folder / 'right.aparc.a2009s.annot').write_bytes(b'another atlas')

    def parse(**kwargs):            # nilearn parses the cached files: the check comes before it
        raise ValueError('cannot reshape array of size 2')
    monkeypatch.setattr(sys.modules['nilearn.datasets'], 'fetch_atlas_surf_destrieux', parse)
    with pytest.raises(ValueError, match=r'right\.aparc\.a2009s\.annot has sha256 .* Delete the folder'):
        brainscore.score(subject(), brainscore.load_benchmark(name), check_mem=False)


# ---------------------------------------------------------------- xarray pins of read_stimulus_ids of brainscore.benchmarks.lahner2024._util (tests/xarray_pins.json)

from brainscore_core.supported_data_standards.brainio.assemblies import NeuroidAssembly  # noqa: E402
from tests.xarray_pin_support import check_pin, neuroids, outcome, pin_names  # noqa: E402


def xarray_pin_cases():
    clips = NeuroidAssembly(np.zeros((2, 1)), coords={'clip_id': ('presentation', ['c1', 'c2']),
                                                      'frame': ('presentation', [0, 0]),
                                                      'neuroid_id': ('neuroid', ['n1'])}, dims=['presentation', 'neuroid'])
    plain = xr.DataArray(np.zeros((2, 1)), coords={'stimulus_id': ('presentation', ['s1', 's2'])},
                         dims=['presentation', 'neuroid'])
    yield 'lahner/read_stimulus_ids_level', outcome(read_stimulus_ids, neuroids())
    yield 'lahner/read_stimulus_ids_clip_level', outcome(read_stimulus_ids, clips)
    yield 'lahner/read_stimulus_ids_coordinate', outcome(read_stimulus_ids, plain)


@pytest.mark.parametrize('name', pin_names('brainscore.benchmarks.lahner2024.test_multimodal_benchmark'))
def test_xarray_pin_result(name):
    check_pin('brainscore.benchmarks.lahner2024.test_multimodal_benchmark', xarray_pin_cases, name)

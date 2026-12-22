"""The images of each NSD participant from the NSD image file (made-up file: 16 images of 4 x 4 pixels)."""
import hashlib

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from brainscore.data.allen2022.data import load_own_stimulus_set
from brainscore.data.allen2022.data_packaging import images
from brainscore.data.allen2022.test_source import make_images

pytestmark = pytest.mark.unit


def test_each_participant_gets_its_images_in_the_design_order_and_a_shared_image_is_written_once(tmp_path):
    pixels = make_images(tmp_path / 'nsd')
    out = tmp_path / 'out'
    images.main(['--source', str(tmp_path / 'nsd'), '--out', str(out), '--part', 'subj01'])
    written = (out / 'images' / 'nsd_00010.png').stat().st_mtime_ns
    images.main(['--source', str(tmp_path / 'nsd'), '--out', str(out), '--part', 'subj02'])
    assert (out / 'images' / 'nsd_00010.png').stat().st_mtime_ns == written         # shared: not written again
    assert sorted(p.name for p in (out / 'images').iterdir()) == [f'nsd_{i:05d}.png' for i in range(10, 16)]
    table = pd.read_csv(out / 'subj02' / 'stimuli.csv')
    assert list(table['nsd_id']) == [10, 11, 14, 15] and list(table['split']) == ['test', 'test', 'train', 'train']
    for nsd_id, file, digest in zip(table['nsd_id'], table['image_file'], table['pixels_sha1']):
        assert np.array_equal(np.asarray(Image.open(out / file)), pixels[nsd_id])
        assert digest == hashlib.sha1(pixels[nsd_id].tobytes()).hexdigest()
    stimuli = load_own_stimulus_set('subj02', root=out)
    assert list(stimuli['stimulus_id']) == ['nsd_00010', 'nsd_00011', 'nsd_00014', 'nsd_00015']
    assert stimuli.identifier == 'allen2022-nsd-images-subj02' and 'pixels_sha1' not in stimuli.columns


def test_a_participant_without_its_images_is_told_how_to_package_them(tmp_path):
    (tmp_path / 'out').mkdir()
    with pytest.raises(FileNotFoundError, match="package_data\\('allen2022-nsd-images', part='subj05'\\)"):
        load_own_stimulus_set('subj05', root=tmp_path / 'out')


def test_the_images_have_one_name_in_both_registries():
    from brainscore import data_builder_registry, stimulus_set_registry
    assert 'allen2022-nsd-images' in data_builder_registry and 'allen2022-nsd-images' in stimulus_set_registry
    assert 'allen2022-nsd-own' not in stimulus_set_registry


def test_the_noise_ceiling_of_a_participant_not_packaged_says_how_to_package_it(tmp_path):
    from brainscore.data.allen2022.data import noise_ceilings
    with pytest.raises(FileNotFoundError, match="package_data\\('allen2022-nsd', part='subj02'\\)"):
        noise_ceilings('subj02', root=tmp_path)

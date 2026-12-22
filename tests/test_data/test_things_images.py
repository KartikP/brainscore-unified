"""The things-images builder on a made-up archive behind made-up addresses: nothing is downloaded without
--accept-licence; with it, the password is read from the password file, the archive is checked and unpacked at the
things-images place, and each recorded image is checked."""
import hashlib
import json

import pytest

from brainscore.data.things_eeg2.test_source import IMAGES, encrypted_zip, make_images_source


@pytest.fixture
def made_up(tmp_path, monkeypatch):
    monkeypatch.setenv('BRAINSCORE_DATA_HOME', str(tmp_path / 'home'))
    return make_images_source(tmp_path / 'served', monkeypatch)


def test_nothing_is_downloaded_without_the_flag_and_the_refusal_names_the_command(made_up, tmp_path, monkeypatch):
    import urllib.request
    from brainscore.data import package_data
    monkeypatch.setattr(urllib.request, 'urlopen', lambda *a, **k: pytest.fail('a download without the flag'))
    with pytest.raises(RuntimeError, match='package things-images --accept-licence') as caught:
        package_data('things-images')
    assert 'non-commercial' in str(caught.value)
    assert not (tmp_path / 'home' / 'things-images').exists()


def test_the_command_with_the_flag_unpacks_and_checks_the_images_at_the_one_place(made_up, tmp_path, capsys):
    from brainscore.data import __main__ as command, packaging
    assert command.main(['package', 'things-images', '--accept-licence']) == 0
    place = tmp_path / 'home' / 'things-images'
    assert {name: (place / name).read_bytes() for name in IMAGES} == IMAGES
    printed = capsys.readouterr().out
    assert printed.index('non-commercial') < printed.index('unpacking') and 'made-up' not in printed
    assert json.loads((place / 'build.json').read_text())['name'] == 'things-images'
    with pytest.raises(RuntimeError, match='--accept-licence'):     # the flag holds for one call only
        packaging.package_data('things-images', output=tmp_path / 'other')


def test_an_archive_that_is_not_the_recorded_one_is_refused_and_nothing_is_placed(made_up, tmp_path):
    from brainscore.data import __main__ as command
    made_up['images_THINGS.zip']['sha256'] = '0' * 64
    with pytest.raises(SystemExit) as stop:
        command.main(['package', 'things-images', '--accept-licence'])
    assert stop.value.code == 2 and not (tmp_path / 'home' / 'things-images').exists()


def test_a_given_archive_with_one_more_image_is_refused_and_nothing_is_placed(made_up, tmp_path, capsys):
    from brainscore.data import __main__ as command
    given = tmp_path / 'served' / 'osf' / 'images_THINGS.zip'
    given.write_bytes(encrypted_zip({**IMAGES, 'abacus/abacus_02s.jpg': b'three'}, b'made-up'))
    with pytest.raises(SystemExit) as stop:
        command.main(['package', 'things-images', '--accept-licence', '--source', str(tmp_path / 'served')])
    assert stop.value.code == 2 and not (tmp_path / 'home' / 'things-images').exists()
    printed = capsys.readouterr()
    assert 'images_THINGS.zip: sha256' in printed.err + printed.out and 'as OSF states' not in printed.out


def test_the_command_that_an_absent_images_folder_names_runs_and_a_second_run_is_refused_until_it_is_deleted(
        made_up, tmp_path, monkeypatch):
    import re
    import shutil
    from brainscore.data import __main__ as command
    from brainscore.data import local, package_data
    from brainscore.data.things_eeg2 import data as eeg
    hosted = tmp_path / 'home' / 'hosted' / 'things-eeg2'      # the table as fetched: the hosted file
    hosted.mkdir(parents=True)
    (hosted / 'stimuli.csv').write_text('split,image_index,stimulus_id,concept,file,sha256\n' + ''.join(
        f'training,{index},{name[:-4].rsplit("/", 1)[1]},c,{name},{hashlib.sha256(data).hexdigest()}\n'
        for index, (name, data) in enumerate(IMAGES.items())))
    images = tmp_path / 'home' / 'things-images'
    with pytest.raises(local.LocalDataMissing) as caught:
        eeg.load_stimulus_set()
    words = re.search(r'run `(python -m brainscore.data [^`]+)`', str(caught.value)).group(1).split()
    assert words == ['python', '-m', 'brainscore.data', 'package', 'things-images', '--accept-licence']
    assert command.main(words[3:]) == 0
    assert len(eeg.load_stimulus_set()) == len(IMAGES)
    with pytest.raises(FileExistsError, match=re.escape(f'To build again, delete the folder {images}, then run the '
                                                        'command again.')):
        package_data('things-images', accept_licence=True)
    shutil.rmtree(images)                       # the remedy, then the command
    assert command.main(words[3:]) == 0
    assert len(eeg.load_stimulus_set()) == len(IMAGES)
    assert json.loads((images / 'build.json').read_text())['name'] == 'things-images'

"""The things-images builder on a made-up archive behind made-up addresses: nothing is downloaded without
--accept-licence; with it, the password is read from the password file, the archive is checked and unpacked at the
things-images place, and each recorded image is checked."""
import binascii
import hashlib
import json
import struct
import zlib

import pytest

from brainscore.data.things_eeg2 import data as things_eeg2_data

IMAGES = {'aardvark/aardvark_01b.jpg': b'one', 'abacus/abacus_01b.jpg': b'two'}
PASSWORD_TEXT = ('By using this password for unzipping the images, I confirm that I have read and agree\n'
                 'to the license agreement (LICENSE).\n\nPassword for images_THINGS.zip: made-up\n')


def _encrypted_zip(files: dict, password: bytes) -> bytes:
    """A zip with traditional PKWARE encryption (what the THINGS archive uses), stored members."""
    def crypt(data: bytes, crc: int) -> bytes:
        keys = [0x12345678, 0x23456789, 0x34567890]

        def update(byte):
            keys[0] = zlib.crc32(bytes([byte]), keys[0] ^ 0xFFFFFFFF) ^ 0xFFFFFFFF
            keys[1] = ((keys[1] + (keys[0] & 0xFF)) * 134775813 + 1) & 0xFFFFFFFF
            keys[2] = zlib.crc32(bytes([keys[1] >> 24]), keys[2] ^ 0xFFFFFFFF) ^ 0xFFFFFFFF
        for byte in password:
            update(byte)
        out = bytearray()
        for byte in bytes(11) + bytes([crc >> 24]) + data:
            k = keys[2] | 2
            out.append(byte ^ (((k * (k ^ 1)) >> 8) & 0xFF))
            update(byte)
        return bytes(out)
    body, directory = bytearray(), bytearray()
    for name, data in {'object_images/' + n: d for n, d in files.items()}.items():
        crc, encoded = binascii.crc32(data), name.encode()
        payload = crypt(data, binascii.crc32(data))
        fields = struct.pack('<HHHHHIII', 20, 1, 0, 0, 0, crc, len(payload), len(data))
        directory += (struct.pack('<IH', 0x02014b50, 20) + fields + struct.pack('<HHHHHII', len(encoded), 0, 0, 0, 0, 0,
                                                                                len(body)) + encoded)
        body += struct.pack('<I', 0x04034b50) + fields + struct.pack('<HH', len(encoded), 0) + encoded + payload
    end = struct.pack('<IHHHHIIH', 0x06054b50, 0, 0, len(files), len(files), len(directory), len(body), 0)
    return bytes(body + directory + end)


def make_source(folder, monkeypatch) -> dict:
    """The made-up OSF files in ``folder/osf`` (a source folder the command reads where it is, and the targets of
    the file:// addresses of the record), and the recorded sha1 of the made-up images."""
    import zipfile
    from brainscore.data.cneuromod import data as cneuromod
    served = folder / 'osf'
    served.mkdir(parents=True)
    (served / 'images_THINGS.zip').write_bytes(_encrypted_zip(IMAGES, b'made-up'))
    (served / 'password_images.txt').write_text(PASSWORD_TEXT)
    with zipfile.ZipFile(served / 'images_THINGS.zip') as archive, pytest.raises(RuntimeError, match='encrypted'):
        archive.read('object_images/aardvark/aardvark_01b.jpg')      # the made-up archive needs its password
    record = {path.name: {'url': path.as_uri(), 'bytes': str(path.stat().st_size),
                          'sha256': hashlib.sha256(path.read_bytes()).hexdigest()} for path in served.iterdir()}
    monkeypatch.setattr(things_eeg2_data, 'osf_record', lambda: record)
    checksums = folder / 'sha1.csv'
    checksums.write_text('stimulus_id,sha1\n' + ''.join(f'{name.rsplit("/", 1)[1][:-4]},{hashlib.sha1(data).hexdigest()}\n'
                                                        for name, data in IMAGES.items()))
    monkeypatch.setattr(cneuromod, 'IMAGE_CHECKSUMS', checksums)
    return record


@pytest.fixture
def made_up(tmp_path, monkeypatch):
    monkeypatch.setenv('BRAINSCORE_DATA_HOME', str(tmp_path / 'home'))
    return make_source(tmp_path / 'served', monkeypatch)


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
    given.write_bytes(_encrypted_zip({**IMAGES, 'abacus/abacus_02s.jpg': b'three'}, b'made-up'))
    with pytest.raises(SystemExit) as stop:
        command.main(['package', 'things-images', '--accept-licence', '--source', str(tmp_path / 'served')])
    assert stop.value.code == 2 and not (tmp_path / 'home' / 'things-images').exists()
    printed = capsys.readouterr()
    assert 'images_THINGS.zip: sha256' in printed.err + printed.out and 'as OSF states' not in printed.out


@pytest.mark.parametrize('record', ['build', 'placed by hand'])
def test_the_command_that_a_partial_images_folder_names_runs_on_it(record, made_up, tmp_path, monkeypatch, capsys):
    import re
    import shutil
    from brainscore.data import __main__ as command
    from brainscore.data import local
    from brainscore.data.things_eeg2 import data as eeg
    hosted = tmp_path / 'home' / 'hosted' / 'things-eeg2'      # the table as fetched: the hosted file
    hosted.mkdir(parents=True)
    (hosted / 'stimuli.csv').write_text('split,image_index,stimulus_id,concept,file,sha256\n' + ''.join(
        f'training,{index},{name[:-4].rsplit("/", 1)[1]},c,{name},{hashlib.sha256(data).hexdigest()}\n'
        for index, (name, data) in enumerate(IMAGES.items())))
    pinned = eeg.sha256(hosted / 'stimuli.csv')
    monkeypatch.setattr(eeg, '_hosted_sha256', lambda: {'stimuli.csv': pinned})
    images = tmp_path / 'home' / 'things-images'
    if record == 'build':
        assert command.main(['package', 'things-images', '--accept-licence']) == 0
        (images / 'abacus' / 'abacus_01b.jpg').unlink()
    else:
        (images / 'aardvark').mkdir(parents=True)
        (images / 'aardvark' / 'aardvark_01b.jpg').write_bytes(IMAGES['aardvark/aardvark_01b.jpg'])
    with pytest.raises(local.LocalDataMissing) as caught:
        eeg.load_stimulus_set()
    words = re.search(r'run `(python -m brainscore.data [^`]+)`', str(caught.value)).group(1).split()
    assert words == ['python', '-m', 'brainscore.data', 'package', 'things-images', '--accept-licence']
    if record == 'placed by hand':              # an image that no build.json lists is never replaced
        from brainscore.data import package_data
        with pytest.raises(FileExistsError, match='lists no entry for files that this run makes \\(1\\): '
                                                  'aardvark/aardvark_01b.jpg. Nothing is changed. Move them'):
            package_data('things-images', accept_licence=True)
        images.rename(tmp_path / 'moved')       # the remedy that the refusal names, then the command
    assert command.main(words[3:]) == 0
    assert len(eeg.load_stimulus_set()) == len(IMAGES)
    assert json.loads((images / 'build.json').read_text())['name'] == 'things-images'

"""The made-up sources of the two builds of this plugin, with tiny values (no download): the OSF files of THINGS EEG2,
and the THINGS image archive, encrypted as the published one."""
import binascii
import hashlib
import struct
import zipfile
import zlib

import numpy as np
import pytest

from brainscore.data.things_eeg2 import data as things_eeg2_data
from brainscore.data.things_eeg2.data_packaging.package import PARTICIPANTS

TRAIN = ['aardvark_01b.jpg', 'aardvark_02s.jpg', 'abacus_01b.jpg']
TEST = ['aircraft_carrier_06s.jpg', 'antelope_01b.jpg']
PINNED = {}     # the OSF record of the made-up source files of a test: file name to its row


def make_source(folder):
    """object_images/ and osf/ (image_metadata.npy and one zip per participant) with tiny made-up values; the
    osf/ files are the pinned OSF record of the test."""
    for name in TRAIN + TEST:
        path = folder / 'object_images' / name.rsplit('_', 1)[0] / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())
    concepts = lambda names: [f'{i:05d}_{n.rsplit("_", 1)[0]}' for i, n in enumerate(names, 1)]
    (folder / 'osf').mkdir()
    np.save(folder / 'osf' / 'image_metadata.npy', {
        'train_img_files': TRAIN, 'train_img_concepts': concepts(TRAIN), 'train_img_concepts_THINGS': concepts(TRAIN),
        'test_img_files': TEST, 'test_img_concepts': concepts(TEST), 'test_img_concepts_THINGS': concepts(TEST)})
    for p, participant in enumerate(PARTICIPANTS):
        with zipfile.ZipFile(folder / 'osf' / f'{participant}.zip', 'w') as archive:
            for split, images, repetitions in (('training', TRAIN, 4), ('test', TEST, 80)):
                values = np.random.default_rng(p).standard_normal((len(images), repetitions, 17, 100)).astype(np.float32)
                path = folder / f'{participant}_{split}.npy'
                np.save(path, {'preprocessed_eeg_data': values, 'ch_names': [f'c{i}' for i in range(17)],
                               'times': np.linspace(-0.2, 0.79, 100)})
                archive.write(path, f'{participant}/preprocessed_eeg_{split}.npy')
                path.unlink()
    for path in (folder / 'osf').iterdir():
        PINNED[path.name] = {'url': path.as_uri(), 'bytes': str(path.stat().st_size),
                             'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    return folder


IMAGES = {'aardvark/aardvark_01b.jpg': b'one', 'abacus/abacus_01b.jpg': b'two'}
PASSWORD_TEXT = ('By using this password for unzipping the images, I confirm that I have read and agree\n'
                 'to the license agreement (LICENSE).\n\nPassword for images_THINGS.zip: made-up\n')


def encrypted_zip(files: dict, password: bytes) -> bytes:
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


def make_images_source(folder, monkeypatch) -> dict:
    """The made-up OSF files in ``folder/osf`` (a source folder the command reads where it is, and the targets of
    the file:// addresses of the record), and the recorded sha1 of the made-up images."""
    from brainscore.data.cneuromod import data as cneuromod
    served = folder / 'osf'
    served.mkdir(parents=True)
    (served / 'images_THINGS.zip').write_bytes(encrypted_zip(IMAGES, b'made-up'))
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


def things_eeg2_source(tmp_path, monkeypatch, offline):
    PINNED.clear()
    source = make_source(tmp_path / 'things-eeg2')
    monkeypatch.setattr(things_eeg2_data, 'osf_record', lambda: dict(PINNED))
    return source


def things_images_source(tmp_path, monkeypatch, offline):
    make_images_source(tmp_path / 'served', monkeypatch)
    return tmp_path / 'served'


SOURCES = {'things-eeg2': things_eeg2_source, 'things-images': things_images_source}

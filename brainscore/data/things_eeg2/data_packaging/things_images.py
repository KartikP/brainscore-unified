"""Put the THINGS images (Hebart et al. 2019) at the ``things-images`` place; ``package_data('things-images')``
runs this, and only with the user's acceptance of their licence.

    python -m brainscore.data package things-images --accept-licence

The images are ``images_THINGS.zip`` of the public OSF project jum2f (https://osf.io/jum2f). The archive has a
password, which the public file ``password_images.txt`` of the same project gives with the licence sentence; the
script reads that file at run time and prints the sentence before it downloads the archive. Both downloads are
checked against the bytes and the sha256 that OSF states (``osf_source.csv``), and so is a file of the source folder
(``osf/images_THINGS.zip``, ``osf/password_images.txt``), which is read where it is. Each image is then checked against the
sha1 that ``brainscore/data/cneuromod/things_images_sha1.csv`` records.

Output (``--out``): the ``object_images`` folder of the archive, one folder per concept
(``aardvark/aardvark_01b.jpg``).
"""
import argparse
import hashlib
import shutil
import sys
from pathlib import Path, PurePosixPath

from brainscore.data._local_build import write_new
from brainscore.data.things_eeg2.data_packaging.package import fetch

ARCHIVE, PASSWORD_FILE, TOP = 'images_THINGS.zip', 'password_images.txt', 'object_images'
LICENCE = ('The THINGS images are for research and non-commercial use only; their copyright belongs to their owners, '
           'and they must not be distributed or changed without the permission of the owners (the LICENSE file of '
           'https://osf.io/jum2f).')


def refusal() -> str:
    return (f'{LICENCE}\nThe command downloads and unpacks them only when you accept that licence: run\n'
            '    python -m brainscore.data package things-images --accept-licence')


def password(path: Path) -> tuple:
    """``(licence sentence, password)`` of the project's password file."""
    text = path.read_text()
    sentence, found = [], None
    for line in text.splitlines():
        if line.startswith(f'Password for {ARCHIVE}:'):
            found = line.split(':', 1)[1].strip()
        elif line.strip():
            sentence.append(line.strip())
    if not found:
        raise RuntimeError(f'{path.name} names no password for {ARCHIVE}: its form changed; tell a maintainer.')
    return ' '.join(sentence), found.encode()


def _copy(opened, member, secret: bytes, path: Path) -> None:
    with opened.open(member, pwd=secret) as source, path.open('wb') as handle:     # a new file (write_new)
        shutil.copyfileobj(source, handle, 1 << 22)


def unpack(archive: Path, secret: bytes, output: Path) -> int:
    """Each file under ``object_images/`` of the archive into ``output``, without that top folder."""
    import zipfile
    count = 0
    with zipfile.ZipFile(archive) as opened:
        for member in opened.infolist():
            parts = PurePosixPath(member.filename).parts
            if member.is_dir() or not parts or parts[0] != TOP or len(parts) < 2:
                continue
            if any(part in ('', '.', '..') for part in parts) or member.filename.startswith('/'):
                raise RuntimeError(f'{archive.name}: the member {member.filename!r} is not a plain relative path')
            target = output.joinpath(*parts[1:])
            target.parent.mkdir(parents=True, exist_ok=True)
            write_new(target, lambda path: _copy(opened, member, secret, path))
            count += 1
    return count


def check(output: Path) -> None:
    """Every image that the CNeuroMod THINGS checksums name is there, with its recorded sha1."""
    import csv
    from brainscore.data.cneuromod.data import IMAGE_CHECKSUMS
    with Path(IMAGE_CHECKSUMS).open() as handle:
        rows = list(csv.DictReader(handle))
    wrong = []
    for row in rows:
        path = output / row['stimulus_id'].rsplit('_', 1)[0] / f"{row['stimulus_id']}.jpg"
        if not path.is_file() or hashlib.sha1(path.read_bytes()).hexdigest() != row['sha1']:
            wrong.append(str(path.relative_to(output)))
    if wrong:
        raise RuntimeError(f'{len(wrong)} of {len(rows)} recorded images are missing or differ after the unpack '
                           f'(for example {wrong[0]}).')


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--work', required=True, type=Path)
    parser.add_argument('--accept-licence', choices=('yes', 'no'), default='no')
    args = parser.parse_args(argv)
    if args.accept_licence != 'yes':
        raise SystemExit(refusal())          # before any download
    read = []
    sentence, secret = password(fetch(PASSWORD_FILE, args.source, args.work, read))
    print(f'{LICENCE}\nYou accepted it with --accept-licence. The password file states: {sentence}', flush=True)
    archive = fetch(ARCHIVE, args.source, args.work, read)
    args.out.mkdir(parents=True, exist_ok=True)
    print(f'{ARCHIVE}: sha256 as OSF states; unpacking {TOP} into {args.out}', flush=True)
    count = unpack(archive, secret, args.out)
    check(args.out)
    print(f'{count} images unpacked and checked.', flush=True)


if __name__ == '__main__':
    main(sys.argv[1:])

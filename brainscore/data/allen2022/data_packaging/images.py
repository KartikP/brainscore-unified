"""Package the images of one NSD participant; ``package_data('allen2022-nsd-images', part='subj01')`` runs this.

    python -m brainscore.data.allen2022.data_packaging.images --source <folder> --out <new folder> [--part subj01]

The source is a folder with the layout of the NSD store (``nsddata_stimuli/stimuli/nsd/nsd_stimuli.hdf5``,
``nsddata/experiments/nsd/nsd_expdesign.mat``), read where it is. When it does not exist, the two files are
downloaded from the public NSD store into ``$BRAINSCORE_DATA_HOME/sources/nsd``, each checked against its
recorded sha1 (``nsd_source_sha1.csv``).

The images of a participant are the 10,000 of the experiment design (``subjectim``), in its order: the first 1,000
are the images every participant saw (``split`` ``test``), the others that participant's own (``train``). This is
the order of the rows of ``betas_mean.npy`` of ``allen2022-nsd``. Each image (425 x 425 pixels, RGB) is written once
as ``images/nsd_XXXXX.png`` (its 0-indexed id among the 73,000), so the shared images of several participants are
one file.

Output: ``images/``; per participant the folder ``subjAA/`` (the part ``package_data`` adds) with ``stimuli.csv``
(``stimulus_id``, ``nsd_id``, ``image_file`` under the output
folder, ``split``, ``pixels_sha1``: the sha1 of the image's pixel bytes as in the source file, which does not depend
on the PNG encoder) and ``done.json``, written last.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from .package import DESIGN, design, fetch

IMAGES = 'nsddata_stimuli/stimuli/nsd/nsd_stimuli.hdf5'


def participant(subject: int, out: Path, get) -> None:
    import h5py
    from PIL import Image
    name = f'subj{subject:02d}'
    if (out / name / 'done.json').is_file():
        print(f'{name}: done, skipped', flush=True)
        return
    _, ids, n_shared = design(get(DESIGN))
    ids = ids[subject - 1]
    (out / 'images').mkdir(parents=True, exist_ok=True)
    rows = []
    with h5py.File(get(IMAGES), 'r') as source:
        brick = source['imgBrick']
        for position, nsd_id in enumerate(ids):
            pixels = np.asarray(brick[int(nsd_id)])
            stimulus_id = f'nsd_{int(nsd_id):05d}'
            path = out / 'images' / f'{stimulus_id}.png'
            if not path.is_file():
                part = path.with_name(f'{path.name}.{os.getpid()}.part')     # two participants at once: no clash
                Image.fromarray(pixels).save(part, format='PNG')
                part.rename(path)
            rows.append((stimulus_id, int(nsd_id), f'images/{stimulus_id}.png',
                         'test' if position < n_shared else 'train', hashlib.sha1(pixels.tobytes()).hexdigest()))
            if (position + 1) % 1000 == 0:
                print(f'{name}: {position + 1}/{len(ids)} images', flush=True)
    import pandas as pd
    (out / name).mkdir(exist_ok=True)
    pd.DataFrame(rows, columns=['stimulus_id', 'nsd_id', 'image_file', 'split', 'pixels_sha1']).to_csv(
        out / name / 'stimuli.csv', index=False)
    (out / name / 'done.json').write_text(json.dumps({'subject': subject, 'images': len(ids), 'shared': int(n_shared),
                                                       'source': IMAGES}))
    print(f'{name}: done', flush=True)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--part', default='', help='one participant, subj01 to subj08')
    args = parser.parse_args(argv)
    if Path(args.source).exists():      # read where it is
        source = Path(args.source)
        get = lambda key: source / key
    else:
        from brainscore.data.local import data_home
        root = data_home() / 'sources' / 'nsd'
        get = lambda key: fetch(root, key)
    subjects = ([int(args.part.removeprefix('subj'))] if args.part       # else every participant of the design
                else list(range(1, design(get(DESIGN))[1].shape[0] + 1)))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for subject in subjects:
        participant(subject, out, get)


if __name__ == '__main__':
    main()

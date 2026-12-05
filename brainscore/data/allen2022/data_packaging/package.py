"""Package the Natural Scenes Dataset responses on the cortex surface; ``package_data('allen2022-nsd')`` runs this.

    python -m brainscore.data.allen2022.data_packaging.package --source <folder> --out <new folder> [--part subj01]

The source is a folder with the layout of the NSD store (``nsddata_betas/ppdata/subjAA/fsaverage/
betas_fithrf_GLMdenoise_RR/``, ``nsddata/experiments/nsd/nsd_expdesign.mat``, ``nsddata/freesurfer/
fsaverage/label/``), read where it is. When it does not exist, the needed files are downloaded from the
public NSD store into ``$BRAINSCORE_DATA_HOME/sources/nsd``, each checked against its recorded sha1; a stopped
run resumes with the files that are there, and the session files of a participant are deleted when that
participant is packaged. A source folder gives the participants and sessions it holds.

Steps, as the Allen2022 surface assemblies of brainscore_vision were made, without a region mask: each
vertex is z-scored within its session (750 trials; the NSD noise ceilings assume this), then the trials of
one image are averaged over the repetitions that have data. All 327,684 fsaverage vertices (left then right
hemisphere) and all images of the participant are kept.

Output, per participant ``subjAA/``:

- ``betas_mean.npy``: images x vertices, float32. NaN: the image was not shown, or the vertex has no data
  in each session of the image.
- ``n_reps.npy``: the repetitions of each image; ``nsd_id.npy``: its 0-indexed id among the 73,000 images.
- ``shared_per_rep.npy``: the 1000 images every participant saw, images x 3 repetitions x vertices.
- ``ncsnr.npy``: the released noise ceiling signal-to-noise ratio of each vertex.
- ``missing.npz``: the vertices with no data in a session, and the repetitions of each image they lack.
- ``done.json``, written last: a participant without it is built again from its first session.

And ``vertices.npz``: hemisphere, vertex index, the atlas labels and a mask for each of V1, V2, V4, IT.
"""
import argparse
import functools
import hashlib
import shutil
import json
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

STORE = 'https://natural-scenes-dataset.s3.amazonaws.com/'
SESSIONS = {1: 40, 2: 40, 3: 32, 4: 30, 5: 40, 6: 32, 7: 40, 8: 30}     # the sessions of the NSD store
BETAS = 'nsddata_betas/ppdata/subj{subject:02d}/fsaverage/betas_fithrf_GLMdenoise_RR/'
DESIGN = 'nsddata/experiments/nsd/nsd_expdesign.mat'
RECORD = Path(__file__).parents[1] / 'nsd_source_sha1.csv'      # the sha1 of each file this script reads
LABELS = 'nsddata/freesurfer/fsaverage/label/'
ATLASES = ('Kastner2015', 'streams', 'nsdgeneral', 'HCP_MMP1', 'corticalsulc')


def fetch(root: Path, key: str) -> Path:
    """The file ``key`` of the NSD store under ``root``; a file that is there is not downloaded again. A
    download is checked against its recorded sha1 before it gets its name."""
    path = root / key
    if path.is_file():
        return path
    if key not in _recorded():
        raise KeyError(f'{key} has no sha1 in {RECORD.name}: add the file to the record before the script reads it.')
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + '.part')
    request = urllib.request.Request(STORE + key)
    if part.is_file():      # continue a stopped download
        request.add_header('Range', f'bytes={part.stat().st_size}-')
    try:
        with urllib.request.urlopen(request) as response, open(part, 'ab' if response.status == 206 else 'wb') as file:
            while block := response.read(1 << 22):
                file.write(block)
    except urllib.error.HTTPError as error:
        if error.code != 416:       # 416: the part file already holds every byte; the sha1 decides
            raise
    if _sha1(part) != _recorded()[key]:
        part.unlink()
        raise OSError(f'{STORE + key}: the downloaded file does not have the sha1 recorded in {RECORD.name} '
                      f'({_recorded()[key]}). The download is removed; run the command again. If it fails again, '
                      f'the file of the NSD store changed.')
    part.rename(path)
    return path


def _sha1(path: Path) -> str:
    digest = hashlib.sha1()
    with open(path, 'rb') as file:
        while block := file.read(1 << 22):
            digest.update(block)
    return digest.hexdigest()


@functools.cache
def _recorded() -> dict:
    """``{file of the NSD store: sha1}``, as downloaded on 2026-12-02 (``nsd_source_sha1.csv``)."""
    return {line.split(',')[0]: line.split(',')[1] for line in RECORD.read_text().splitlines()[1:]}


def zscored(path: Path) -> np.ndarray:
    """One hemisphere of one session as trials x vertices, each vertex z-scored over the session."""
    import nibabel
    betas = np.asarray(nibabel.load(str(path)).dataobj, dtype=np.float64)
    betas = betas.reshape(betas.shape[0], -1)       # vertices x trials
    mean = betas.mean(axis=1, keepdims=True)
    spread = betas.std(axis=1, keepdims=True)
    spread[spread == 0] = 1.0       # a flat vertex stays 0
    return ((betas - mean) / spread).T.astype(np.float32)


def design(path: Path) -> tuple:
    """``(image of each trial, 73k id of each image per participant, number of shared images)``; images and
    ids are counted from 0. The shared images are the first images of each participant."""
    import scipy.io
    content = scipy.io.loadmat(str(path))
    order = content['masterordering'].ravel().astype(np.int64) - 1
    ids = content['subjectim'].astype(np.int64) - 1
    shared = content['sharedix'].ravel().astype(np.int64) - 1
    assert (ids[:, :len(shared)] == shared).all(), 'the first images of each participant are the shared ones'
    return order, ids, len(shared)


def participant(subject: int, n_sessions: int, out: Path, get) -> None:
    import nibabel
    folder = out / f'subj{subject:02d}'
    if (folder / 'done.json').is_file():
        print(f'subj{subject:02d}: done, skipped', flush=True)
        return
    folder.mkdir(parents=True, exist_ok=True)
    order, ids, n_shared = design(get(DESIGN))
    betas = BETAS.format(subject=subject)
    VERTICES, TRIALS = (nibabel.load(str(get(f'{betas}lh.betas_session01.mgh'))).shape[i] for i in (0, -1))
    n_images, n_vertices = ids.shape[1], 2 * VERTICES
    # Sums first, divided at the end: a restart builds these files again from zero.
    total = np.lib.format.open_memmap(folder / 'betas_mean.part.npy', mode='w+', dtype=np.float32,
                                      shape=(n_images, n_vertices))
    per_rep = np.lib.format.open_memmap(folder / 'shared_per_rep.part.npy', mode='w+', dtype=np.float32,
                                        shape=(n_shared, 3, n_vertices))
    per_rep[:] = np.nan
    n_reps = np.zeros(n_images, dtype=np.int8)
    missing = {}        # vertex -> repetitions of each image without data (NaN in the source)
    for session in range(1, n_sessions + 1):
        images = order[(session - 1) * TRIALS: session * TRIALS]
        unique, inverse = np.unique(images, return_inverse=True)
        reps = n_reps[images].copy()            # the repetition number of each trial
        for position in range(TRIALS):          # an image shown twice in one session
            reps[position] += np.count_nonzero(images[:position] == images[position])
        for hemisphere, offset in (('lh', 0), ('rh', VERTICES)):
            z = zscored(get(f'{betas}{hemisphere}.betas_session{session:02d}.mgh'))
            for position in np.flatnonzero(images < n_shared):
                per_rep[images[position], reps[position], offset:offset + VERTICES] = z[position]
            for vertex in np.flatnonzero(np.isnan(z).any(axis=0)):      # no data: adds nothing, and is counted
                np.add.at(missing.setdefault(offset + int(vertex), np.zeros(n_images, dtype=np.int8)), images, 1)
                z[:, vertex] = 0
            summed = np.zeros((len(unique), VERTICES), dtype=np.float32)
            np.add.at(summed, inverse, z)
            total[unique, offset:offset + VERTICES] += summed
        np.add.at(n_reps, images, 1)
        print(f'subj{subject:02d} session {session:02d}/{n_sessions}', flush=True)
    with np.errstate(invalid='ignore', divide='ignore'):
        for first in range(0, n_images, 500):       # the mean, in blocks
            block = slice(first, first + 500)
            counts = n_reps[block].astype(np.float32)[:, None]
            total[block] = np.where(counts > 0, total[block] / counts, np.nan)
        for vertex, lacking in missing.items():
            present = (n_reps - lacking).astype(np.float32)
            total[:, vertex] = np.where(present > 0, total[:, vertex] * n_reps / present, np.nan)
    total.flush(), per_rep.flush()
    del total, per_rep
    np.save(folder / 'ncsnr.npy', np.concatenate([
        np.asarray(nibabel.load(str(get(f'{betas}{h}.ncsnr.mgh'))).dataobj, dtype=np.float32).ravel() for h in ('lh', 'rh')]))
    np.save(folder / 'n_reps.npy', n_reps)
    np.save(folder / 'nsd_id.npy', ids[subject - 1].astype(np.int32))
    np.savez(folder / 'missing.npz', vertex=np.array(sorted(missing), dtype=np.int64),
             repetitions=np.array([missing[v] for v in sorted(missing)], dtype=np.int8).reshape(len(missing), n_images))
    (folder / 'betas_mean.part.npy').rename(folder / 'betas_mean.npy')
    (folder / 'shared_per_rep.part.npy').rename(folder / 'shared_per_rep.npy')
    (folder / 'done.json').write_text(json.dumps({
        'subject': subject, 'sessions': n_sessions, 'images_shown': int((n_reps > 0).sum()),
        'images_with_3_repetitions': int((n_reps == 3).sum()), 'vertices_missing_in_a_session': len(missing),
        'source': betas}))
    print(f'subj{subject:02d}: done', flush=True)


def vertices(out: Path, get) -> None:
    import nibabel
    labels = {atlas: np.concatenate([np.asarray(nibabel.load(str(get(f'{LABELS}{h}.{atlas}.mgz'))).dataobj).ravel()
                                     for h in ('lh', 'rh')]) for atlas in ATLASES}
    # The regions of the Allen2022 surface benchmarks. hV4 and the ventral stream overlap: one mask each.
    regions = {'region_V1': np.isin(labels['Kastner2015'], [1, 2]), 'region_V2': np.isin(labels['Kastner2015'], [3, 4]),
               'region_V4': labels['Kastner2015'] == 7, 'region_IT': labels['streams'] == 5}
    # The name of each label value of an atlas (its colour table): `<atlas>_names[value]`.
    names = {}
    for atlas in ATLASES:
        rows = [line.split() for line in get(f'{LABELS}{atlas}.mgz.ctab').read_text().splitlines() if line.strip()]
        table = np.full(max(int(row[0]) for row in rows) + 1, '', dtype=object)
        for row in rows:
            table[int(row[0])] = row[1]
        names[f'{atlas}_names'] = table.astype(str)
    in_hemisphere = len(labels[ATLASES[0]]) // 2
    np.savez(out / 'vertices.npz', space='fsaverage', hemisphere=np.repeat(['lh', 'rh'], in_hemisphere),
             vertex_index=np.tile(np.arange(in_hemisphere), 2), **regions, **labels, **names)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--part', default='', help='one participant, subj01 to subj08')
    args = parser.parse_args(argv)
    subjects = [int(args.part.removeprefix('subj'))] if args.part else list(SESSIONS)
    downloads = not Path(args.source).exists()       # decided once: a download makes folders
    if Path(args.source).exists():      # read where it is: the participants and sessions that are there
        source = Path(args.source)
        get = lambda key: source / key
        sessions = {subject: len(list((source / BETAS.format(subject=subject)).glob('lh.betas_session*.mgh')))
                    for subject in subjects}
        absent = [f'subj{subject:02d}' for subject, count in sessions.items() if not count]
        if args.part and absent:
            raise FileNotFoundError(f'{source} has no session file of {absent[0]} under {BETAS.format(subject=subjects[0])}')
        sessions = {subject: count for subject, count in sessions.items() if count}
    else:
        from brainscore.data.local import data_home
        root = data_home() / 'sources' / 'nsd'
        get = lambda key: fetch(root, key)
        sessions = {subject: SESSIONS[subject] for subject in subjects}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    vertices(out, get)
    for subject, n_sessions in sessions.items():
        participant(subject, n_sessions, out, get)
        if downloads:                            # the session files this script downloaded: 28 to 37 GB
            shutil.rmtree(root / BETAS.format(subject=subject), ignore_errors=True)


if __name__ == '__main__':
    main()

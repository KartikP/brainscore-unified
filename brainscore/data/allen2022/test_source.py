"""A made-up NSD store for tests: 1 participant, 2 sessions of 6 trials, 4 images (2 shared), 3 vertices per
hemisphere; the second vertex of the right hemisphere has no data in session 2."""
import numpy as np

ORDER = np.array([1, 2, 3, 1, 2, 4, 3, 4, 1, 2, 3, 4])      # the image of each trial, counted from 1


def make_source(source, nibabel, participants: int = 1) -> dict:
    """Write the store under ``source``; returns ``{(session, hemisphere): vertices x trials}`` of participant 1.
    A second participant has the same trial order and other values."""
    import scipy.io
    from brainscore.data.allen2022.data_packaging import package
    rng = np.random.default_rng(1)
    (source / package.DESIGN).parent.mkdir(parents=True)
    scipy.io.savemat(source / package.DESIGN, {'masterordering': ORDER, 'subjectim': np.array([[11, 12, 13, 14], [11, 12, 15, 16]][:participants]),
                                               'sharedix': np.array([11, 12])})
    betas = {}
    for subject in range(1, participants + 1):
        folder = source / package.BETAS.format(subject=subject)
        folder.mkdir(parents=True)
        for session in (1, 2):
            for hemisphere in ('lh', 'rh'):
                values = rng.standard_normal((3, 1, 1, 6)).astype(np.float32)
                if (session, hemisphere) == (2, 'rh'):
                    values[1] = np.nan
                if subject == 1:
                    betas[session, hemisphere] = values.reshape(3, 6)
                nibabel.save(nibabel.MGHImage(values, np.eye(4)), str(folder / f'{hemisphere}.betas_session{session:02d}.mgh'))
        for hemisphere in ('lh', 'rh'):
            nibabel.save(nibabel.MGHImage(np.full((3, 1, 1), 0.5, dtype=np.float32), np.eye(4)),
                         str(folder / f'{hemisphere}.ncsnr.mgh'))
    (source / package.LABELS).mkdir(parents=True)
    for hemisphere in ('lh', 'rh'):
        for atlas in package.ATLASES:
            label = {'Kastner2015': [1, 3, 7], 'streams': [0, 5, 5]}.get(atlas, [0, 1, 0])
            nibabel.save(nibabel.MGHImage(np.array(label, dtype=np.int32).reshape(3, 1, 1), np.eye(4)),
                         str(source / package.LABELS / f'{hemisphere}.{atlas}.mgz'))
            (source / package.LABELS / f'{atlas}.mgz.ctab').write_text('0 Unknown\n1 first\n3 third\n5 fifth\n7 seventh\n')
    return betas


def make_images(source, participants: int = 2) -> np.ndarray:
    """The NSD image file and the experiment design under ``source``: 16 images of 4 x 4 pixels; participant 1
    saw images 11 to 14 and participant 2 images 11, 12, 15, 16 (counted from 1; 11 and 12 shared). Returns the
    images."""
    import h5py
    import scipy.io
    from brainscore.data.allen2022.data_packaging import images, package
    (source / package.DESIGN).parent.mkdir(parents=True, exist_ok=True)
    scipy.io.savemat(source / package.DESIGN, {'masterordering': ORDER,
                                               'subjectim': np.array([[11, 12, 13, 14], [11, 12, 15, 16]][:participants]),
                                               'sharedix': np.array([11, 12])})
    pixels = np.random.default_rng(2).integers(0, 256, (16, 4, 4, 3), dtype=np.uint8)
    (source / images.IMAGES).parent.mkdir(parents=True)
    with h5py.File(source / images.IMAGES, 'w') as file:
        file['imgBrick'] = pixels
    return pixels


def nsd_source(tmp_path, monkeypatch, offline):
    import nibabel
    make_source(tmp_path / 'nsd', nibabel)
    return tmp_path / 'nsd'


def nsd_images_source(tmp_path, monkeypatch, offline):
    make_images(tmp_path / 'nsd')
    return tmp_path / 'nsd'


SOURCES = {'allen2022-nsd': nsd_source, 'allen2022-nsd-images': nsd_images_source}

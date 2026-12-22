"""A tiny made-up competition tree of Algonauts 2025, with one short film (ffmpeg)."""
import subprocess

import numpy as np


def make_film(path):
    """5 seconds of a test picture with a tone (ffmpeg)."""
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'lavfi', '-i', 'testsrc=duration=5:size=64x48:rate=25',
                    '-f', 'lavfi', '-i', 'sine=duration=5:sample_rate=16000', '-shortest',
                    '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-c:a', 'aac', str(path)], check=True)
    return path.read_bytes()


def make_source(root, participants=(1, 2, 3, 5), film=b''):
    """A tiny competition tree: one Friends film of 3 scans, one S7 and one OOD film."""
    import h5py
    for participant in participants:
        sub = f'sub-{participant:02d}'
        (root / 'fmri' / sub / 'func').mkdir(parents=True)
        with h5py.File(root / 'fmri' / sub / 'func' / f'{sub}_task-friends_s1_bold.h5', 'w') as h5:
            h5['ses-001_task-s01e01a'] = np.full((3, 1000), participant, dtype=np.float32)
        counts = root / 'fmri' / sub / 'target_sample_number'
        counts.mkdir()
        np.save(counts / f'{sub}_friends-s7_fmri_samples.npy', {'s07e01a': 2})
        np.save(counts / f'{sub}_ood_fmri_samples.npy', {'chaplin1': 2})
    films = {'friends/s1/friends_s01e01a.mkv': film, 'friends/s7/friends_s07e01a.mkv': b'',
             'ood/chaplin/task-chaplin1_video.mkv': b''}
    for relative, content in films.items():
        (root / 'stimuli/movies' / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / 'stimuli/movies' / relative).write_bytes(content)
    (root / 'stimuli/movies/movie10').mkdir()


def with_a_film(tmp_path, monkeypatch, offline):
    make_source(tmp_path / 'native', film=make_film(tmp_path / 'film.mkv'))
    return tmp_path / 'native'


SOURCES = {'Algonauts2025-friends': with_a_film}

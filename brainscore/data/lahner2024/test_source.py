"""The made-up sources of the four builds of this plugin: two clips that ffmpeg makes, one run of the surface time
series and one table of head motion."""
import subprocess
import sys
import types

import numpy as np
import pandas as pd

import brainscore


def make_clips(folder, monkeypatch):
    """Two tiny hosted clips, one with sound and one without, as ``load_stimulus_set`` gives them."""
    from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet
    folder.mkdir()
    paths = {'stimulus_0001': folder / '0001.mp4', 'stimulus_0002': folder / '0002.mp4'}
    for path, sound in zip(paths.values(), (True, False)):
        inputs = ['-f', 'lavfi', '-i', 'testsrc=duration=3:size=64x48:rate=25']
        if sound:
            inputs += ['-f', 'lavfi', '-i', 'sine=duration=3:sample_rate=16000']
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', *inputs, '-shortest', '-c:v', 'libx264',
                        '-pix_fmt', 'yuv420p', str(path)], check=True)
    stimuli = StimulusSet(pd.DataFrame({'stimulus_id': list(paths)}))
    stimuli.identifier = 'BOLDMoments'
    stimuli.stimulus_paths = {key: str(path) for key, path in paths.items()}
    monkeypatch.setattr(brainscore, 'load_stimulus_set', lambda identifier: stimuli)
    return paths


def _gifti(path, n_tr):
    """A made-up surface time series: ``n_tr`` arrays over a full fsaverage hemisphere, stored as the
    nibabel stand-in of ``make_series`` reads it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('wb') as handle:
        np.save(handle, np.stack([np.full(10242 + 5, t, dtype=np.float32) for t in range(n_tr)]))


def make_series(source, monkeypatch):
    """One run of ds005165 laid out as the bucket, with a file of the user beside it."""
    # The GIfTI reading of the builder: nibabel.load(path).agg_data(), one array per TR.
    nibabel = types.ModuleType('nibabel')
    nibabel.load = lambda path: types.SimpleNamespace(agg_data=lambda: tuple(np.load(path)))
    monkeypatch.setitem(sys.modules, 'nibabel', nibabel)
    func = source / 'derivatives/versionB/fmriprep/sub-01/ses-02/func'
    stem = 'sub-01_ses-02_task-test_run-1'
    for hemi in 'LR':
        _gifti(func / f'{stem}_hemi-{hemi}_space-fsaverage_bold.func.gii', n_tr=4)
    events = source / 'sub-01/ses-02/func' / f'{stem}_events.tsv'
    events.parent.mkdir(parents=True)
    pd.DataFrame({'onset': [0.0, 4.0], 'duration': [3.0, 3.0], 'trial_type': ['test', 'oddball'],
                  'stim_file': ['test/0001.mp4', 'n/a']}).to_csv(events, sep='\t', index=False)
    (source / 'derivatives/versionB/fmriprep/sub-01/my-notes.txt').write_text('mine')
    (source / 'run_records.pkl').write_bytes(b'an older checkpoint of mine')
    return f'ds005165/derivatives/versionB/fmriprep/sub-01/ses-02/func/{stem}_hemi-L_space-fsaverage_bold.func.gii'


def clips_source(tmp_path, monkeypatch, offline):
    make_clips(tmp_path / 'clips', monkeypatch)


def series_source(tmp_path, monkeypatch, offline):
    key = make_series(tmp_path / 'ds005165', monkeypatch)

    def aws(argv):
        assert argv[1:3] == ['s3', 'ls'], argv
        named = argv[-1].endswith('/sub-01/')
        return types.SimpleNamespace(stdout=f'2026-01-01 00:00:00 1 {key}\n' if named else '', returncode=0)
    offline.programs['aws'] = aws
    return tmp_path / 'ds005165'


def motion_source(tmp_path, monkeypatch, offline):
    tsv = pd.DataFrame({column: [0.0, 0.1] for column in (
        'trans_x', 'trans_y', 'trans_z', 'rot_x', 'rot_y', 'rot_z', 'csf', 'white_matter')})
    tsv['framewise_displacement'] = ['n/a', 0.2]
    offline.objects['ds005165/derivatives/versionB/fmriprep/sub-01/ses-02/func/'
                    'sub-01_ses-02_task-test_run-1_desc-confounds_timeseries.tsv'] = \
        tsv.to_csv(sep='\t', index=False).encode()


SOURCES = {'lahner2024-frames': clips_source, 'lahner2024-sound': clips_source,
           'Lahner2024-fMRI-timeresolved': series_source, 'Lahner2024-fMRI-timeresolved-motion': motion_source}

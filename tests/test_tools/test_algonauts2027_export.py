"""The All-Stars submission exporter (``tools/algonauts2027_export.py``) on synthetic files only.

No real template, media or fMRI: every recording, row count and value is made here.
"""
import importlib.util
import os
import random
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / 'tools' / 'algonauts2027_export.py'
_spec = importlib.util.spec_from_file_location('algonauts2027_export', TOOL)
export = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(export)

PARCELS = 1134
HEADER = 'recording_id\tsubject\tgame\tn_rows\n'
# (participant, level, repetition, rows): sub-01 has three videos, the others one each.
RECORDINGS = [('sub-01', 'w3l1', 0, 9), ('sub-01', 'w3l1', 1, 7), ('sub-01', 'w1l2', 0, 12),
              ('sub-02', 'w2l4', 0, 8), ('sub-03', 'w3l1', 0, 6), ('sub-05', 'w5l3', 0, 10),
              ('sub-06', 'w1l1', 0, 1)]


def _stem(participant, level, repetition, session=1, run=1):
    return (f'{participant}_ses-{session:03d}_task-mariostars_run-{run:02d}_level-{level}'
            f'_rep-{repetition:03d}_recording')


def _values(video, rows):
    """Distinct for each video, time point and parcel, and exact in float32 (below 2 ** 24)."""
    time = np.arange(rows, dtype=np.int64)[:, None]
    parcel = np.arange(PARCELS, dtype=np.int64)[None, :]
    return video * 2 ** 20 + time * 2 ** 11 + parcel


def _template_text(rows):
    return HEADER + ''.join(f'{stem}\t{participant}\tmariostars\t{count}\n'
                            for stem, participant, count in rows)


@pytest.fixture
def case(tmp_path):
    """A template in shuffled order, a folder of predictions in mixed dtypes, a new output path."""
    rows = [(_stem(participant, level, repetition), participant, count)
            for participant, level, repetition, count in RECORDINGS]
    order = list(range(len(rows)))
    random.Random(7).shuffle(order)
    template = tmp_path / 'submission_template.tsv'
    template.write_text(_template_text([rows[index] for index in order]))
    predictions = tmp_path / 'predictions'
    predictions.mkdir()
    (tmp_path / 'out').mkdir()
    expected = {}
    dtypes = [np.float64, np.float32, np.int32, np.int64]
    for video in reversed(order):
        stem, _, count = rows[video]
        values = _values(video, count)
        np.save(predictions / f'{stem}.npy', values.astype(dtypes[video % len(dtypes)]))
        expected[stem] = values.astype(np.float32)
    return {'template': template, 'predictions': predictions, 'output': tmp_path / 'out' / 'submission.zip',
            'expected': expected, 'rows': rows, 'tmp': tmp_path}


def _run(case, output=None):
    return export.main(['--template', str(case['template']), '--predictions', str(case['predictions']),
                        '--output', str(output or case['output'])])


def _fails(case, capsys, *words, output=None):
    assert _run(case, output) == 2
    message = capsys.readouterr().err
    for word in words:
        assert word in message
    target = output or case['output']
    assert not target.exists()
    assert not [path for path in target.parent.iterdir() if path.name.startswith('.algonauts2027-export-')]
    return message


def _read(archive):
    with zipfile.ZipFile(archive) as outer:
        assert outer.namelist() == ['predictions.npz']
        with outer.open('predictions.npz') as inner, np.load(inner, allow_pickle=False) as npz:
            return {key: npz[key] for key in npz.files}


def test_command_line_exports_every_value(case):
    completed = subprocess.run([sys.executable, str(TOOL), '--template', str(case['template']),
                                '--predictions', str(case['predictions']), '--output', str(case['output'])],
                               capture_output=True, text=True, timeout=300)
    assert completed.returncode == 0, completed.stderr
    assert 'sub-01\t3 recordings\t28 rows' in completed.stdout
    assert 'sub-06\t1 recordings\t1 rows' in completed.stdout
    assert 'total\t7 recordings\t53 rows' in completed.stdout
    arrays = _read(case['output'])
    assert set(arrays) == set(case['expected'])
    for stem, expected in case['expected'].items():
        array = arrays[stem]
        assert array.dtype == np.float32 and array.shape == expected.shape
        np.testing.assert_array_equal(array[:6], expected[:6])
        np.testing.assert_array_equal(array[-1], expected[-1])
        np.testing.assert_array_equal(array, expected)
    assert len({float(array[0, 0]) for array in arrays.values()}) == len(arrays)


def test_command_line_help_states_usage():
    completed = subprocess.run([sys.executable, str(TOOL), '--help'], capture_output=True, text=True, timeout=60)
    assert completed.returncode == 0
    assert '--template' in completed.stdout and '--predictions' in completed.stdout


def test_command_line_failure_exits_two(case):
    os.remove(next(case['predictions'].iterdir()))
    completed = subprocess.run([sys.executable, str(TOOL), '--template', str(case['template']),
                                '--predictions', str(case['predictions']), '--output', str(case['output'])],
                               capture_output=True, text=True, timeout=300)
    assert completed.returncode == 2
    assert 'missing prediction' in completed.stderr
    assert not case['output'].exists()


@pytest.mark.parametrize('text, words', [
    ('recording_id\tsubject\tgame\n', ['header']),
    ('recording_id\tsubject\tgame\tn_rows\textra\n', ['header']),
    (HEADER, ['no recordings']),
])
def test_rejects_malformed_header(case, capsys, text, words):
    case['template'].write_text(text)
    _fails(case, capsys, *words)


def _edit_template(case, change):
    lines = case['template'].read_text().splitlines(keepends=True)
    lines = change(lines)
    case['template'].write_text(''.join(lines))


@pytest.mark.parametrize('change, words', [
    (lambda lines: lines + [lines[1]], ['duplicate recording_id']),
    (lambda lines: lines + [lines[1].upper()], ['differ only in case']),
    (lambda lines: lines[:1] + [lines[1].replace('\tmariostars\t', '\tmariostars\textra\t')] + lines[2:],
     ['4 fields']),
    (lambda lines: lines[:1] + [lines[1].rsplit('\t', 1)[0] + '\t0\n'] + lines[2:], ['n_rows']),
    (lambda lines: lines[:1] + [lines[1].rsplit('\t', 1)[0] + '\t-3\n'] + lines[2:], ['n_rows']),
    (lambda lines: lines[:1] + [lines[1].rsplit('\t', 1)[0] + '\t2.5\n'] + lines[2:], ['n_rows']),
    (lambda lines: lines[:1] + [lines[1].replace('\tmariostars\t', '\tmariobros\t')] + lines[2:], ['game']),
    (lambda lines: lines[:1] + [lines[1].replace('task-mariostars', 'task-mariobros', 1)] + lines[2:],
     ['game']),
    (lambda lines: lines[:1] + ['../sub-01_task-mariostars_x\tsub-01\tmariostars\t3\n'] + lines[1:],
     ['unsafe recording_id']),
    (lambda lines: lines[:1] + ['sub-01/task-mariostars\tsub-01\tmariostars\t3\n'] + lines[1:],
     ['unsafe recording_id']),
    (lambda lines: [line for line in lines if not line.startswith('sub-05')], ['missing participant', 'sub-05']),
    (lambda lines: lines + ['sub-04_ses-001_task-mariostars_recording\tsub-04\tmariostars\t3\n'],
     ['unknown participant', 'sub-04']),
])
def test_rejects_invalid_template_rows(case, capsys, change, words):
    _edit_template(case, change)
    _fails(case, capsys, *words)


def test_rejects_participant_that_differs_from_recording_id(case, capsys):
    stem = case['rows'][3][0]
    _edit_template(case, lambda lines: [line.replace(f'{stem}\tsub-02', f'{stem}\tsub-03') for line in lines])
    _fails(case, capsys, 'subject', stem)


@pytest.mark.parametrize('rename', [lambda stem: stem + '.mp4', lambda stem: stem[:-len('_recording')]],
                         ids=['mp4-added', 'recording-dropped'])
def test_rejects_recording_id_without_recording_suffix(case, capsys, rename):
    stem = case['rows'][3][0]
    wrong = rename(stem)
    _edit_template(case, lambda lines: [line.replace(f'{stem}\t', f'{wrong}\t') for line in lines])
    (case['predictions'] / f'{stem}.npy').rename(case['predictions'] / f'{wrong}.npy')
    _fails(case, capsys, wrong, '_recording')


def _replace(case, index, array, raw=False):
    path = case['predictions'] / f'{case["rows"][index][0]}.npy'
    if raw:
        path.write_bytes(array)
    else:
        np.save(path, array, allow_pickle=True)
    return case['rows'][index][0]


@pytest.mark.parametrize('make, words', [
    (lambda rows: np.zeros((rows, PARCELS - 1)), ['shape', '1133']),
    (lambda rows: np.zeros((rows + 1, PARCELS)), ['shape']),
    (lambda rows: np.zeros((rows - 1, PARCELS)), ['shape']),
    (lambda rows: np.zeros(rows * PARCELS), ['shape']),
    (lambda rows: np.full((rows, PARCELS), 1e39), ['float32']),
    (lambda rows: np.zeros((rows, PARCELS), dtype=np.complex64), ['complex64']),
    (lambda rows: np.zeros((rows, PARCELS), dtype=bool), ['bool']),
    (lambda rows: np.zeros((rows, PARCELS)).astype(object), ['cannot read']),
    (lambda rows: np.where(np.eye(rows, PARCELS) > 0, np.nan, 0.0), ['finite']),
    (lambda rows: np.where(np.eye(rows, PARCELS) > 0, -np.inf, 0.0), ['finite']),
])
def test_rejects_invalid_arrays(case, capsys, make, words):
    stem = _replace(case, 0, make(case['rows'][0][2]))
    _fails(case, capsys, stem, *words)


def test_rejects_files_that_are_not_npy(case, capsys):
    stem = _replace(case, 2, b'\x80\x04\x95 not a numpy file', raw=True)
    _fails(case, capsys, stem, 'cannot read')


def test_command_line_rejects_malformed_zip_under_npy_name(case):
    stem = _replace(case, 3, b'PK\x03\x04', raw=True)
    completed = subprocess.run([sys.executable, str(TOOL), '--template', str(case['template']),
                                '--predictions', str(case['predictions']), '--output', str(case['output'])],
                               capture_output=True, text=True, timeout=300)
    assert completed.returncode == 2
    assert stem in completed.stderr and 'cannot read' in completed.stderr
    assert 'Traceback' not in completed.stderr
    assert not case['output'].exists()
    assert not [path for path in case['output'].parent.iterdir() if path.name.startswith('.algonauts2027-export-')]


def test_rejects_npz_under_npy_name(case, capsys):
    path = case['predictions'] / f'{case["rows"][1][0]}.npy'
    with open(path, 'wb') as handle:
        np.savez(handle, a=np.zeros((7, PARCELS)))
    _fails(case, capsys, case['rows'][1][0], 'not one array')


def test_rejects_missing_and_extra_files(case, capsys):
    stem = case['rows'][4][0]
    os.remove(case['predictions'] / f'{stem}.npy')
    (case['predictions'] / 'notes.txt').write_text('x')
    message = _fails(case, capsys, 'missing prediction', stem, 'notes.txt')
    assert 'extra' in message


def test_rejects_symbolic_link(case, capsys):
    stem = case['rows'][5][0]
    path = case['predictions'] / f'{stem}.npy'
    target = case['tmp'] / 'elsewhere.npy'
    path.rename(target)
    path.symlink_to(target)
    _fails(case, capsys, stem, 'regular file')


def test_preserves_existing_output(case, capsys):
    case['output'].write_bytes(b'owner file')
    assert _run(case) == 2
    assert 'exists' in capsys.readouterr().err
    assert case['output'].read_bytes() == b'owner file'


def test_rejects_output_inside_predictions(case, capsys):
    _fails(case, capsys, 'outside', output=case['predictions'] / 'submission.zip')


def test_failed_check_leaves_no_output(case, capsys, monkeypatch):

    def broken(*arguments):
        raise export.ExportError('archive check failed: simulated')
    monkeypatch.setattr(export, 'verify_archive', broken)
    _fails(case, capsys, 'simulated')


def _archive(path, members, arrays):
    """An outer ZIP with ``members``; ``predictions.npz`` among them holds ``arrays``."""
    npz = path.with_suffix('.npz')
    np.savez(npz, **arrays)
    with zipfile.ZipFile(path, 'w') as outer:
        for member in members:
            if member == 'predictions.npz':
                outer.write(npz, member)
            else:
                outer.writestr(member, b'x')
    return path


@pytest.fixture
def recordings(case):
    return export.read_template(case['template'])


def test_verify_accepts_correct_archive(case, recordings):
    archive = _archive(case['tmp'] / 'good.zip', ['predictions.npz'], case['expected'])
    export.verify_archive(archive, recordings, case['predictions'])


@pytest.mark.parametrize('members, change, words', [
    ([], None, ['predictions.npz']),
    (['predictions.npz', 'readme.txt'], None, ['readme.txt']),
    (['sub/predictions.npz'], None, ['predictions.npz']),
    (['predictions.npz'], lambda arrays: arrays.pop(next(iter(arrays))), ['missing']),
    (['predictions.npz'], lambda arrays: arrays.update(extra=np.zeros((1, PARCELS), np.float32)), ['extra']),
    (['predictions.npz'], lambda arrays: arrays.update({key: value.astype(np.float64)
                                                         for key, value in arrays.items()}), ['dtype']),
    (['predictions.npz'], lambda arrays: arrays.update({key: value[:-1] for key, value in arrays.items()}),
     ['shape']),
    (['predictions.npz'], lambda arrays: arrays.update({key: value + 1 for key, value in arrays.items()}),
     ['values']),
])
def test_verify_rejects_wrong_archive(case, recordings, members, change, words):
    arrays = dict(case['expected'])
    if change:
        change(arrays)
    archive = case['tmp'] / 'bad.zip'
    if members == ['sub/predictions.npz']:
        np.savez(case['tmp'] / 'inner.npz', **arrays)
        with zipfile.ZipFile(archive, 'w') as outer:
            outer.write(case['tmp'] / 'inner.npz', 'sub/predictions.npz')
    else:
        _archive(archive, members, arrays)
    with pytest.raises(export.ExportError) as error:
        export.verify_archive(archive, recordings, case['predictions'])
    for word in words:
        assert word in str(error.value)

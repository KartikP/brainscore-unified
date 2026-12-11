"""A stand-in for NodeKit's worker at the child-process boundary: a small worker that speaks the worker's
protocol without nkl (one question; an arrow key answers it), nkl's Chrome download as an empty file, and a
bundle folder. No clone, no nkl, no browser."""
import json
import sys
from pathlib import Path

import pytest

import brainscore.harnesses.nodekit as nodekit

STAND_IN = '''
import base64, json, os, sys
read_fd, write_fd = (int(fd) for fd in os.environ['BRAINSCORE_CHILD_FDS'].split(','))
commands, messages = os.fdopen(read_fd, 'rb'), os.fdopen(write_fd, 'wb')
width, height = int(sys.argv[3]), int(sys.argv[4])
answer, t, left, settings, log = None, 0.0, False, None, []
def send(message):
    messages.write((json.dumps(message) + '\\n').encode()); messages.flush()
KEYS = ['ArrowLeft', 'ArrowRight', 'Space', 'Enter', 'KeyA', 'KeyB', 'KeyC']
def screen(facts=None, start=None, file=None):
    ended = answer is not None or left
    reply = {'t_ms': t, 'ended': ended, 'body': {'pointer': [0.0, 0.0], 'pointer_down': False,
             'pointer_connected': True, 'keys_down': []}, 'extent': [width, height],
             'acts_per_step': 20}
    if not ended:
        reply['picture'] = {'data': base64.b64encode(bytes([128]) * (width * height * 3)).decode(),
                            'shape': [height, width, 3], 'at_ms': t}
    if file:
        times = [k * 1000 / 60 for k in range(1, 100000) if start < k * 1000 / 60 < t]
        open(file, 'wb').write(bytes([64]) * (len(times) * 512 * 384 * 3))
        reply['frames'] = {'file': file, 'shape': [len(times), 384, 512, 3], 'at_ms': times, 'not_sent': 0}
    if facts is not None:
        reply['facts'] = facts
    return reply
while line := commands.readline():
    command = json.loads(line)
    if 'reset' in command:
        answer, t, left, settings = None, 0.0, False, command['reset']
        send({'done': screen({'keys': KEYS, 'press_ms': 1.0, 'looks': 4,
                              'strokes': [[0.05, 120.0], [0.2, 240.0], [0.8, 480.0]],
                              'network_ms': 500.0 if settings['pacing'][0] == 'Realtime' else None})})
    elif 'step' in command:
        step, start = command['step'], t
        log.append(step)
        t += step['seconds'] * 1000 if settings['pacing'][0] == 'Realtime' else 0.0
        unknown = [a['key'] for a in step['acts'] if a['act'] in ('press', 'release') and a['key'] not in KEYS]
        for act in [] if unknown else step['acts']:
            t += act.get('ms', 1.0)
            if act['act'] == 'press' and act['key'] in ('ArrowLeft', 'ArrowRight'):
                answer = act['key']
        done = screen(start=start, file=step.get('frames'))
        if unknown:
            done['refused'] = (f'a press act names {unknown[0]!r}, which is not a key of this task: '
                               'the task rules list its keys')
        send({'done': done})
    elif 'leave' in command:
        left = True
        send({'done': True})
    elif 'trace' in command:
        open(command['trace'], 'w').write(json.dumps([[0, 0, 'TraceStart', {}]] + [[1, 0, 'Step', s] for s in log]))
        send({'done': command['trace']})
    else:
        send({'done': [{'response': answer, 'program': sys.argv[1]}] if answer else None})
'''


def program(folder: Path, imports=("keyboard.inputs",)) -> Path:
    folder.mkdir(parents=True)
    (folder / 'program.json').write_text(json.dumps({'program': {'format': 'nkl-ir/8', 'imports': imports},
                                                     'arguments': [], 'sidecar': {}}))
    return folder


# nkl's Chrome download, which the harness asks for on Linux before the worker starts: an empty file here.
STAND_IN_CHROME = '''
import os, pathlib
def fetch_chrome():
    chrome = pathlib.Path(os.environ['HOME']) / 'chrome' / 'chrome'
    chrome.parent.mkdir(parents=True, exist_ok=True)
    chrome.touch()
    return chrome
'''


@pytest.fixture
def stand_in(tmp_path, monkeypatch):
    """nkl's folder with a virtual environment of this Python as its environment (it holds only the stand-in
    of nkl's Chrome download), and the stand-in worker."""
    folder = tmp_path / 'environments' / 'nodekit' / 'ready'
    (folder / 'env' / 'bin').mkdir(parents=True)
    (folder / 'env' / 'bin' / 'python').symlink_to(sys.executable)
    (folder / 'env' / 'pyvenv.cfg').write_text(f'home = {Path(sys.executable).parent}\n')
    chrome = (folder / 'env' / 'lib' / f'python{sys.version_info[0]}.{sys.version_info[1]}' / 'site-packages' / 'nkl'
              / '_core' / 'server' / 'chrome.py')
    chrome.parent.mkdir(parents=True)
    chrome.write_text(STAND_IN_CHROME)
    worker = tmp_path / 'stand_in_worker.py'
    worker.write_text(STAND_IN)
    monkeypatch.setattr(nodekit, 'library', lambda: None)
    monkeypatch.setattr(nodekit, 'ready_folder', lambda library, identifier, given=None: folder)
    monkeypatch.setattr(nodekit, '_WORKER', worker)
    return tmp_path

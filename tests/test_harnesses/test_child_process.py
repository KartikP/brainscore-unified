"""CogGym's evaluator runs in a child process; each model call comes back to the parent.

Supplemental tests of the process helper itself (its protocol, deadlines and errors). The
guarantees a user depends on are tested through the public loaders in ``test_coggym*.py``.

A real child process, started with this interpreter, runs the CogGym worker on a stand-in
evaluator package in a temporary folder. No install, no network, no clone.
"""
from pathlib import Path
import sys
import time

import pytest

from brainscore.harnesses import _child_process
from brainscore.harnesses._child_process import ChildFailed, ChildProcess

from tests.coggym_stand_in import EXPERIMENT, write_checkout

pytestmark = pytest.mark.unit

WORKER = Path(_child_process.__file__).with_name('coggym') / '_worker.py'


def _worker(checkout, log_directory, idle_timeout_s=20.0):
    return ChildProcess([sys.executable, WORKER, checkout], log_directory=log_directory,
                        idle_timeout_s=idle_timeout_s)


def test_each_model_call_comes_back_to_the_parent_and_its_reply_reaches_the_evaluator(tmp_path):
    # The evaluator keeps the failure's type and how many runs this process has made.
    checkout = write_checkout(tmp_path / 'coggym', cli='''
def _run_experiment(experiment, selected, provider, model, temperature, max_tokens):
    RUNS.append(model)
    results = []
    for trial in selected:
        try:
            raw = provider.complete_with_metadata(*build_messages(trial, experiment), model,
                                                  temperature, max_tokens)
            results.append({'trial_id': trial.id, 'response': raw['text'], 'run': len(RUNS)})
        except Exception as error:
            results.append({'trial_id': trial.id, 'error': str(error), 'error_type': type(error).__name__})
    return results
''')
    calls = []

    def answer(call):
        calls.append(call)
        if call['messages'][0]['content'] == 'trial-1':
            return {'error': ['ValueError', 'the subject could not answer']}
        return {'reply': {'text': f"answer to {call['messages'][0]['content']}",
                          'reasoning': None, 'token_usage': None}}

    with _worker(checkout, tmp_path / 'log') as child:
        prepared = child.ask({'do': 'prepare', 'experiment': EXPERIMENT, 'trial_ids': None})
        first = child.ask({'do': 'run', 'model': 'm', 'temperature': 1.0, 'max_tokens': 7}, answer)
        second = child.ask({'do': 'run', 'model': 'm', 'temperature': 1.0, 'max_tokens': 7}, answer)
    assert [trial['id'] for trial in prepared['trials']] == prepared['canonical']
    assert prepared['trials'][0]['messages'] == [{'role': 'user', 'content': 'trial-0'}]
    # The call carries CogGym's arguments; the reply's text and a failure's type and message
    # reach the evaluator's trial record.
    expected = {'system': 'system', 'messages': [{'role': 'user', 'content': 'trial-0'}],
                'model': 'm', 'temperature': 1.0, 'max_tokens': 7}
    assert {key: calls[0][key] for key in expected} == expected
    # The call names the trial it answers.
    assert calls[0]['trial_id'] == 'trial-0'
    by_trial = {result['trial_id']: result for result in first['results']}
    assert by_trial['trial-0']['response'] == 'answer to trial-0'
    assert (by_trial['trial-1']['error_type'], by_trial['trial-1']['error']) == (
        'ValueError', 'the subject could not answer')
    assert first['summary']['n_trials'] == len(first['results'])
    # One process serves both repetitions: the evaluator's module state goes on.
    assert {result['run'] for result in second['results'] if 'run' in result} == {2}
    assert child.process.poll() is not None


def test_a_child_that_fails_a_command_reports_its_error_and_stays_usable(tmp_path):
    checkout = write_checkout(tmp_path / 'coggym', analyze='''
def analyze(paths, eml, manifest, min_items=5):
    raise OverflowError('the reference scorer overflowed')
''')
    with _worker(checkout, tmp_path / 'log') as child:
        child.ask({'do': 'prepare', 'experiment': EXPERIMENT, 'trial_ids': None})
        with pytest.raises(ChildFailed) as failed:
            child.ask({'do': 'analyze', 'paths': []})
        assert failed.value.error_type == 'OverflowError'
        assert 'overflowed' in str(failed.value)
        assert child.ask({'do': 'prepare', 'experiment': EXPERIMENT, 'trial_ids': ['trial-2']})['trials'][0]['id'] == 'trial-2'


def test_a_worker_that_cannot_start_reports_its_error(tmp_path):
    with pytest.raises(ChildFailed) as failed:
        with _worker(tmp_path / 'no-checkout', tmp_path / 'log') as child:
            child.ask({'do': 'prepare', 'experiment': EXPERIMENT, 'trial_ids': None})
    assert failed.value.error_type == 'FileNotFoundError'
    assert child.process.poll() is not None


@pytest.mark.parametrize('order', ['exits after the command', 'exits before the command'])
def test_a_child_that_exits_gives_a_clear_error_with_its_log(tmp_path, order):
    """Both orders of events: the parent reads the end of the pipe, or its write finds the pipe closed."""
    reads = order == 'exits after the command'
    body = ('os.read(int(os.environ["BRAINSCORE_CHILD_FDS"].split(",")[0]), 1 << 16)\n' if reads else '') + \
        'sys.stderr.write("a fixture failure\\n"); sys.exit(3)\n'
    with pytest.raises(ChildFailed) as failed:
        with _stand_in(tmp_path, body) as child:
            if not reads:
                assert child._exited_unreaped(5.0)      # the child is gone before the parent writes
            child.ask({'do': 'prepare'})
    assert 'the child exited' in str(failed.value) and 'a fixture failure' in str(failed.value)
    assert child.process.poll() is not None


def test_a_silent_child_is_killed_and_reaped(tmp_path):
    checkout = write_checkout(tmp_path / 'coggym', cli='''
def build_messages(trial, experiment):
    import time
    time.sleep(60)
''')
    started = time.monotonic()
    with pytest.raises(ChildFailed, match='said nothing'):
        with _worker(checkout, tmp_path / 'log', idle_timeout_s=1.0) as child:
            child.ask({'do': 'prepare', 'experiment': EXPERIMENT, 'trial_ids': None})
    assert time.monotonic() - started < 10
    assert child.process.poll() is not None


def _stand_in(tmp_path, body):
    script = tmp_path / 'child.py'
    script.write_text('import os, sys, time\n' + body)
    return ChildProcess([sys.executable, script], log_directory=tmp_path / 'log', idle_timeout_s=0.5)


def test_a_child_that_reads_nothing_is_killed_at_the_deadline(tmp_path):
    started = time.monotonic()
    with pytest.raises(ChildFailed, match='read nothing'):
        with _stand_in(tmp_path, 'time.sleep(60)\n') as child:
            child.ask({'do': 'prepare', 'payload': 'x' * (4 * 1024 * 1024)})
    assert time.monotonic() - started < 10 and child.process.poll() is not None


def test_a_child_that_writes_a_line_slowly_is_killed_at_the_deadline(tmp_path):
    started = time.monotonic()
    body = ('out = os.fdopen(int(os.environ["BRAINSCORE_CHILD_FDS"].split(",")[1]), "wb", 0)\n'
            'while True:\n    out.write(b"x")\n    time.sleep(0.05)\n')
    with pytest.raises(ChildFailed, match='nothing complete'):
        with _stand_in(tmp_path, body) as child:
            child.ask({'do': 'prepare'})
    assert time.monotonic() - started < 10 and child.process.poll() is not None


def test_a_complete_line_longer_than_the_limit_is_refused(tmp_path, monkeypatch):
    """The limit counts the whole frame, its newline included, before the line is read."""
    monkeypatch.setattr(_child_process, 'MAX_LINE_BYTES', 16)
    body = ('out = os.fdopen(int(os.environ["BRAINSCORE_CHILD_FDS"].split(",")[1]), "wb", 0)\n'
            'out.write(b\'{"done": "123456789"}\\n\')\ntime.sleep(60)\n')
    with pytest.raises(ChildFailed, match='longer than'):
        with _stand_in(tmp_path, body) as child:
            child.ask({'do': 'x'})
    assert child.process.poll() is not None


@pytest.mark.parametrize('body, error', [('sys.exit(0)\n', None),
                                         ('sys.exit(4)\n', 'CalledProcessError')],
                         ids=['clean exit', 'nonzero exit'])
def test_wait_returns_on_a_clean_exit_and_raises_on_a_nonzero_exit(tmp_path, body, error):
    import subprocess
    with _stand_in(tmp_path, body) as child:
        if error is None:
            assert child.wait(5.0) == 0
        else:
            with pytest.raises(subprocess.CalledProcessError):
                child.wait(5.0)
    assert child.process.poll() is not None


def test_wait_past_its_deadline_kills_the_child_and_its_descendants(tmp_path):
    """A child that started its own child (a decoder, a pip run) loses both at the deadline."""
    import os
    import signal
    import subprocess
    import psutil
    pid_file = tmp_path / 'descendant.pid'
    body = (f'import subprocess\nfrom pathlib import Path\n'
            f'child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])\n'
            f'Path({str(pid_file)!r}).write_text(str(child.pid))\ntime.sleep(30)\n')
    started = time.monotonic()
    try:
        with pytest.raises(subprocess.TimeoutExpired):
            with _stand_in(tmp_path, body) as child:
                while not pid_file.exists() and time.monotonic() - started < 10:
                    time.sleep(0.05)
                child.wait(0.5)
        assert time.monotonic() - started < 10 and child.process.poll() is not None
        descendant = int(pid_file.read_text())
        deadline = time.monotonic() + 5.0
        while True:
            try:
                status = psutil.Process(descendant).status()
            except psutil.NoSuchProcess:
                status = 'gone'
            if status in ('gone', psutil.STATUS_ZOMBIE) or time.monotonic() > deadline:
                break
            time.sleep(0.05)
        assert status in ('gone', psutil.STATUS_ZOMBIE)
    finally:
        if pid_file.exists():
            try:
                os.kill(int(pid_file.read_text()), signal.SIGKILL)
            except ProcessLookupError:
                pass

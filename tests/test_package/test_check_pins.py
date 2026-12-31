"""The pin check must fail when required pin sites disagree."""

import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest


SCRIPT = Path(__file__).resolve().parents[2] / 'install' / 'check_pins.py'
CORE = 'a' * 40
UNIFIED = 'b' * 40


@pytest.fixture
def pins(monkeypatch):
    spec = importlib.util.spec_from_file_location('check_pins', SCRIPT)
    module = importlib.util.module_from_spec(spec)
    # Dataclasses resolve their module through sys.modules.
    monkeypatch.setitem(sys.modules, 'check_pins', module)
    spec.loader.exec_module(module)
    monkeypatch.delenv('GITHUB_STEP_SUMMARY', raising=False)
    monkeypatch.setattr(module, 'github_file', lambda repository, ref, path: None)
    return module


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def _commit(checkout: Path, message: str) -> str:
    """Commit everything in ``checkout`` (made a repository on first use); return the commit."""
    git = ['git', '-C', str(checkout), '-c', 'user.name=test', '-c', 'user.email=test@example.org']
    if not (checkout / '.git').exists():
        subprocess.run([*git, 'init', '-q'], check=True)
    subprocess.run([*git, 'add', '-A'], check=True)
    subprocess.run([*git, 'commit', '-q', '-m', message], check=True)
    return subprocess.run([*git, 'rev-parse', 'HEAD'], check=True, capture_output=True,
                          text=True).stdout.strip()


def _repositories(root: Path, *, vision_core: str = CORE) -> Path:
    for name, core in (('vision', vision_core), ('language', CORE)):
        _write(root / name / 'requirements-v2.txt',
               f'brainscore-core @ git+https://github.com/brain-score/core.git@{core}\n')
    peers = {name: _commit(root / name, 'code and pins') for name in ('vision', 'language')}
    _write(root / 'unified/install/peer-revisions.json', json.dumps({'core': CORE, **peers}))
    return root


def _run(module, root: Path, infrastructure: str = 'skip') -> int:
    arguments = []
    for name in ('core', 'vision', 'language', 'unified'):
        arguments += [f'--{name}', str(root / name)]
    return module.main([*arguments, '--infrastructure', infrastructure])


def test_agreeing_pins_pass(pins, tmp_path, capsys):
    assert _run(pins, _repositories(tmp_path)) == 0
    assert 'PASS' in capsys.readouterr().out


def test_core_pin_disagreement_fails_with_a_table(pins, tmp_path, capsys):
    assert _run(pins, _repositories(tmp_path, vision_core='e' * 40)) == 1
    out = capsys.readouterr().out
    assert 'vision requirements-v2.txt' in out and 'MISMATCH' in out


def test_warning_sites_do_not_fail(pins, tmp_path, capsys, monkeypatch):
    """No required site pins unified, so the two Jenkins scripts are compared with each other."""
    scripts = {'ci/vision/run_tests.sh': f'unified_revision={UNIFIED}\n',
               'ci/language/run_tests.sh': f'unified_revision={"9" * 40}\n'}
    monkeypatch.setattr(pins, 'github_file', lambda repository, ref, path: scripts.get(path))
    assert _run(pins, _repositories(tmp_path), infrastructure='main') == 0
    lines = capsys.readouterr().out.splitlines()
    for path in scripts:
        assert any(path in line and 'warning: mismatch' in line for line in lines)


@pytest.mark.parametrize('values, statuses', [
    (['b' * 40, '9' * 40], ['warning: mismatch'] * 2),
    (['b' * 40, 'b' * 40, '9' * 40], ['warning: mismatch'] * 3),
    (['b' * 40, 'b' * 40], ['ok'] * 2),
    (['b' * 40, 'main'], ['ok', 'warning: invalid']),
])
def test_optional_sites_are_compared_without_a_required_site(pins, values, statuses):
    rows = [pins.Row('unified', f'site {number}', value, required=False) for number, value in enumerate(values)]
    assert pins.judge(rows)
    assert [row.status for row in rows] == statuses


def test_peer_manifest_must_name_the_code_of_the_peer_source(pins, tmp_path, capsys):
    """A later commit with another core pin line or CI keeps the named commit's code; a code change does not."""
    root = _repositories(tmp_path)
    _write(root / 'vision/.github/workflows/tests.yml', 'name: tests\n')
    with (root / 'vision/requirements-v2.txt').open('a') as requirements:
        requirements.write('# the core pin\n')
    _commit(root / 'vision', 'change CI and the pin file')
    assert _run(pins, root) == 0
    _write(root / 'vision/brainscore_vision/model.py', 'changed = True\n')
    _commit(root / 'vision', 'change code')
    assert _run(pins, root) == 1
    out = capsys.readouterr().out
    assert 'vision source' in out and 'MISMATCH' in out


def test_ci_reads_one_peer_branch_whatever_the_unified_branch_is(pins, tmp_path):
    """The peers have no branch with the name of a long unified branch."""
    import yaml
    for name in ('core', 'vision', 'language'):
        assert pins.source(name, None, tmp_path).ref == 'unified-model-interface-v2'
    workflows = SCRIPT.parents[1] / '.github' / 'workflows'
    offline = (workflows / 'offline-tests.yml').read_text()
    assert yaml.safe_load(offline)['env']['PEER_BRANCH'] == pins.DEFAULT_BRANCH
    for text in (offline, (workflows / 'pin-agreement.yml').read_text()):
        assert 'github.ref_name' not in text and 'github.base_ref' not in text


def test_abbreviated_sha_is_invalid(pins):
    rows = [pins.Row('core', 'one', CORE), pins.Row('core', 'two', CORE[:7])]
    assert not pins.judge(rows)
    assert [row.status for row in rows] == ['ok', 'INVALID']


def test_decorated_ref_does_not_match_its_prefix(pins, tmp_path, capsys):
    root = _repositories(tmp_path, vision_core=CORE + '-other')
    assert _run(pins, root) == 1
    assert 'INVALID' in capsys.readouterr().out


def test_comment_cannot_hide_an_active_requirement(pins, tmp_path, capsys):
    root = _repositories(tmp_path)
    _write(root / 'vision/requirements-v2.txt',
           f'# brainscore-core @ git+https://github.com/brain-score/core.git@{CORE}\n'
           'brainscore-core @ git+https://github.com/brain-score/core.git@main\n')
    assert _run(pins, root) == 1
    out = capsys.readouterr().out
    assert 'INVALID' in out and 'main' in out


def test_missing_required_site_fails(pins, tmp_path):
    root = _repositories(tmp_path)
    (root / 'vision/requirements-v2.txt').unlink()
    assert _run(pins, root) == 1


def test_github_read_sends_the_token(monkeypatch):
    spec = importlib.util.spec_from_file_location('check_pins', SCRIPT)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, 'check_pins', module)
    spec.loader.exec_module(module)
    monkeypatch.setenv('GH_TOKEN', 'secret')
    seen = {}

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b'text'

    def urlopen(request, timeout):
        seen['url'] = request.full_url
        seen['authorization'] = request.get_header('Authorization')
        return Response()

    monkeypatch.setattr(module, 'urlopen', urlopen)
    assert module.github_file('brain-score/core', 'v2', 'requirements-v2.txt') == 'text'
    assert seen['authorization'] == 'Bearer secret'
    assert seen['url'].endswith('/repos/brain-score/core/contents/requirements-v2.txt?ref=v2')


def _serve_trees(module, monkeypatch, trees: dict) -> None:
    """Serve ``git/trees/<ref>`` from ``trees``: ref -> {name: (type, sha)}."""
    def github_file(repository, ref, path, api=False):
        entries = trees.get(path.removeprefix('git/trees/'))
        if entries is None:
            return None
        return json.dumps({'tree': [{'path': name, 'type': kind, 'sha': sha}
                                    for name, (kind, sha) in entries.items()]})
    monkeypatch.setattr(module, 'github_file', github_file)


def test_squash_merged_source_with_equal_code_passes(pins, monkeypatch):
    """A squash merge has other history but the named commit's tree: no path differs."""
    trees = {'named': {'pkg': ('tree', 'P1'), 'README.md': ('blob', 'R1')},
             'branch': {'pkg': ('tree', 'P1'), 'README.md': ('blob', 'R1')}}
    _serve_trees(pins, monkeypatch, trees)
    source = pins.Source('vision', 'brain-score/vision', ref='branch')
    assert source.changed_since('named') == set()


def test_source_with_a_changed_file_names_the_file(pins, monkeypatch):
    trees = {'named': {'pkg': ('tree', 'P1'), 'README.md': ('blob', 'R1')},
             'branch': {'pkg': ('tree', 'P2'), 'README.md': ('blob', 'R1')},
             'P1': {'model.py': ('blob', 'M1'), 'data.py': ('blob', 'D1')},
             'P2': {'model.py': ('blob', 'M2'), 'data.py': ('blob', 'D1')}}
    _serve_trees(pins, monkeypatch, trees)
    source = pins.Source('vision', 'brain-score/vision', ref='branch')
    changed = source.changed_since('named')
    assert 'pkg/model.py' in changed and 'pkg/data.py' not in changed


def test_unreadable_tree_is_unknown(pins, monkeypatch):
    _serve_trees(pins, monkeypatch, {'branch': {}})
    assert pins.Source('vision', 'brain-score/vision', ref='branch').changed_since('named') is None

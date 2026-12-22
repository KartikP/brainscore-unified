"""``python -m brainscore.lint`` on made-up plugin folders: a clean model and benchmark give no finding, and each
fault of the faulty pair gives one line at the place a ``# expect: <rule>`` comment marks."""
import os
import re
import subprocess
import sys

import pytest

pytestmark = pytest.mark.unit

CLEAN = {
    'models/good/__init__.py': (
        'from brainscore import model_registry\n'
        'from .model import build\n'
        "model_registry['good'] = build\n"),
    'models/good/model.py': (
        'from brainscore import BrainScoreModel\n'
        'def build():\n'
        '    import torch\n'
        "    return BrainScoreModel(identifier='good', extractors={'vision': None}, region_layer_map={'IT': 'x'})\n"),
    'models/good/test.py': 'import torch\nfrom brainscore_core.metrics import Score\nScore(0.5)\n',   # tests are not read
    'benchmarks/good/__init__.py': (
        'from brainscore import benchmark_registry\n'
        'from .benchmark import Good\n'
        "benchmark_registry['good'] = Good\n"),
    'benchmarks/good/benchmark.py': (
        'from brainscore.benchmarks import benchmark_score\n'
        'from brainscore_core.metrics import Score\n'
        'class Good:\n'
        '    def __init__(self):\n'
        '        super().__init__(ceiling=Score(0.8))\n'                           # a measured value
        "    required_input_channels = ('vision:image',)\n"
        "    requested_output_channels = ('neural:IT',)\n"
        '    def __call__(self, subject):\n'
        '        return benchmark_score(self, raw=0.5, ceiling=None)\n'),
    'benchmarks/good/test.py': 'def test_it():\n    pass\n',
}
FAULTY = {
    'models/bad/__init__.py': (
        'from brainscore import model_registry  # expect: 11.4\n'                  # no test.py in the folder
        'from .model import build, NAMES\n'
        'for name in NAMES:\n'
        '    model_registry[name] = build  # expect: 11.4\n'),
    'models/bad/model.py': (
        'import torch  # expect: 11.4\n'
        'from brainscore.models._shared import _load_preprocess_images  # expect: G5\n'
        'from brainscore.harnesses.mario import play  # expect: 3.8\n'
        'from brainscore_core.contract import Subject\n'
        "NAMES = ('bad',)\n"
        'class Agent(Subject):\n'
        "    in_channels = ('vision',)  # expect: 3.7\n"
        '    def process(self, row):  # expect: 1.3\n'
        '        pass\n'
        'def build(module):\n'
        '    module.register_forward_hook(print)  # expect: R11\n'
        '    return Agent()\n'),
    'models/bad/notes.py': 'BIBTEX = """TODO: the citation"""  # expect: TODO\n# TODO the layers  # expect: TODO\n',
    'models/bad/extra.py': "from brainscore import model_registry\nmodel_registry['other'] = None  # expect: 11.4\n",
    'benchmarks/bad/__init__.py': (
        'from brainscore import benchmark_registry\n'
        'from .benchmark import Bad\n'
        "benchmark_registry['bad'] = Bad\n"),
    'benchmarks/bad/benchmark.py': (
        'import numpy as np\n'
        'from brainscore_core.metrics import Score\n'
        'class Bad:  # expect: 4.12\n'
        "    available_modalities = {'vision'}  # expect: 5.1\n"
        "    requested_output_channels = ('behavior:choice',)\n"
        '    @property\n'
        '    def ceiling(self):\n'
        '        return Score(1)  # expect: 5.13\n'
        '    def __init__(self):\n'
        '        super().__init__(ceiling=Score(1.0))  # expect: 5.13\n'
        '    def __call__(self, subject):\n'
        '        subject.reset()  # expect: 5.12\n'
        '        layers = subject.region_layer_map  # expect: 7.4\n'
        '        subject.process(None)  # expect: E3\n'
        '        x = subject._extractors  # expect: E3\n'
        "        if hasattr(subject, '_answer'):  # expect: 2.2\n"
        '            pass\n'
        '        c = np.sqrt(self.ceiling)  # expect: voxel unit\n'
        '        return Score(0.5)  # expect: R15\n'),
    'benchmarks/bad/test.py': 'def test_it():\n    pass\n',
}


def _write(root, files):
    for path, text in files.items():
        (root / 'brainscore' / path).parent.mkdir(parents=True, exist_ok=True)
        (root / 'brainscore' / path).write_text(text)


def _lint(root, *folders):
    environment = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    return subprocess.run([sys.executable, '-W', 'ignore', '-m', 'brainscore.lint',
                           *(f'brainscore/{folder}' for folder in folders)],
                          cwd=root, env=environment, capture_output=True, text=True, timeout=300)


def test_a_clean_plugin_gives_no_finding(tmp_path):
    _write(tmp_path, CLEAN)
    result = _lint(tmp_path, 'models/good', 'benchmarks/good')
    assert (result.returncode, result.stdout.strip()) == (0, 'no finding'), result.stdout + result.stderr


def test_each_fault_gives_one_line_with_its_rule_and_a_remedy(tmp_path):
    _write(tmp_path, {**CLEAN, **FAULTY})
    result = _lint(tmp_path, 'models/good', 'benchmarks/good', 'models/bad', 'benchmarks/bad')
    assert result.returncode == 1, result.stdout + result.stderr
    expected = sorted((f'brainscore/{path}', number, rule) for path, text in FAULTY.items()
                      for number, line in enumerate(text.splitlines(), 1)
                      for rule in re.findall(r'# expect: (.+)$', line))
    found = [re.match(r'(.+?):(\d+): (.+?): .+; .+$', line) for line in result.stdout.splitlines()]
    assert all(found), result.stdout
    assert sorted((match[1], int(match[2]), match[3]) for match in found) == expected, result.stdout


def test_the_rules_page_states_which_spellings_of_a_constant_ceiling_are_found(tmp_path):
    """The rows of ``found`` give finding 5.13; the page names the others as work for the review."""
    from pathlib import Path
    found = ['super().__init__(ceiling=Score(1))', 'super().__init__(ceiling=Score(1.0))']
    missed = ['c = Score(1.0); super().__init__(ceiling=c)', 'self.ceiling = Score(1.0)', 'super().__init__(Score(1.0))']
    lines = ['from brainscore_core.metrics import Score', 'class Good:', '    ceiling = Score(1.0)', '    def __init__(self):',
             *(f'        {line}' for line in found + missed), 'class Other:', '    def ceiling(self):',
             '        return Score(1.0)']
    _write(tmp_path, {**CLEAN, 'benchmarks/good/benchmark.py': '\n'.join(lines) + '\n'})
    result = _lint(tmp_path, 'benchmarks/good')
    assert [int(line) for line in re.findall(r'benchmark\.py:(\d+): 5\.13', result.stdout)] == [5, 6, 12], result.stdout
    page = (Path(__file__).parents[2] / 'docs/reference/rules.md').read_text(encoding='utf-8')
    row = next(line for line in page.splitlines() if line.startswith('| 5.13 |'))
    for spelling in ('`Score(1)` or `Score(1.0)`', '`ceiling=`', 'property `ceiling`', 'a variable',
                     '`self.ceiling = Score(1.0)`', 'a class attribute', 'a positional argument'):
        assert spelling in row


def test_a_folder_that_is_not_a_plugin_folder_is_refused(tmp_path):
    (tmp_path / 'brainscore' / 'helpers' / 'x').mkdir(parents=True)
    result = _lint(tmp_path, 'helpers/x')
    assert result.returncode == 2 and 'not a plugin folder' in result.stderr

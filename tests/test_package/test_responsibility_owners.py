"""Enforcement check E4: one definition site for each exclusive responsibility.

Guideline "one owner for each responsibility"; Architecture and Ownership Map,
sections 3, 3a and 6 (E4).

Reads (with ``ast``, never imported) the library code of core and unified, and
the UMI code of vision and language: the score entry point (``__init__.py``),
the adapters (``compat/``) and vision's ``benchmark_helpers/test_db_contract.py``.
Tests are not read. The rest of vision and language is Brain-Score 2.0 code
(the plugin folders and the library code such as ``model_helpers``): it is
permanent and owns nothing of the contract (Contract Rule 11.2), so it is not read.

The signal of each responsibility, and what it cannot detect, is written beside it in
``brainscore.validation.source_checks`` (``RESPONSIBILITIES``), the finder that
``python -m brainscore.lint`` also runs on a plugin folder.

Each finding is one (responsibility, file). ``ALLOWED`` holds the violations
of today with a reason; its target is empty. ``STATED_EXCEPTIONS`` holds the
second sites that a rule states as exceptions, each with the rule sentence.
Both may only shrink: an entry that is no longer found fails the test.
"""
import ast

import pytest

from brainscore.validation.source_checks import (REMEDIES, RESPONSIBILITIES, reads_cache_switch,
                                                 responsibility_findings)
from tests.architecture_support import compare, package_root, python_files

PACKAGES = {'core': 'brainscore_core', 'unified': 'brainscore',
            'vision': 'brainscore_vision', 'language': 'brainscore_language'}
# The UMI code of vision and language; the rest is Brain-Score 2.0 code (Contract Rule 11.2).
UMI_CODE = {'vision': ('__init__.py', 'compat/', 'benchmark_helpers/test_db_contract.py'),
            'language': ('__init__.py', 'compat/')}

# (responsibility, site): reason. Violations only; the target is empty.
ALLOWED = {}

_OBSERVER = ('Ownership Map R11: a user-attached observer (ActivationWindow, PerceptWindow) '
             'installs its own hooks on a network passed to it; it never runs in a score path')
_DOMAIN_REGISTRIES = ('Contract Rule 11.2: the registries of vision and language are '
                      'Brain-Score 2.0 code and permanent; unified loads from them as a fallback')
# (responsibility, site): the rule sentence that states the exception
STATED_EXCEPTIONS = {
    ('R11 hooks on a network', 'unified:activation_window.py'): _OBSERVER,
    ('R11 hooks on a network', 'unified:tools/percept_window.py'): _OBSERVER,
    ('R20 registry assignment', 'vision:__init__.py'): _DOMAIN_REGISTRIES,
    ('R20 registry assignment', 'language:__init__.py'): _DOMAIN_REGISTRIES,
    ('R20 registry assignment', 'unified:tools/_registry.py'):
        'Ownership Map R20: a tool is registered with register_tool(identifier, factory); '
        'a built-in tool is a lazy import path in _TOOLS, which a dict entry cannot hold',
}


def _library_files():
    for repo, package in PACKAGES.items():
        for path, source in python_files(package_root(package)):
            if repo in UMI_CODE and not path.startswith(UMI_CODE[repo]):
                continue
            yield f'{repo}:{path}', source


def violations(files):
    return set(responsibility_findings(files))


def test_each_exclusive_responsibility_has_one_definition_site():
    compare(violations(_library_files()), {**ALLOWED, **STATED_EXCEPTIONS},
            'second definition sites', REMEDIES)


def test_a_stated_exception_is_not_also_a_violation():
    assert not set(ALLOWED) & set(STATED_EXCEPTIONS)


def test_every_allowed_site_still_holds_its_signal():
    """An owner that loses its signal makes the check blind for that responsibility."""
    files = dict(_library_files())
    missing = [(name, site) for name, (signal, scope, allowed) in RESPONSIBILITIES.items()
               for site in allowed if site not in files or not signal(ast.parse(files[site]))]
    assert not missing, f'owner sites without their signal: {missing}'


def test_check_fails_on_a_new_violation():
    files = [('unified:tools/new_tool.py', 'from sklearn.linear_model import Ridge\n'),
             ('unified:benchmarks/new/benchmark.py', 'score = Score(0.5)\n'),
             ('core:new.py', 'class Mine(Session):\n    pass\n')]
    with pytest.raises(AssertionError, match='new second definition sites'):
        compare(violations(files), ALLOWED, 'second definition sites')
    with pytest.raises(AssertionError, match=r'R15 score construction: .*benchmark_score'):
        compare(violations(files), ALLOWED, 'second definition sites', REMEDIES)
    assert violations(files) == {('R14 encoding regression', 'unified:tools/new_tool.py'),
                                 ('R15 score construction', 'unified:benchmarks/new/benchmark.py'),
                                 ('R6 one Session class', 'core:new.py')}


_PATH = 'unified:benchmarks/lazy/benchmark.py'


@pytest.mark.parametrize('decorator', ['property', 'cached_property', 'functools.cached_property'])
def test_a_ceiling_measured_at_first_use_is_a_reference_and_another_score_is_not(decorator):
    lazy = f'class B:\n    @{decorator}\n    def ceiling(self):\n        return Score(self.rate)\n'
    assert not violations([(_PATH, lazy)])
    built = lazy + '    def __call__(self, s):\n        return Score(0.5)\n'
    assert violations([(_PATH, built)]) == {('R15 score construction', _PATH)}


@pytest.mark.parametrize('source', [
    'def ceiling():\n    return Score(0.5)\n',                                   # a free function
    'class B:\n    def ceiling(self):\n        return Score(0.5)\n',             # not a property
    ('class B:\n    @property\n    def ceiling(self):\n'
     '        def inner():\n            return Score(0.5)\n        return inner\n'),  # nested
])
def test_only_the_return_of_a_ceiling_property_is_a_reference(source):
    assert violations([(_PATH, source)]) == {('R15 score construction', _PATH)}


def test_check_fails_on_a_stale_entry():
    files = [('unified:tools/layer_mapping.py', 'import numpy\n')]
    with pytest.raises(AssertionError, match='no longer violate'):
        compare(violations(files), {('R14 encoding regression', 'unified:tools/layer_mapping.py'): 'x'},
                'second definition sites')


@pytest.mark.parametrize('name, source', [
    ('R1 channel matching', 'def channel_declared(a, b): ...'),
    ('R2 declaration validation', 'def check_compatibility(b, s): ...'),
    ('R4 N/A decision', 'na_score(benchmark, reason)'),
    ('R7 response validation', 'check_event(event, OUTPUT)'),
    ('R9 extractor choice', 'def extractor_keys(m, r): ...'),
    ('R11 hooks on a network', 'module.register_forward_hook(f)'),
    ('R12 intervention apply and undo', 'parameter.data.copy_(original)'),
    ('R14 encoding regression', 'import sklearn.linear_model\nfit = sklearn.linear_model.Ridge(1.0)'),
    ('R14 encoding regression', 'from sklearn.cross_decomposition import PLSRegression'),
    ('R15 score construction', 'score = Score(raw)'),
    ('R15 score construction', 'benchmark_score(b, raw=r, ceiling=c)\nextra = Score(0.1)'),
    ('R15 score construction', 'def f(ceiling):\n    return ceiling\ns = f(ceiling=Score(0.5))'),
    ('R15 score construction', 'super().__init__(ceiling=max(Score(0.5), c))'),
    ('R15 score construction', 'from brainscore_core.metrics import Score as S\ns = S(0.5)'),
    ('R15 score construction', 'import brainscore_core.metrics as m\ns = m.Score(0.5)'),
    ('R14 encoding regression', 'import sklearn.linear_model as lm\nr = lm.Ridge()'),
    ('R14 encoding regression', 'from sklearn import linear_model as lm\nr = lm.RidgeCV()'),
    ('R14 encoding regression', 'import sklearn\nr = sklearn.linear_model.Ridge()'),
    ('R14 encoding regression', 'from sklearn.linear_model import Ridge as R'),
    ('R14 encoding regression', 'from sklearn.linear_model import *'),
    ('R17 metadata stamp', 'stamp_score_metadata(score, b, s)'),
    ('R18 cache validity', "os.environ['RESULTCACHING_DISABLE'] = '1'"),
    ('R18 cache validity', "os.environ.pop('RESULTCACHING_DISABLE', None)"),
    ('R18 cache validity', "os.environ.get('RESULTCACHING_DISABLE')"),
    ('R18 cache validity', "os.getenv('RESULTCACHING_DISABLE', '0')"),
    ('R18 cache validity', "on = os.environ['RESULTCACHING_DISABLE'] == '1'"),
    ('R18 cache validity', "from os import getenv\non = getenv('RESULTCACHING_DISABLE')"),
    ('R18 cache validity', "off = 'RESULTCACHING_DISABLE' in os.environ"),
    ('R18 cache validity', 'from result_caching import is_enabled'),
    ('R18 cache validity', "import result_caching\non = result_caching.is_enabled('')"),
    ('R20 registry assignment', 'model_registry = {}'),
    ('R20 registry assignment', 'def register_widget(name, w): ...'),
])
def test_signal_catches(name, source):
    signal = RESPONSIBILITIES[name][0]
    assert signal(ast.parse(source))


@pytest.mark.parametrize('name, source', [
    ('R4 N/A decision', 'from brainscore_core.score_status import is_na'),
    ('R12 intervention apply and undo', 'result.data = cast'),
    ('R14 encoding regression', 'from sklearn.linear_model import LogisticRegression'),
    ('R14 encoding regression', 'import sklearn.linear_model\nc = sklearn.linear_model.LogisticRegression()'),
    ('R15 score construction', 'super().__init__(identifier=i, ceiling=Score(0.8))'),
    ('R15 score construction', 'super().__init__(ceiling=not_estimated() if c is None else Score(float(c)))'),
    ('R15 score construction', 'benchmark_score(b, raw=r, ceiling=Score(float(c)))'),
    ('R15 score construction', 'BenchmarkBase.__init__(self, identifier=i, ceiling=Score(c))'),
    ('R14 encoding regression', 'import sklearn.linear_model as lm\nc = lm.LogisticRegression()'),
    ('R18 cache validity', "env.update(RESULTCACHING_DISABLE='1')"),
    ('R18 cache validity', "env = {'RESULTCACHING_DISABLE': '1'}"),
    ('R20 registry assignment', "model_registry['x'] = build"),
    ('R20 registry assignment', 'class Hooks:\n    def register_hook(self): ...'),
])
def test_signal_allows(name, source):
    signal = RESPONSIBILITIES[name][0]
    assert not signal(ast.parse(source))


def test_a_metric_returns_its_raw_score_outside_the_r15_scope():
    """A registered metric returns its raw value as a Score (core Metric contract)."""
    assert not violations([('unified:metrics/new/metric.py', 'score = Score(median_r)\n')])
    assert violations([('unified:benchmarks/new/benchmark.py', 'score = Score(median_r)\n')])


def test_only_the_umi_code_of_vision_and_language_is_read():
    """Brain-Score 2.0 library code is permanent and owns nothing of the contract."""
    sites = {site for site, _ in _library_files()}
    assert {'vision:__init__.py', 'language:__init__.py'} <= sites
    assert any(site.startswith('vision:compat/') for site in sites)
    assert any(site.startswith('language:compat/') for site in sites)
    assert not any(site.startswith(('vision:model_helpers/', 'language:model_helpers/'))
                   for site in sites)



def test_no_library_module_of_vision_reads_the_store_switch():
    """The stores of vision ask ``store_enabled`` (R18). Its plugin folders (``models/``,
    ``benchmarks/``, ``data/``) are Brain-Score 2.0 plugins and are not read."""
    root = package_root('brainscore_vision')
    folders = [path.name for path in root.iterdir()
               if path.name not in ('models', 'benchmarks', 'data') and (path.is_dir() or path.suffix == '.py')]
    readers = [path for path, source in python_files(root, folders) if reads_cache_switch(ast.parse(source))]
    assert not readers, f'{readers}: {REMEDIES["R18 cache validity"]}'

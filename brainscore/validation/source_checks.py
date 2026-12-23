"""The source finders of the library and plugin checks: each reads code with ``ast`` and imports none of it.

Internal: the tests of the repository and ``python -m brainscore.lint`` call these same functions, so each
rule has one finder. A finder gives the line of what it finds: a signal returns the line of its first match
(true) or ``None``; a finder of several findings returns ``{finding: line}``. Standard library only.
"""
import ast
import functools
import re
from importlib.util import find_spec, resolve_name
from pathlib import Path

__all__ = [
    'package_root', 'plugin_test', 'python_files', 'imports', 'module_name', 'is_private',
    'RESPONSIBILITIES', 'REMEDIES', 'responsibility_findings', 'reads_cache_switch',
    'subject_use_findings', 'part_classes', 'discovery_findings', 'named_method_findings',
    'KINDS', 'is_test_module', 'private_reach', 'private_imports', 'harness_imports',
    'behavior_classes', 'subject_reset_calls', 'region_layer_map_reads', 'ceiling_square_roots',
    'HEAVY',
]

# The packages that a plugin registration must not load (the generic plugin tests refuse them at import).
HEAVY = ('torch', 'torchvision', 'timm', 'transformers', 'cv2', 'sklearn')


# ---- files and imports ----

def package_root(package):
    """Folder of a top-level package, found without importing it."""
    spec = find_spec(package)
    assert spec is not None and spec.submodule_search_locations, package
    return Path(list(spec.submodule_search_locations)[0])


def plugin_test(path):
    """A plugin's own test file (``benchmarks/<plugin>/test.py``, ``test_<topic>.py``; the same
    under ``models/``): a test that lives beside the plugin, not library code."""
    path = Path(path)
    return path.parent.parent.name in ('benchmarks', 'models') and (
        path.name == 'test.py' or path.name.startswith('test_'))


def python_files(root, folders=('',)):
    """(path relative to root, source) for every .py file below the folders, without plugin tests."""
    root = Path(root)
    for folder in folders:
        target = root / folder
        files = [target] if target.is_file() else [
            path for path in sorted(target.rglob('*.py')) if not plugin_test(path)]
        for path in files:
            yield path.relative_to(root).as_posix(), path.read_text(encoding='utf-8')


def imports(source, module_name):
    """(module, imported names) for each import; relative imports resolved.

    ``module_name`` is the dotted name of the file that holds ``source``
    (``brainscore.tools.leace``, ``brainscore.tools.__init__``), as given by
    ``module_name``.
    """
    tree = ast.parse(source) if isinstance(source, str) else source
    parts = module_name.split('.')
    package = parts[:-1]
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.extend((alias.name, []) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package[:len(package) - node.level + 1]
                module = '.'.join(base + ([node.module] if node.module else []))
            else:
                module = node.module or ''
            found.append((module, [alias.name for alias in node.names]))
    return found


def module_name(package, relative_path):
    """Dotted module name for a file path relative to a package folder."""
    name = relative_path[:-len('.py')].replace('/', '.')
    return f'{package}.{name}'


def is_private(name):
    return name.startswith('_') and not name.startswith('__')


def _line(nodes):
    """The line of the first node, or None."""
    return next((node.lineno for node in nodes), None)


# ---- E4: one definition site for each exclusive responsibility ----
#
# A static check sees names, not meaning. For each responsibility it checks one
# concrete signal, listed with what it cannot detect:
#
# R1 channel matching. Signal: a function named ``channel_declared`` is defined.
#     Cannot detect: channel names compared inline with ``==`` or ``in``.
# R2 declaration validation. Signal: a function named
#     ``check_channel_compatibility``, ``check_compatibility`` or
#     ``form_problem`` is defined. Cannot detect: the same rules checked under
#     another name (the early ``required_channels`` check of ``BrainScoreModel``
#     is such a check; it is an accepted exception).
# R4 the N/A decision. Signal: ``na_score`` is defined or called. Cannot detect:
#     an N/A score built without ``na_score``.
# R6 one ``Session`` class. Signal: a class lists a base named ``Session``.
#     Cannot detect: a class that copies the session behaviour without the base.
# R7 response validation. Signal: ``check_event`` (the catalog check of one
#     event) is called. Cannot detect: a payload checked by other code.
# R9 extractor choice for a region. Signal: a function named ``extractor_keys``
#     or ``region_extractor_keys`` is defined. Cannot detect: an extractor
#     picked inline from a mapping.
# R11 hooks on a network. Signal: a call of ``register_forward_hook``,
#     ``register_forward_pre_hook`` or ``register_full_backward_hook``. Owners:
#     the extractors (recording), ``model_helpers/intervention.py`` (interventions) and
#     ``TorchInstrumentation`` (experiment tools, House Style pattern 4). Cannot
#     detect: hooks installed through a third-party helper.
# R12 intervention apply and undo. Signal: an in-place write to a tensor's
#     ``.data`` (``.data.copy_``, ``.data.index_copy_``, ``.data.mul_``,
#     ``.data.add_``, ``.data.zero_``, ``.data.fill_``) in core or unified
#     outside the model plugins (weight initialisation of a null model is not an
#     intervention). Cannot detect: interventions made with hooks (R11 reports
#     those, for example the ``Ablate`` tool family) or with ``torch.no_grad``
#     assignments to parameters.
# R14 regression for encoding scores. Signal: a regression estimator of
#     ``sklearn.linear_model`` or ``sklearn.cross_decomposition`` (``REGRESSORS``)
#     is imported or named; a classifier (``LogisticRegression``) is not a
#     regression. Cannot detect: a regression written with numpy, or a fit
#     through a third package.
# R15 score construction. Signal: a call of ``Score(`` in unified
#     ``benchmarks`` or ``harnesses`` that is not part of a ``ceiling=``
#     argument. A metric returns its raw value as a ``Score`` by the core
#     ``Metric`` contract, and a ceiling handed to the base class or to
#     ``benchmark_score``, or returned by a benchmark's ``ceiling`` property
#     (a ceiling measured at first use), is a reference, not a score; neither
#     is score construction. Cannot detect: a score built by a legacy helper
#     (``explained_variance``, ``ceiling_normalize`` in the ``-unified``
#     MajajHong and Pereira pair) or by ``Score.__new__``.
# R17 score metadata stamp. Signal: ``stamp_score_metadata`` is defined or
#     called. Cannot detect: score attributes written directly.
# R18 activation cache validity. Signal: a write to the
#     ``RESULTCACHING_DISABLE`` variable of ``os.environ`` (not an environment
#     built for a child process), a read of it (``os.environ``, ``os.getenv``, or
#     ``is_enabled`` of ``result_caching``), or a definition of
#     ``extraction_fingerprint`` or ``weight_fingerprint_scope``. The one reader
#     is ``store_enabled``; a read is also looked for in the library code of
#     vision (not its plugin folders ``models/``, ``benchmarks/``, ``data/``).
#     Cannot detect: a cache key built under another name, or the variable name
#     built at run time.
# R20 registry assignment. Signal: a module-level name ending in ``_registry``
#     is assigned, or a module-level function ``register_*`` is defined. Cannot
#     detect: a registry held under another name.

def _call_name(node):
    func = node.func
    return func.attr if isinstance(func, ast.Attribute) else getattr(func, 'id', None)


def _calls(tree, names):
    return _line(node for node in ast.walk(tree) if isinstance(node, ast.Call) and _call_name(node) in names)


def _defines(tree, names, module_level=False):
    nodes = tree.body if module_level else ast.walk(tree)
    return _line(node for node in nodes
                 if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in names)


def _subclasses_session(tree):
    return _line(node for node in ast.walk(tree) if isinstance(node, ast.ClassDef) and
                 any(ast.unparse(base).split('.')[-1] == 'Session' for base in node.bases))


_IN_PLACE = {'copy_', 'index_copy_', 'mul_', 'add_', 'zero_', 'fill_'}


def _writes_tensor_data(tree):
    return _line(node for node in ast.walk(tree)
                 if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                 and node.func.attr in _IN_PLACE and isinstance(node.func.value, ast.Attribute)
                 and node.func.value.attr == 'data')


_REGRESSION_MODULES = ('sklearn.linear_model', 'sklearn.cross_decomposition')
REGRESSORS = {'LinearRegression', 'Ridge', 'RidgeCV', 'Lasso', 'LassoCV', 'LassoLars',
              'ElasticNet', 'ElasticNetCV', 'MultiTaskLasso', 'MultiTaskElasticNet',
              'BayesianRidge', 'HuberRegressor', 'SGDRegressor', 'Lars',
              'PLSRegression', 'PLSCanonical', 'PLSSVD', 'CCA'}


def _module_names(tree):
    """Local name -> dotted module path, for every ``import x[.y] [as z]`` and
    ``from x import y [as z]`` (``y`` may be a module)."""
    names = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    names[alias.asname] = alias.name
                else:
                    root = alias.name.split('.')[0]
                    names[root] = root
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            for alias in node.names:
                names[alias.asname or alias.name] = f'{node.module}.{alias.name}'
    return names


def _dotted(expr, names):
    """The dotted path of ``expr`` with its root name resolved through the imports."""
    parts = []
    while isinstance(expr, ast.Attribute):
        parts.append(expr.attr)
        expr = expr.value
    if not isinstance(expr, ast.Name):
        return None
    return '.'.join([names.get(expr.id, expr.id)] + parts[::-1])


def _imports_sklearn_regression(tree):
    """A regression estimator imported from, or named through, the two sklearn modules.

    Module aliases are resolved first (``import sklearn.linear_model as lm`` then
    ``lm.Ridge``); a star import from the modules counts, since its names are unknown.
    """
    names = _module_names(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and (node.module or '').startswith(_REGRESSION_MODULES):
            if any(alias.name in REGRESSORS or alias.name == '*' for alias in node.names):
                return node.lineno
        elif isinstance(node, ast.Attribute) and node.attr in REGRESSORS \
                and (_dotted(node.value, names) or '').endswith(_REGRESSION_MODULES):
            return node.lineno
    return None


# The accepted recipients of a ceiling built as Score(...): the score
# builder ``benchmark_score`` and the benchmark base class constructor, reached as
# ``super().__init__`` or ``BenchmarkBase.__init__`` / ``BenchmarkBase(...)``.
CEILING_RECIPIENTS = ('benchmark_score', 'super().__init__', 'BenchmarkBase.__init__',
                      'BenchmarkBase')


def _ceiling_property_returns(cls):
    """The calls a ``ceiling`` property (or cached property) of ``cls`` returns itself, not
    the returns of a function nested in it."""
    for method in cls.body:
        if not (isinstance(method, ast.FunctionDef) and method.name == 'ceiling' and any(
                ast.unparse(decorator).split('.')[-1] in ('property', 'cached_property')
                for decorator in method.decorator_list)):
            continue
        pending = list(method.body)
        while pending:
            statement = pending.pop()
            if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
                continue
            if isinstance(statement, ast.Return) and isinstance(statement.value, ast.Call):
                yield statement.value
            pending.extend(ast.iter_child_nodes(statement))


def _ceiling_scores(tree):
    """The ``Score(`` calls that are the reference ceiling of an accepted recipient.

    Accepted expressions: the ``ceiling=`` value itself, a branch of a conditional
    expression that is the value (``not_estimated() if c is None else Score(c)``), or
    the value a ``ceiling`` property of a class returns.
    """
    accepted = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            accepted |= {id(value) for value in _ceiling_property_returns(node)}
        if isinstance(node, ast.Call) and any(
                ast.unparse(node.func) in (name, f'self.{name}') or
                ast.unparse(node.func).endswith(f'.{name}') and '(' not in name
                for name in CEILING_RECIPIENTS):
            for keyword in node.keywords:
                if keyword.arg == 'ceiling':
                    value = keyword.value
                    branches = [value.body, value.orelse] if isinstance(value, ast.IfExp) else [value]
                    accepted.update(id(branch) for branch in branches)
    return accepted


def _builds_score(tree):
    """A ``Score(`` call (``Score`` resolved through imports) that is not an accepted ceiling."""
    names = _module_names(tree)
    accepted = _ceiling_scores(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and id(node) not in accepted:
            path = _dotted(node.func, names) or ''
            if path == 'Score' or path.endswith('.Score'):
                return node.lineno
    return None


_SWITCH = 'RESULTCACHING_DISABLE'   # a name, so that this file does not read the switch itself (R18)


def _writes_cache_switch(tree):
    for node in ast.walk(tree):
        targets = []
        if isinstance(node, (ast.Assign, ast.AugAssign, ast.Delete)):
            targets = node.targets if isinstance(node, (ast.Assign, ast.Delete)) else [node.target]
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                and node.func.attr in ('pop', 'setdefault', 'update', 'putenv', 'unsetenv'):
            targets = [node]
        # ponytail: text match on the unparsed target; a renamed alias of os.environ is not seen
        if any(_SWITCH in text and 'environ' in text for text in map(ast.unparse, targets)):
            return node.lineno
    return reads_cache_switch(tree) or _defines(tree, {'extraction_fingerprint', 'weight_fingerprint_scope'})


def reads_cache_switch(tree):
    """The line of the first read of the ``RESULTCACHING_DISABLE`` switch, or None (R18)."""
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == 'result_caching' \
                and any(alias.name == 'is_enabled' for alias in node.names):
            return node.lineno
        if isinstance(node, ast.Attribute) and node.attr == 'is_enabled' \
                and ast.unparse(node.value).endswith('result_caching'):
            return node.lineno
        if isinstance(node, ast.Call) and node.args \
                and ast.unparse(node.func).split('.')[-1] in ('get', 'getenv') \
                and ast.unparse(node.args[0]) == "'RESULTCACHING_DISABLE'":
            return node.lineno
        if isinstance(node, ast.Compare) and ast.unparse(node.left) == "'RESULTCACHING_DISABLE'" \
                and any(isinstance(op, (ast.In, ast.NotIn)) for op in node.ops):
            return node.lineno
        if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load) \
                and ast.unparse(node.slice) == "'RESULTCACHING_DISABLE'":
            return node.lineno
    return None


def _defines_registry(tree):
    for node in tree.body:
        targets = node.targets if isinstance(node, ast.Assign) else \
            [node.target] if isinstance(node, ast.AnnAssign) else []
        if any(isinstance(target, ast.Name) and target.id.endswith('_registry') for target in targets):
            return node.lineno
    return _line(node for node in tree.body
                 if isinstance(node, ast.FunctionDef) and node.name.startswith('register_'))


def _everywhere(site):
    return True


def _core_and_unified_library(site):
    return site.startswith('core:') or (site.startswith('unified:')
                                        and not site.startswith('unified:models/'))


def _unified_score_code(site):
    return site.startswith(('unified:benchmarks/', 'unified:harnesses/'))


ENTRY_POINTS = {'unified:__init__.py', 'vision:__init__.py', 'language:__init__.py'}

# id: (signal, scope, allowed definition sites). A site is ``<repository>:<path in its package>``.
RESPONSIBILITIES = {
    'R1 channel matching': (lambda tree: _defines(tree, {'channel_declared'}), _everywhere,
                            {'core:streaming.py'}),
    'R2 declaration validation': (
        lambda tree: _defines(tree, {'check_channel_compatibility', 'check_compatibility',
                                     'form_problem'}),
        _everywhere, {'core:compatibility.py', 'core:io_catalog.py'}),
    'R4 N/A decision': (lambda tree: _defines(tree, {'na_score'}) or _calls(tree, {'na_score'}),
                        _everywhere, {'core:score_status.py'} | ENTRY_POINTS),
    'R6 one Session class': (_subclasses_session, _everywhere, set()),
    'R7 response validation': (lambda tree: _calls(tree, {'check_event'}), _everywhere,
                               {'core:streaming.py'}),
    'R9 extractor choice': (lambda tree: _defines(tree, {'extractor_keys', 'region_extractor_keys'}),
                            _everywhere, {'unified:_model/dispatch.py', 'unified:_model/recording.py'}),
    'R11 hooks on a network': (
        lambda tree: _calls(tree, {'register_forward_hook', 'register_forward_pre_hook',
                                   'register_full_backward_hook'}),
        _everywhere, {'unified:model_helpers/extractors.py', 'unified:model_helpers/intervention.py',
                      'unified:experiments/tools.py'}),
    'R12 intervention apply and undo': (_writes_tensor_data, _core_and_unified_library,
                                        {'unified:model_helpers/intervention.py'}),
    'R14 encoding regression': (_imports_sklearn_regression, _everywhere,
                                {'unified:metrics/encoding.py', 'unified:metrics/readout.py'}),
    'R15 score construction': (_builds_score, _unified_score_code,
                               {'unified:benchmarks/_score.py', 'unified:benchmarks/_ceilings.py'}),
    'R17 metadata stamp': (
        lambda tree: _defines(tree, {'stamp_score_metadata'}) or _calls(tree, {'stamp_score_metadata'}),
        _everywhere, {'core:score_metadata.py'} | ENTRY_POINTS),
    'R18 cache validity': (_writes_cache_switch, _everywhere, {'core:extraction_cache.py'}),
    'R20 registry assignment': (_defines_registry, _everywhere,
                                {'unified:__init__.py', 'core:io_catalog.py'}),
}

# What the author must do when a rule fails.
REMEDIES = {
    'R1 channel matching': 'call channel_declared from brainscore_core.streaming; do not compare channel names yourself',
    'R2 declaration validation': 'let score() and pre-flight check the declarations; do not add a second check',
    'R4 N/A decision': 'do not build an N/A score; declare inputs and outputs, and pre-flight decides',
    'R6 one Session class': 'do not subclass Session; vary the source and give it to Session(source, outputs, task)',
    'R7 response validation': 'respond through session.respond; the session checks each event',
    'R9 extractor choice': 'name the extractor by modality in the extractor= mapping of BrainScoreModel',
    'R11 hooks on a network': 'attach hooks through an extractor or a build_pytorch_intervention; do not register them yourself',
    'R12 intervention apply and undo': 'write weights through an intervention capability (it applies and undoes the change)',
    'R14 encoding regression': 'fit through the metrics of brainscore.metrics.encoding or load_metric; do not import a regressor',
    'R15 score construction': ('build a ceiling inside the ceiling= argument (or a ceiling property) '
                               'and return the score with benchmark_score; a benchmark builds no Score itself'),
    'R17 metadata stamp': 'score() stamps the metadata; do not stamp a score yourself',
    'R18 cache validity': ('do not switch or read the cache switch yourself; give the extractor a '
                           'cache_config() and ask brainscore_core.extraction_cache.store_enabled'),
    'R20 registry assignment': 'register with a line in your plugin __init__.py (for example model_registry[id] = factory)',
}


def responsibility_findings(files, responsibilities=RESPONSIBILITIES):
    """``{(responsibility, site): line}`` for each signal found outside its allowed sites and in its scope.
    ``files`` gives ``(site, source)``."""
    found = {}
    for site, source in files:
        tree = ast.parse(source)
        for name, (signal, scope, allowed) in responsibilities.items():
            if site not in allowed and scope(site):
                line = signal(tree)
                if line:
                    found[(name, site)] = line
    return found


# ---- E3: no private model code; rule 2.2: no ability discovered by a private read or a class check ----

SUBJECT_NAMES = {'subject', 'model', 'candidate'}
TYPED_METHODS = {'process', 'start_recording', 'start_task'}


def subject_use_findings(tree):
    """``{finding: line}``: an attribute read ``subject._x`` (also ``model._x``, ``candidate._x``) and a call
    of ``.process``, ``.start_recording`` or ``.start_task`` on any object (House Style pattern 2)."""
    found = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) \
                and node.value.id in SUBJECT_NAMES and is_private(node.attr):
            found.setdefault(f'read {node.value.id}.{node.attr}', node.lineno)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                and node.func.attr in TYPED_METHODS:
            found.setdefault(f'call {ast.unparse(node.func.value)}.{node.func.attr}', node.lineno)
    return found


PART_BASES = {'brainscore_core.contract.Subject',
              'brainscore.model_helpers.extractors.CachingExtractor',
              'brainscore.capabilities.base.Capability'}


def _file_names(tree, module):
    """Name in one file -> the qualified name it stands for: an import (relative ones resolved,
    ``as`` names followed) or a class defined in the file. ``module`` is the dotted file name."""
    parts = module.split('.')
    own = '.'.join(parts[:-1] if parts[-1] == '__init__' else parts)
    names, classes = {}, {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                first = alias.name.split('.')[0]
                names[alias.asname or first] = alias.name if alias.asname else first
        elif isinstance(node, ast.ImportFrom):
            source = node.module or ''
            if node.level:
                base = parts[:len(parts) - node.level]
                source = '.'.join(base + ([node.module] if node.module else []))
            for alias in node.names:
                names[alias.asname or alias.name] = f'{source}.{alias.name}'
        elif isinstance(node, ast.ClassDef):
            classes[node.name] = f'{own}.{node.name}'
    return {**names, **classes}, own


def _qualified(node, names, own, tables):
    """Qualified name of a name or dotted name, followed through re-exports in ``tables``."""
    text = ast.unparse(node)
    first, _, rest = text.partition('.')
    name = names.get(first, f'{own}.{first}') + (f'.{rest}' if rest else '')
    for _ in range(20):
        module, _, last = name.rpartition('.')
        target = tables.get(module, {}).get(last, name)
        if target == name:
            break
        name = target
    return name


@functools.lru_cache(maxsize=4)
def _parsed(roots):
    """(dotted module name, tree) of each file of ``roots`` (package, folder) pairs; read once for each set."""
    return [(module_name(package, path), ast.parse(source))
            for package, root in roots for path, source in python_files(root)]


def part_classes(roots, bases=PART_BASES):
    """Qualified names (module and class) of the classes in ``roots`` (package -> folder) that
    derive from one of ``bases``, the bases' own subclasses included; ``Subject`` itself is left
    out (the contract type). Also returns the name tables of the files read."""
    tables, parents = {}, {}
    files = _parsed(tuple(roots.items()))
    owns = []
    for module, tree in files:
        names, own = _file_names(tree, module)
        tables[own] = names
        owns.append(own)
    for (module, tree), own in zip(files, owns):
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                parents.setdefault(f'{own}.{node.name}', set()).update(
                    _qualified(base, tables[own], own, tables) for base in node.bases
                    if isinstance(base, (ast.Name, ast.Attribute)))
    found = set(bases)
    while new := {name for name, of in parents.items() if of & found} - found:
        found |= new
    return found - {'brainscore_core.contract.Subject'}, tables


def _class_nodes(node):
    """Class expressions in a class argument: a name, a dotted name, a tuple or a ``|``."""
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return [kind for element in node.elts for kind in _class_nodes(element)]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return _class_nodes(node.left) + _class_nodes(node.right)
    if isinstance(node, ast.Starred):
        return _class_nodes(node.value)
    return [node] if isinstance(node, (ast.Name, ast.Attribute)) else []


def _is_type_of(node):
    """``type(x)`` or ``x.__class__``."""
    return (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == 'type' and len(node.args) == 1) or (
        isinstance(node, ast.Attribute) and node.attr == '__class__')


def discovery_findings(source, classes, module='brainscore.example', tables=None):
    """``{finding: line}`` of rule 2.2 in one file: a private read by text, a class check of a part
    (``isinstance``, ``issubclass``, ``type(x)`` or ``x.__class__`` compared with a class).
    ``classes`` are qualified names; a class argument is resolved through the file's imports."""
    tree = ast.parse(source) if isinstance(source, str) else source
    names, own = _file_names(tree, module)

    def checked(node):
        return {f"class check {name.rpartition('.')[2]}": node.lineno for kind in _class_nodes(node)
                if (name := _qualified(kind, names, own, tables or {})) in classes}

    found = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare):
            operands = [node.left, *node.comparators]
            if any(_is_type_of(operand) for operand in operands):
                for operand in operands:
                    found = {**checked(operand), **found}
            continue
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and len(node.args) >= 2):
            continue
        target, what = node.args[:2]
        if node.func.id in ('getattr', 'hasattr') and isinstance(what, ast.Constant) \
                and isinstance(what.value, str) and is_private(what.value) \
                and not (isinstance(target, ast.Name) and target.id in ('self', 'cls')):
            found.setdefault(f'{node.func.id} {ast.unparse(target)}.{what.value}', node.lineno)
        if node.func.id in ('isinstance', 'issubclass'):
            found = {**checked(what), **found}
    return found


# Named evaluation methods that no subject class defines (Contract Rule 1.3).
NAMED_METHODS = ('process', 'look_at', 'digest_text', 'generate', 'step')


def named_method_findings(tree, subjects, module, tables=None):
    """``{'<class>.<method>': line}`` for each named evaluation method (``NAMED_METHODS``) defined on a class
    whose base is one of ``subjects`` (qualified names, resolved through the file's imports). A class whose
    base is another class of the same plugin folder is not seen."""
    names, own = _file_names(tree, module)
    return {f'{node.name}.{method.name}': method.lineno for node in ast.walk(tree) if isinstance(node, ast.ClassDef)
            and any(_qualified(base, names, own, tables or {}) in subjects
                    for base in node.bases if isinstance(base, (ast.Name, ast.Attribute)))
            for method in node.body
            if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)) and method.name in NAMED_METHODS}


# ---- G5: what a plugin folder imports ----

KINDS = ('benchmarks', 'models', 'data', 'metrics', 'experiments', 'harnesses', 'tools')
LIBRARIES = ('brainscore', 'brainscore_core', 'brainscore_vision', 'brainscore_language')


def is_test_module(parts):
    """A module path (its parts) of a test: a ``tests``/``test`` folder, ``conftest`` or ``test_*``."""
    return any(part in ('tests', 'test', 'conftest') or part.startswith('test_') for part in parts)


def private_reach(imported, names, own=None):
    """``module | name`` for each private name, private library module, or private module of another plugin
    folder reached outside the plugin folder ``own``. The public names of a shared module of the plugins
    (``brainscore.benchmarks._score``) are its offer to them and do not count."""
    parts = imported.split('.')
    if parts[0] not in LIBRARIES or is_test_module(parts) or (own and tuple(parts[:3]) == own):
        return []
    private = [part for part in parts if is_private(part)]
    shared = parts[0] == 'brainscore' and len(parts) > 2 and parts[1] in KINDS and private == [parts[2]]
    if private and not shared:
        return [f'{imported} | {name}' for name in names or ['*']]
    return [f'{imported} | {name}' for name in names if is_private(name)]


def private_imports(tree, module, own=None):
    """``{'module | name': line}`` of ``private_reach`` for the imports of the file ``module``."""
    found = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for imported, names in imports(ast.Module(body=[node], type_ignores=[]), module):
                for reach in private_reach(imported, names, own):
                    found[reach] = min(node.lineno, found.get(reach, node.lineno))
    return found


def harness_imports(source, package='brainscore.models'):
    """(module, name) for each import of ``brainscore.harnesses`` in ``source`` (text or a tree), a module
    of ``package`` (Contract Rules 3.8)."""
    found = []
    for node in ast.walk(ast.parse(source) if isinstance(source, str) else source):
        if isinstance(node, ast.ImportFrom):         # absolute or relative, the module or a name from its parent
            module = resolve_name('.' * node.level + (node.module or ''), package)
            found += [(module, alias.name) for alias in node.names
                      if f'{module}.{alias.name}.'.startswith('brainscore.harnesses.')]
        elif isinstance(node, ast.Import):
            found += [(alias.name, None) for alias in node.names
                      if (alias.name + '.').startswith('brainscore.harnesses.')]
    return found


# ---- the rules a benchmark plugin keeps (Contract Rules 4.12, 5.12, 7.4) and its score unit ----

# The names a benchmark gives the subject it scores; a subject passed to a helper under another
# name is not seen by the reset check.
_BENCHMARK_SUBJECT_NAMES = {'subject', 'candidate', 'model'}


def _is_behavior(node) -> bool:
    """A class that names its parent 'behavior' or requests a behavior channel."""
    for child in ast.walk(node):
        if isinstance(child, ast.keyword) and child.arg == 'parent' and getattr(child.value, 'value', None) == 'behavior':
            return True
        if isinstance(child, ast.Constant) and isinstance(child.value, str) and child.value.startswith('behavior:'):
            return True
    return False


def _passes_answers(node) -> bool:
    return any(isinstance(child, ast.Call) and {'answers', 'answer_policy'} <= {k.arg for k in child.keywords}
               for child in ast.walk(node))


def behavior_classes(tree):
    """``(class name, line, passes its answers)`` for each behavior class of a benchmark file: a behavior
    benchmark passes ``answers=`` and ``answer_policy=`` when it builds its score (Contract Rule 4.12)."""
    return [(node.name, node.lineno, _passes_answers(node)) for node in ast.walk(tree)
            if isinstance(node, ast.ClassDef) and _is_behavior(node)]


def subject_reset_calls(tree):
    """The lines that call ``reset()`` on the subject of a benchmark (Contract Rule 5.12)."""
    calls = set()
    for function in (node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))):
        names = set(_BENCHMARK_SUBJECT_NAMES)
        if function.name == '__call__' and len(function.args.args) > 1:
            names.add(function.args.args[1].arg)
        calls |= {node.lineno for node in ast.walk(function)
                  if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                  and node.func.attr == 'reset' and getattr(node.func.value, 'id', None) in names}
    return sorted(calls)


def region_layer_map_reads(tree):
    """The lines of a benchmark file that name ``region_layer_map`` (Contract Rule 7.4)."""
    return sorted({node.lineno for node in ast.walk(tree)
                   if (isinstance(node, ast.Attribute) and node.attr == 'region_layer_map')
                   or (isinstance(node, ast.Name) and node.id == 'region_layer_map')
                   or (isinstance(node, ast.Constant) and node.value == 'region_layer_map')})


# A name that holds a ceiling or a reliability (``rel`` and ``nc`` as whole names).
CEILING_NAME = re.compile(r'ceiling|reliab|^rel$|^nc$', re.IGNORECASE)


def _is_half(node) -> bool:
    """Whether ``node`` is a constant expression equal to 0.5 (``0.5``, ``1 / 2``, ``.5``)."""
    allowed = (ast.Expression, ast.Constant, ast.BinOp, ast.UnaryOp, ast.operator, ast.unaryop)
    if not all(isinstance(child, allowed) for child in ast.walk(node)):
        return False
    try:
        return eval(compile(ast.Expression(node), '<exponent>', 'eval'), {'__builtins__': {}}) == 0.5
    except Exception:
        return False


def ceiling_square_roots(tree):
    """The lines that take a square root of a ceiling or a reliability: ``sqrt(x)`` (also under
    another name, ``from numpy import sqrt as root``), ``power(x, 0.5)``, ``pow(x, 0.5)`` or ``x ** 0.5`` (any
    constant exponent equal to 0.5, such as ``1 / 2``), where the operand ``x`` names a ceiling or a
    reliability (``CEILING_NAME``). A square root inside the computation of a reliability (a Pearson r over
    the square root of two variances) or of a standard error (over ``sqrt(n)``) is not flagged.

    It cannot catch: a square root of a value whose names do not say what it is (``share = nc / 100``, then
    ``np.sqrt(share)``); an exponent computed at run time; a bound loaded already in correlation units. It
    flags a square root of a value named as a ceiling that is not a normalization (for example
    ``np.sqrt(np.var(ceiling) / n)``)."""
    sqrt_names = {'sqrt'} | {alias.asname for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
                             for alias in node.names if alias.name == 'sqrt' and alias.asname}

    def name_of(func):
        return getattr(func, 'attr', None) or getattr(func, 'id', None)

    def names(node):
        return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)} | \
               {n.attr for n in ast.walk(node) if isinstance(n, ast.Attribute)}

    found = []
    for node in ast.walk(tree):
        operand = None
        if isinstance(node, ast.Call) and node.args:
            if name_of(node.func) in sqrt_names:
                operand = node.args[0]
            elif name_of(node.func) in ('power', 'pow', 'float_power') and len(node.args) == 2 \
                    and _is_half(node.args[1]):
                operand = node.args[0]
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow) and _is_half(node.right):
            operand = node.left
        if operand is not None and any(CEILING_NAME.search(name) for name in names(operand)):
            found.append(node.lineno)
    return sorted(found)

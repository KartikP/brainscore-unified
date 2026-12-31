"""``python -m brainscore.lint [folder ...]``: read the source of plugin folders and name what breaks a rule.

Run it on a plugin folder (``brainscore/models/<name>``, or a benchmark, data, metric, experiment,
harness or tool folder) before a pull request; with no folder it reads every plugin folder of the package.
It loads no model, reads no data and uses no network: each file is parsed with ``ast``, never imported. A
plugin's own tests (``test.py``, ``test_*.py``, ``tests/``, ``conftest.py``) are not read.

One line for each finding, ``<file>:<line>: <rule>: <what>; <remedy>``. Exit 0 with no finding, 1 with
findings, 2 when a folder is not a plugin folder (``.../<kind>/<name>/``).

The finders that the tests of the repository also run are in ``brainscore.validation.source_checks``: a
rule has one finder. A static read cannot see what needs a run: that a declaration is true, a value made
at run time, an import reached through a library module, a score.
"""
import argparse
import ast
import re
import sys
from pathlib import Path

import brainscore.validation.source_checks as _checks

__all__ = ['lint']

_ROOT = Path(__file__).resolve().parent
_SUBJECT = 'brainscore_core.contract.Subject'
# The declarations a channel name is written in (Contract Rule 3.7: there is no bare ``vision`` channel).
_DECLARATIONS = {'required_input_channels', 'essential_input_channels', 'requested_output_channels',
                 'in_channels', 'out_channels', 'required_channels'}

_REMEDY = {
    'E3 read': 'read a subject only through its declarations, and send it inputs through a session',
    'E3 call': 'send the input through a session (stimulus_session or Session); a typed method is not in the contract',
    '2.2': "read the subject's declarations; do not discover an ability by a private read or a class check",
    'G5': 'import a public name; if there is none, ask for one in the pull request',
    '3.8': 'put what a model and a harness share in brainscore/model_helpers',
    '4.12': 'pass answers= and answer_policy= to benchmark_score',
    '5.12': 'send begin and end on the control channel; a benchmark does not call reset() on its subject',
    '7.4': 'name regions; the subject maps them to its layers',
    '5.13': ('make it with across_trial_variance(trials, trials_are=...), reference_ceiling(value, reference) or '
             'not_estimated(reference) of brainscore.benchmarks; a number that you derive from a ceiling is '
             'restated(ceiling, value)'),
    'TODO': 'fill it in, or remove it: a registered plugin has no open place of a template',
    'voxel unit': 'pass the reliability to voxel_score; do not take its square root',
    '11.4 key': "write <kind>_registry['<identifier>'] = <factory> with a literal identifier, one line for each",
    '11.4 file': 'register in the folder\'s __init__.py: the plugin runner and the loader read only that file',
    '11.4 heavy': 'import it inside the function that builds the model: a registration loads no heavy package',
    '11.4 test': 'add test.py beside __init__.py: the plugin runner runs it',
    '3.7': 'declare vision:image or vision:video; there is no bare vision channel',
    '5.1': 'declare required_input_channels; available_modalities is deprecated',
    '1.3': 'a subject has participate() and reset() only; send inputs through a session',
}


def lint(folders=None) -> list:
    """The findings of the plugin folders ``folders`` (paths), one line each, sorted; every plugin folder
    of the package when ``folders`` is None. A folder that is not ``.../<kind>/<name>/`` raises ``ValueError``."""
    folders = [Path(folder).resolve() for folder in folders] if folders else _plugin_folders()
    wrong = [str(folder) for folder in folders if not (folder.is_dir() and folder.parent.name in _checks.KINDS)]
    if wrong:
        raise ValueError(f'not a plugin folder (<kind>/<name>/, kind one of {", ".join(_checks.KINDS)}): '
                         f'{", ".join(wrong)}')
    roots = {package: _checks.package_root(package) for package in ('brainscore_core', 'brainscore')}
    parts, tables = _checks.part_classes(roots)
    subjects = _checks.part_classes(roots, {_SUBJECT})[0] | {_SUBJECT}
    findings = [finding for folder in folders for finding in _folder(folder, parts, subjects, tables)]
    return [f'{_shown(path)}:{line}: {rule}: {what}; {_REMEDY.get(remedy, remedy)}'
            for path, line, rule, what, remedy in sorted(findings)]


def _plugin_folders():
    return [folder for kind in _checks.KINDS for folder in sorted((_ROOT / kind).glob('*/'))
            if (folder / '__init__.py').exists() and not folder.name.startswith(('_', '.'))]


def _shown(path):
    try:
        return path.relative_to(Path.cwd()).as_posix()
    except ValueError:
        return path.as_posix()


def _folder(folder, parts, subjects, tables):
    """(path, line, rule, what, remedy) for each finding of one plugin folder."""
    kind, own = folder.parent.name, ('brainscore', folder.parent.name, folder.name)
    found, trees = [], {}       # trees: the parsed modules, read again by the check of heavy imports
    if kind in ('models', 'benchmarks') and not any(
            path.name == 'test.py' or path.name.startswith('test_') for path in folder.glob('*.py')):
        found.append((folder / '__init__.py', 1, '11.4', 'no test.py in the plugin folder', '11.4 test'))
    for path in sorted(folder.rglob('*.py')):
        relative = path.relative_to(folder)
        if _checks.is_test_module(relative.with_suffix('').parts):
            continue
        place = f'{kind}/{folder.name}/{relative.as_posix()}'
        module = _checks.module_name('brainscore', place)
        source = path.read_text(encoding='utf-8')
        try:
            tree = ast.parse(source)
        except SyntaxError as error:
            found.append((path, error.lineno or 1, 'syntax', 'the file does not parse', str(error.msg)))
            continue
        trees[path] = tree
        found += [(path, line, *what) for line, *what in _file(tree, source, kind, place, module, own,
                                                               parts, subjects, tables)]
    found += [(path, line, '11.4', f'{package} imported at module level, reached when the registration is '
                                    'imported', '11.4 heavy') for path, line, package in _heavy_imports(folder, own, trees)]
    return found


def _file(tree, source, kind, place, module, own, parts, subjects, tables):
    """(line, rule, what, remedy) for each finding of one file of a plugin folder."""
    found = [(line, name.split(' ', 1)[0], name.split(' ', 1)[1], _checks.REMEDIES[name])
             for (name, _), line in _checks.responsibility_findings([(f'unified:{place}', source)]).items()]
    found += [(line, 'G5', f'imports a private name: {reach}', 'G5')
              for reach, line in _checks.private_imports(tree, module, own).items()]
    found += [(line, '1.3', f'named evaluation method {name} on a subject class', '1.3')
              for name, line in _checks.named_method_findings(tree, subjects, module, tables).items()]
    found += [(line, '3.7', "the bare channel 'vision'", '3.7') for line in _bare_vision(tree)]
    found += [(line, '11.4', what, remedy) for line, what, remedy in _registrations(tree, place)]
    found += [(number, 'TODO', f'a TODO is left: {text.strip()[:60]!r}', 'TODO')
              for number, text in enumerate(source.splitlines(), 1) if re.search(r'\bTODO\b', text)]
    if kind == 'models':
        found += [(line, '3.8', f'imports the harness {module_} {name or ""}'.rstrip(), '3.8')
                  for line, single in _each_import(tree)
                  for module_, name in _checks.harness_imports(single, module.rpartition('.')[0])]
    else:
        found += [(line, 'E3', finding, f'E3 {finding.split()[0]}')
                  for finding, line in _checks.subject_use_findings(tree).items()]
        found += [(line, '2.2', finding, '2.2')
                  for finding, line in _checks.discovery_findings(tree, parts, module, tables).items()]
    if kind in ('benchmarks', 'harnesses'):
        found += [(line, '5.13', 'a typed ceiling: a number or a Score(...) that does not say what it is', '5.13')
                  for line in _typed_ceilings(tree)]
    if kind == 'benchmarks':
        found += [(line, '4.12', f'the behavior class {name} passes no answers= and answer_policy=', '4.12')
                  for name, line, passes in _checks.behavior_classes(tree) if not passes]
        found += [(line, '5.12', 'reset() called on the subject', '5.12') for line in _checks.subject_reset_calls(tree)]
        found += [(line, '7.4', 'region_layer_map named', '7.4') for line in _checks.region_layer_map_reads(tree)]
        found += [(line, 'voxel unit', 'a square root of a ceiling or a reliability', 'voxel unit')
                  for line in _checks.ceiling_square_roots(tree)]
        found += [(line, '5.1', 'available_modalities on a benchmark', '5.1') for line in _named(tree, 'available_modalities')]
    return found


def _each_import(tree):
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            yield node.lineno, ast.Module(body=[node], type_ignores=[])


def _targets(node):
    """The names an assignment writes: ``x`` and ``self.x`` give ``x``."""
    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
    return [getattr(target, 'id', None) or getattr(target, 'attr', None) for target in targets]


def _named(tree, name):
    """The lines that write, define or pass ``name`` (an assignment, a function, a keyword argument)."""
    return sorted({node.lineno for node in ast.walk(tree)
                   if (isinstance(node, (ast.Assign, ast.AnnAssign)) and name in _targets(node))
                   or (isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name)
                   or (isinstance(node, ast.keyword) and node.arg == name)})


def _typed_ceilings(tree):
    """The lines that give a number or a ``Score(...)`` as a ceiling: as the argument ``ceiling=``, from a function (a
    property) ``ceiling``, or written to ``ceiling`` or ``_ceiling``; also as a branch of ``x if c else y``. The three
    functions of ``brainscore.benchmarks`` make a ceiling, and each says what the number is."""
    def is_typed(node):
        if isinstance(node, ast.IfExp):
            return is_typed(node.body) or is_typed(node.orelse)
        if isinstance(node, ast.Call):
            return ast.unparse(node.func).split('.')[-1] == 'Score'
        return isinstance(node, ast.Constant) and isinstance(node.value, (int, float))
    lines = set()
    for node in ast.walk(tree):
        values = []
        if isinstance(node, ast.keyword) and node.arg == 'ceiling':
            values = [node.value]
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == 'ceiling':
            values = [child.value for child in ast.walk(node) if isinstance(child, ast.Return)]
        elif isinstance(node, (ast.Assign, ast.AnnAssign)) and {'ceiling', '_ceiling'} & set(_targets(node)):
            values = [node.value]
        lines |= {value.lineno for value in values if value is not None and is_typed(value)}
    return sorted(lines)


def _bare_vision(tree):
    """The lines that write the channel ``'vision'`` in a declaration or as the channel of a ``StreamEvent``;
    ``vision`` as an extractor key or a modality name is not read."""
    lines = set()
    for node in ast.walk(tree):
        values = []
        if isinstance(node, ast.keyword) and node.arg in _DECLARATIONS:
            values = [node.value]
        elif isinstance(node, (ast.Assign, ast.AnnAssign)) and _DECLARATIONS & set(_targets(node)):
            values = [node.value]
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in _DECLARATIONS:
            values = [child.value for child in ast.walk(node) if isinstance(child, ast.Return) and child.value]
        elif isinstance(node, ast.Call) and ast.unparse(node.func).split('.')[-1] == 'StreamEvent':
            values = node.args[:1] + [keyword.value for keyword in node.keywords if keyword.arg == 'channel']
        lines |= {child.lineno for value in values if value is not None for child in ast.walk(value)
                  if isinstance(child, ast.Constant) and child.value == 'vision'}
    return sorted(lines)


def _registrations(tree, place):
    """(line, what, remedy) for a registry entry that the plugin runner and the loader cannot read: outside
    ``__init__.py``, or with a key that is not a literal text."""
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
            if not (isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name)
                    and target.value.id.endswith('_registry')):
                continue
            if not place.endswith('/__init__.py') or place.count('/') != 2:
                found.append((node.lineno, f'{target.value.id} entry outside the folder\'s __init__.py', '11.4 file'))
            elif not (isinstance(target.slice, ast.Constant) and isinstance(target.slice.value, str)):
                found.append((node.lineno, f'{target.value.id} key made at run time', '11.4 key'))
    return found


def _module_level(tree):
    """The import statements that run when the module is imported: not in a function, not under
    ``if TYPE_CHECKING``."""
    pending = [tree]
    while pending:
        node = pending.pop()
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            yield node
        elif not (isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda))
                  or (isinstance(node, ast.If) and ast.unparse(node.test).endswith('TYPE_CHECKING'))):
            pending.extend(ast.iter_child_nodes(node))


def _heavy_imports(folder, own, trees=None):
    """(path, line, package) for each heavy package imported at module level by the folder's ``__init__.py``
    or by a module of the folder that it imports at module level, followed inside the folder. A heavy import
    reached through a library module is not seen (the generic plugin tests import the plugin to see it).
    ``trees``: modules already parsed, by path; any other module is read here."""
    prefix = '.'.join(own)
    pending, seen, found = [folder / '__init__.py'], set(), []
    while pending:
        path = pending.pop()
        if path in seen or not path.exists():
            continue
        seen.add(path)
        module = _checks.module_name('brainscore', f'{own[1]}/{own[2]}/{path.relative_to(folder).as_posix()}')
        tree = (trees or {}).get(path)
        if tree is None:
            try:
                tree = ast.parse(path.read_text(encoding='utf-8'))
            except SyntaxError:
                continue
        for node in _module_level(tree):
            for imported, names in _checks.imports(ast.Module(body=[node], type_ignores=[]), module):
                if imported.split('.')[0] in _checks.HEAVY:
                    found.append((path, node.lineno, imported.split('.')[0]))
                for dotted in [imported, *(f'{imported}.{name}' for name in names)]:
                    if dotted == prefix or dotted.startswith(prefix + '.'):
                        inner = folder.joinpath(*dotted[len(prefix) + 1:].split('.')) if dotted != prefix else folder
                        pending += [inner.with_suffix('.py'), inner / '__init__.py']
    return found


def _main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog='python -m brainscore.lint', description=__doc__.split('\n\n', 1)[1],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('folder', nargs='*', help='a plugin folder, such as brainscore/models/my_model; with none, '
                                                  'every plugin folder of the package is read')
    folders = parser.parse_args(argv).folder or None
    try:
        findings = lint(folders)
    except ValueError as error:
        print(error, file=sys.stderr)
        return 2
    print('\n'.join(findings) if findings else 'no finding')
    return 1 if findings else 0


if __name__ == '__main__':
    sys.exit(_main())

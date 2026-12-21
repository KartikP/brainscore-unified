"""Start a plugin from its template: ``python -m brainscore.new <kind> <identifier> [--input <input>] [--package <folder>]``.

The kinds are ``model``, ``benchmark``, ``metric``, ``data``, ``tool`` and ``capability``. The command copies
``templates/new_<kind>/`` of the checkout to ``<kind folder>/<name>/`` of ``brainscore`` (or of the package that
``--package`` names), writes the identifier on the registry line and in the class names, and prints the files, the
test command and the ``TODO`` places. ``<name>`` is the identifier in a form that Python accepts (``my-model``:
``my_model``). The test of each kind is ``test.py`` in the new folder.

``--input`` is for a model: what it takes, ``image`` (the default), ``text``, ``audio`` or ``video``. The folder is that
of the image template with the ``model.py`` and ``test.py`` of ``templates/new_model_<input>/``.

It never changes a folder that exists: it builds the plugin in a new hidden folder of its own beside it, renames
it at the end when the target is still absent, and removes only that folder on a failure. An identifier is letters,
digits and ``. _ - + :``, with a letter first; the command refuses any other before it writes. The folder name
changes each character that Python does not accept in a name to ``_`` (``vit_base:in1k``: ``vit_base_in1k``).
It refuses an identifier that is on a registry line of ``brainscore``, of a package of the entry point group
``brainscore.plugins``, or of brainscore_vision or brainscore_language (the same text search as the loaders).
"""
import argparse
import keyword
import re
import shutil
import sys
import tempfile
from pathlib import Path

__all__ = []

# kind: (kind folder, template, the registries whose lines hold its identifiers, class suffix)
KINDS = {
    'model': ('models', 'new_model', ('model_registry',), 'Model'),
    'benchmark': ('benchmarks', 'new_benchmark', ('benchmark_registry',), 'Benchmark'),
    'metric': ('metrics', 'new_metric', ('metric_registry',), 'Metric'),
    'data': ('data', 'new_data', ('data_registry', 'stimulus_set_registry', 'data_builder_registry'), ''),
    'tool': ('tools', 'new_tool', ('tool_registry',), 'Tool'),
    'capability': ('capabilities', 'new_capability', (), ''),
}
INPUTS = ('image', 'text', 'audio', 'video')      # of a model; the image model is templates/new_model/ itself
IDENTIFIER = re.compile(r'[A-Za-z][A-Za-z0-9._+:-]*')
IDENTIFIER_RULE = "use only letters, digits and '.', '_', '-', '+', ':', and start with a letter"
_PYPROJECT_LINES = '[project.entry-points."brainscore.plugins"]\n{name} = "{name}"'


def folder_name(identifier: str) -> str:
    """``identifier`` as a Python name: lower case, each other character an underscore; '' when that is no
    valid folder name (empty, a leading digit or underscore, a keyword)."""
    name = re.sub(r'[^0-9a-z_]', '_', identifier.lower())
    valid = name.isidentifier() and not keyword.iskeyword(name) and not name.startswith('_')
    return name if valid else ''


def _replacements(kind: str, identifier: str, name: str, package: str) -> list:
    """``(template text, new text)`` of the names of the template of ``kind``, longest first."""
    camel = ''.join(part.capitalize() for part in re.split(r'[^0-9a-zA-Z]+', identifier) if part)
    suffix = KINDS[kind][3]
    own = {
        'model': {'your-model': identifier, 'your_model': name},
        'benchmark': {'your-benchmark': identifier, 'your_benchmark': name, 'YourBenchmark': camel + suffix},
        'metric': {'your-metric': identifier, 'YourMetric': camel + suffix},
        'data': {'your-measurements': identifier, 'your-stimuli': f'{identifier}-stimuli',
                 'your-choices': f'{identifier}-choices', 'your_data': name},
        'tool': {'your-tool': identifier, 'your_tool': name, 'YourTool': camel + suffix},
        'capability': {'your-agent': identifier, 'your-package': package},
    }[kind]
    own.update({'<your_name>': name, 'your_name': name, '<your-id>': identifier})
    return sorted(own.items(), key=lambda pair: -len(pair[0]))


# The path of a page of the documents: the template names in it are part of the page's name.
_PAGE = re.compile(r'(docs/[\w/.-]+\.md)')


def _replaced(text: str, pairs: list) -> str:
    """``text`` with each template name of ``pairs`` replaced, except in the path of a page of ``docs/``: a link
    to ``docs/guides/wrap_your_model.md`` keeps naming that page."""
    pieces = _PAGE.split(text)
    for index in range(0, len(pieces), 2):         # the odd pieces are page paths
        for old, new in pairs:
            pieces[index] = pieces[index].replace(old, new)
    return ''.join(pieces)


def _taken(kind: str, identifier: str) -> list:
    """Where ``identifier`` (and the other identifiers that the template registers) is on a registry line."""
    from brainscore._plugins import _owners, _plugin_packages, _registered
    folder, _, registries, _ = KINDS[kind]
    asked = {identifier, f'{identifier}-stimuli', f'{identifier}-choices'} if kind == 'data' else {identifier}
    found = []
    for registry in registries:
        lines = _owners(_plugin_packages(), folder, registry)
        for domain in ('vision', 'language'):
            for key, plugins in _registered(f'brainscore_{domain}', folder, registry).items():
                lines.setdefault(key, []).extend((f'brainscore_{domain}', plugin) for plugin in plugins)
        found += [f'{key} in {package}/{folder}/{plugin}' for key in sorted(asked & set(lines))
                  for package, plugin in lines[key]]
    return found


def make(kind: str, identifier: str, package: Path | None = None, templates: Path | None = None,
         input: str = 'image') -> Path:
    """Make the plugin folder and return it; ``SystemExit`` with the reason when it refuses."""
    import brainscore
    if input != 'image' and kind != 'model':
        raise SystemExit(f'--input is for a model: a {kind} template has no input type.')
    folder, template, _, _ = KINDS[kind]
    if not IDENTIFIER.fullmatch(identifier):
        raise SystemExit(f'{identifier!r} is no identifier here: {IDENTIFIER_RULE}.')
    name = folder_name(identifier)
    if not name:
        raise SystemExit(f'{identifier!r} gives no valid folder name (a Python keyword): choose another identifier.')
    templates = templates or Path(brainscore.__file__).resolve().parents[1] / 'templates'
    if not (templates / template).is_dir():
        raise SystemExit(f'the templates are not here ({templates / template}): this command needs a checkout of '
                         'the unified repository (git clone, then pip install -e).')
    root = Path(package).resolve() if package else Path(brainscore.__file__).resolve().parent
    target = root / folder / name
    if target.exists():
        raise SystemExit(f'{target} exists: choose another identifier, or remove the folder.')
    if target.with_suffix('.py').exists():
        raise SystemExit(f"{target.with_suffix('.py')} exists: a folder {name}/ beside it would hide that module "
                         'from import. Choose another identifier.')
    taken = _taken(kind, identifier)
    if taken:
        raise SystemExit(f"'{identifier}' is taken: {'; '.join(taken)}. Choose another identifier.")
    if package and not (root / folder / '__init__.py').exists():
        (root / folder).mkdir(parents=True, exist_ok=True)
        (root / folder / '__init__.py').write_text('')
    building = Path(tempfile.mkdtemp(prefix=f'.{name}.', suffix='.new', dir=root / folder)) / name
    try:
        shutil.copytree(templates / template, building, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        if input != 'image':
            for file in ('model.py', 'test.py'):
                shutil.copyfile(templates / f'{template}_{input}' / file, building / file)
        pairs = _replacements(kind, identifier, name, root.name)
        for path in building.rglob('*'):
            if path.is_file() and path.suffix in ('.py', '.md'):
                path.write_text(_replaced(path.read_text(), pairs))
        if target.exists():
            raise SystemExit(f'{target} exists now (made while this command ran): choose another identifier, '
                             'or remove the folder.')
        building.rename(target)
    finally:
        shutil.rmtree(building.parent, ignore_errors=True)
    return target


def _report(target: Path, package: Path | None) -> str:
    files = sorted(path for path in target.rglob('*') if path.is_file())
    todos = [f'  {path}:{number}' for path in files if path.suffix in ('.py', '.md')
             for number, line in enumerate(path.read_text().splitlines(), 1) if 'TODO' in line]
    lines = ['Made:'] + [f'  {path}' for path in files]
    lines += ['', 'Test it:', f'  pytest {target / "test.py"}', '', 'Fill the TODO places:'] + (todos or ['  none'])
    if package:
        pyproject = Path(package).resolve().parent / 'pyproject.toml'
        if not (pyproject.is_file() and 'brainscore.plugins' in pyproject.read_text()):
            lines += ['', f'Add these two lines to {pyproject}, so that Brain-Score finds the package:',
                      _PYPROJECT_LINES.format(name=Path(package).resolve().name)]
    return '\n'.join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog='python -m brainscore.new', description=__doc__.split('\n\n')[0])
    parser.add_argument('kind', choices=sorted(KINDS))
    parser.add_argument('identifier')
    parser.add_argument('--input', choices=INPUTS, default='image', help='what a model takes (default: image)')
    parser.add_argument('--package', help='the folder of your own package, in place of brainscore')
    arguments = parser.parse_args(argv)
    target = make(arguments.kind, arguments.identifier, arguments.package, input=arguments.input)
    print(_report(target, arguments.package))
    return 0


if __name__ == '__main__':
    sys.exit(main())

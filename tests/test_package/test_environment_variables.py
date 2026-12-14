"""Every environment variable that ``brainscore/`` reads by name is in the table of the install page, or in
``NOT_FOR_USERS`` with its reason. Validation code and test files are not read. A read whose name is not a
string in the module (a loop over a tuple, a parameter) is allowed only in a function of ``BY_NO_NAME``,
with its reason. A variable that another package reads for the library is in ``THROUGH_ANOTHER_PACKAGE``, and
each row of the table is a read or one of those. No import of the library: the check reads the source.

The source is the ``brainscore/`` folder beside ``tests/`` when it holds ``__init__.py``. The installed profile
copies ``tests`` and ``docs`` without the source (it holds one staged file under ``brainscore/``, with no
``__init__.py``), so there the source is the folder of the installed ``brainscore`` distribution, found by its
metadata. Without the install page the tests that need it skip; without the source the scan fails."""
import ast
import re
import warnings
from functools import lru_cache
from importlib import metadata
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / 'docs' / 'guides' / 'install.md'

# Names that the library reads but that a user does not set.
NOT_FOR_USERS = {
    'BRAINSCORE_CHILD_FDS': 'the library sets it for its own child process, which reads its pipes from it',
}
# Functions that read variables by no fixed name, with the reason.
_COPY = ('copies variables of the user\'s own system to a child process by a list (PATH, HOME, the locale, '
         'certificates, proxies, the package index); it reads no Brain-Score setting')
BY_NO_NAME = {
    ('brainscore/harnesses/_environment_folder.py', 'command_environment'): _COPY,
    ('brainscore/harnesses/coggym/__init__.py', '_evaluator'): _COPY,
    ('brainscore/harnesses/nodekit/__init__.py', 'NodeKitEnvironment.child_environment'): _COPY,
    ('brainscore/harnesses/mario/__init__.py', 'RetroEnvironment.reset'): _COPY,
    ('brainscore/model_helpers/api_behavioral.py', '_make_openai_compatible.call'):
        'the key name is the parameter ``api_key_env``; each string given to it is counted as a read (KEY_PARAMETER)',
}
# The parameter that names the variable of an API key: each string given to it, or its default, is a read.
KEY_PARAMETER = 'api_key_env'
# Names that the library needs but that another package reads, with that package. Each must be in the table.
_CORE = 'Brain-Score Core'
THROUGH_ANOTHER_PACKAGE = {
    'ANTHROPIC_API_KEY': 'the anthropic package (brainscore/model_helpers/api_behavioral.py)',
    'BRAINSCORE_HOME': _CORE + ' (brainio/s3.py, load_file: the model files of the Brain-Score storage)',
    'BRAINIO_CHUNKS': _CORE + ' (brainio/assemblies.py, AssemblyLoader.load)',
    'BS_INSTALL_DEPENDENCIES': _CORE + ' (plugin_management/import_plugin.py, installation_preference)',
    'RESULTCACHING_HOME': 'result_caching',
    'RESULTCACHING_DISABLE': 'result_caching',
    'HF_HUB_CACHE': 'huggingface_hub (brainscore/model_helpers/downloads.py takes its folder)',
    'TRANSFORMERS_CACHE': 'transformers 4 (brainscore/model_helpers/downloads.py takes its folder)',
    'HF_TOKEN': 'huggingface_hub',
    'TORCH_HOME': 'torch',
    'AWS_ACCESS_KEY_ID': 'boto3',
    'AWS_SECRET_ACCESS_KEY': 'boto3',
    'AWS_PROFILE': 'boto3',
}


@lru_cache(maxsize=None)
def package_folder():
    """The ``brainscore`` source folder: the one beside ``tests/``, else the installed one; None without both."""
    if (ROOT / 'brainscore' / '__init__.py').is_file():
        return ROOT / 'brainscore'
    try:
        folder = Path(metadata.distribution('brainscore').locate_file('brainscore'))
    except metadata.PackageNotFoundError:
        return None
    return folder if (folder / '__init__.py').is_file() else None


def sources():
    folder = package_folder()
    if folder is None:
        pytest.fail(f'No brainscore source beside {ROOT / "tests"} and no installed brainscore distribution '
                    f'that holds its source: the scan would read no file')
    paths = sorted(folder.rglob('*.py'))
    if not paths:
        pytest.fail(f'No Python file in {folder}: the scan would read no file')
    for path in paths:
        relative = Path('brainscore') / path.relative_to(folder)
        if relative.parts[1] == 'validation' or path.name.startswith('test') or path.name == 'conftest.py':
            continue
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', SyntaxWarning)     # hmax/helpers/hmax.py has an invalid escape
            yield relative.as_posix(), ast.parse(path.read_text(encoding='utf-8'))


def os_imports(tree) -> dict:
    """The local names of ``environ`` and ``getenv`` imported from ``os``: ``{local name: 'environ' | 'getenv'}``."""
    return {alias.asname or alias.name: alias.name for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module == 'os'
            for alias in node.names if alias.name in ('environ', 'getenv')}


def read_argument(node, imported: dict):
    """The expression of the name that ``node`` reads from the environment, else None."""
    def is_environ(item):
        return (isinstance(item, ast.Attribute) and item.attr == 'environ') or (
            isinstance(item, ast.Name) and imported.get(item.id) == 'environ')

    if isinstance(node, ast.Call):
        function = node.func
        if (isinstance(function, ast.Attribute) and (
                (function.attr == 'get' and is_environ(function.value)) or function.attr == 'getenv')) or (
                isinstance(function, ast.Name) and imported.get(function.id) == 'getenv'):
            if node.args:
                return node.args[0]
            return next((keyword.value for keyword in node.keywords if keyword.arg == 'key'), None)
    if isinstance(node, ast.Subscript) and is_environ(node.value) and isinstance(node.ctx, ast.Load):
        return node.slice
    if isinstance(node, ast.Compare) and any(is_environ(item) for item in node.comparators) \
            and all(isinstance(op, (ast.In, ast.NotIn)) for op in node.ops):
        return node.left
    return None


def key_names(node) -> list:
    """The strings given to the parameter ``KEY_PARAMETER``: in a call, or as the default of a function."""
    if isinstance(node, ast.Call):
        return [keyword.value for keyword in node.keywords if keyword.arg == KEY_PARAMETER]
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
        arguments = node.args
        positional = arguments.posonlyargs + arguments.args
        pairs = list(zip(positional[len(positional) - len(arguments.defaults):], arguments.defaults))
        pairs += [(argument, default) for argument, default in zip(arguments.kwonlyargs, arguments.kw_defaults)
                  if default is not None]
        return [default for argument, default in pairs if argument.arg == KEY_PARAMETER]
    return []


def module_strings(tree) -> dict:
    """The module-level names bound to one string, with or without an annotation."""
    strings = {}
    for node in tree.body:
        targets = node.targets if isinstance(node, ast.Assign) else \
            [node.target] if isinstance(node, ast.AnnAssign) and node.value is not None else []
        if targets and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            strings.update({target.id: node.value.value for target in targets if isinstance(target, ast.Name)})
    return strings


def reads_in(relative: str, tree, named: dict, unnamed: set):
    """Add the reads of one module to ``named`` (``{name: first place}``) and ``unnamed`` (``{(file, function)}``)."""
    strings, imported = module_strings(tree), os_imports(tree)

    def name_of(argument):
        if isinstance(argument, ast.Constant) and isinstance(argument.value, str):
            return argument.value
        if isinstance(argument, ast.Name) and argument.id in strings:
            return strings[argument.id]
        return None

    def visit(node, scope):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            scope = f'{scope}.{node.name}' if scope else node.name
        argument = read_argument(node, imported)
        if argument is not None:
            name = name_of(argument)
            if name is None:
                unnamed.add((relative, scope))
            else:
                named.setdefault(name, f'{relative}:{node.lineno}')
        for value in key_names(node):
            name = name_of(value)
            if name is not None:
                named.setdefault(name, f'{relative}:{value.lineno}')
        for child in ast.iter_child_nodes(node):
            visit(child, scope)
    visit(tree, '')


def reads(modules=None):
    """``({name: first place}, {(file, function)})``: the names read, and the functions with a read by no name."""
    named, unnamed = {}, set()
    for relative, tree in (sources() if modules is None else modules):
        reads_in(relative, tree, named, unnamed)
    return named, unnamed


def table_names() -> set:
    """The names in the first column of the table under ``## Environment variables``."""
    if not PAGE.is_file():
        pytest.skip(f'{PAGE} is not in this copy of the tests')
    section = PAGE.read_text(encoding='utf-8').split('## Environment variables', 1)[1].split('\n## ', 1)[0]
    rows = [line.split('|')[1] for line in section.splitlines() if line.startswith('| `')]
    return {name for row in rows for name in re.findall(r'`([^`]+)`', row)}


def test_every_variable_read_is_in_the_table():
    named, _ = reads()
    missing = {name: place for name, place in named.items()
               if name not in table_names() and name not in NOT_FOR_USERS}
    assert not missing, (f'Add each variable to the table "Environment variables" of {PAGE.relative_to(ROOT)}, '
                         f'or to NOT_FOR_USERS with its reason: {missing}')


def test_every_read_by_no_name_has_a_reason():
    _, unnamed = reads()
    assert unnamed <= set(BY_NO_NAME), (f'A read of a variable by no fixed name: name the variable, or add the '
                                    f'function to BY_NO_NAME with its reason: {sorted(unnamed - set(BY_NO_NAME))}')


def test_every_variable_read_through_another_package_is_in_the_table():
    missing = sorted(set(THROUGH_ANOTHER_PACKAGE) - table_names())
    assert not missing, f'Add each variable to the table "Environment variables" of {PAGE.relative_to(ROOT)}: {missing}'


def test_every_row_of_the_table_is_a_read():
    named, _ = reads()
    extra = sorted(table_names() - set(named) - set(THROUGH_ANOTHER_PACKAGE))
    assert not extra, (f'The table names variables that nothing reads: remove them, or add each to '
                       f'THROUGH_ANOTHER_PACKAGE with the package that reads it: {extra}')


def test_the_lists_hold_no_stale_entry():
    named, unnamed = reads()
    assert set(NOT_FOR_USERS) <= set(named)
    assert set(BY_NO_NAME) <= unnamed
    assert not set(THROUGH_ANOTHER_PACKAGE) & set(named), 'a name the library reads itself needs no entry'
    assert 'BRAINSCORE_DATA_HOME' in named and 'OPENAI_API_KEY' in named   # the check finds the reads


@pytest.mark.parametrize('source, expected_named, expected_unnamed', [
    ("import os\nos.environ.get('A')\nos.getenv('B')\nos.environ['C']\n'D' in os.environ\n",
     {'A', 'B', 'C', 'D'}, set()),
    ("from os import environ\nenviron.get('A')\nenviron['B']\n", {'A', 'B'}, set()),
    ("from os import environ as env, getenv\nenv.get('A')\ngetenv('B')\n", {'A', 'B'}, set()),
    ("import os\nos.getenv(key='A')\nos.environ.get(key='B', default='x')\n", {'A', 'B'}, set()),
    ("import os\nNAME = 'A'\nOTHER: str = 'B'\nos.getenv(NAME)\nos.environ[OTHER]\n", {'A', 'B'}, set()),
    ("import os\ndef f(name):\n    return os.getenv(name)\n", set(), {('m.py', 'f')}),
    ("def f(example='FAKE_API_KEY'):\n    pass\ng(example='OTHER_API_KEY')\nx = 'THIRD_API_KEY'\n", set(), set()),
    ("def f(api_key_env='A_API_KEY'):\n    pass\nf(api_key_env='B_API_KEY')\n", {'A_API_KEY', 'B_API_KEY'}, set()),
    ("environ = {}\nenviron.get('A')\n", set(), set()),
])
def test_the_scanner_on_source_text(source, expected_named, expected_unnamed):
    named, unnamed = reads([('m.py', ast.parse(source))])
    assert set(named) == expected_named and unnamed == expected_unnamed

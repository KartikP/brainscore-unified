"""Every environment variable that ``brainscore/`` reads by name is in the table of the install page, or in
``NOT_FOR_USERS`` with its reason. Validation code and test files are not read. A read whose name is not a
string in the module (a loop over a tuple, a parameter) is allowed only in a function of ``BY_NO_NAME``,
with its reason. No import of the library: the check reads the source."""
import ast
import re
import warnings
from pathlib import Path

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
        'the key name is a parameter; each ``*_API_KEY`` string is counted as a read (KEY_NAME)',
}
# A key name given as a parameter (``api_key_env='OPENAI_API_KEY'``): each string of this form is a read.
KEY_NAME = re.compile(r'[A-Z][A-Z0-9_]*_API_KEY')


def sources():
    for path in sorted((ROOT / 'brainscore').rglob('*.py')):
        relative = path.relative_to(ROOT)
        if relative.parts[1] == 'validation' or path.name.startswith('test') or path.name == 'conftest.py':
            continue
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', SyntaxWarning)     # hmax/helpers/hmax.py has an invalid escape
            yield relative.as_posix(), ast.parse(path.read_text(encoding='utf-8'))


def is_environ(node) -> bool:
    return isinstance(node, ast.Attribute) and node.attr == 'environ'


def read_argument(node):
    """The expression of the name that ``node`` reads from the environment, else None."""
    if isinstance(node, ast.Call) and node.args:
        function = node.func
        if isinstance(function, ast.Attribute) and (
                (function.attr == 'get' and is_environ(function.value)) or function.attr == 'getenv'):
            return node.args[0]
    if isinstance(node, ast.Subscript) and is_environ(node.value) and isinstance(node.ctx, ast.Load):
        return node.slice
    if isinstance(node, ast.Compare) and any(is_environ(item) for item in node.comparators) \
            and all(isinstance(op, (ast.In, ast.NotIn)) for op in node.ops):
        return node.left
    return None


def module_strings(tree) -> dict:
    """The module-level names bound to one string."""
    return {target.id: node.value.value for node in tree.body if isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)
            for target in node.targets if isinstance(target, ast.Name)}


def reads():
    """``({name: first place}, {(file, function)})``: the names read, and the functions with a read by no name."""
    named, unnamed = {}, set()
    for relative, tree in sources():
        strings = module_strings(tree)

        def visit(node, scope):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                scope = f'{scope}.{node.name}' if scope else node.name
            argument = read_argument(node)
            if argument is not None:
                if isinstance(argument, ast.Constant) and isinstance(argument.value, str):
                    named.setdefault(argument.value, f'{relative}:{node.lineno}')
                elif isinstance(argument, ast.Name) and argument.id in strings:
                    named.setdefault(strings[argument.id], f'{relative}:{node.lineno}')
                else:
                    unnamed.add((relative, scope))
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and KEY_NAME.fullmatch(node.value):
                named.setdefault(node.value, f'{relative}:{node.lineno}')
            for child in ast.iter_child_nodes(node):
                visit(child, scope)
        visit(tree, '')
    return named, unnamed


def table_names() -> set:
    """The names in the first column of the table under ``## Environment variables``."""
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


def test_the_lists_hold_no_stale_entry():
    named, unnamed = reads()
    assert set(NOT_FOR_USERS) <= set(named)
    assert set(BY_NO_NAME) <= unnamed
    assert 'BRAINSCORE_DATA_HOME' in named and 'OPENAI_API_KEY' in named   # the check finds the reads

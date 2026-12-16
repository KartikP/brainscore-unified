"""The plugin folders and plugin Python files that a list of changed files touches (the plugin lint workflow).

    git diff -z --name-only --no-renames <base>...HEAD | python -I tools/changed_plugins.py folders|files [--all]

Reads repository paths from standard input, each ended by a NUL byte, and writes the plugin folders
(``brainscore/<kind>/<name>``) or the plugin ``.py`` files the paths touch, each ended by a NUL byte, so
that no file name is ever read by a shell. Deleted paths and both paths of a move are given too: a folder
that still exists is read (a deleted ``test.py`` is a finding), a file that no longer exists is not. A
plugin folder exists in the checkout, has an ``__init__.py`` and its name does not start with ``_`` or
``.`` (the folders that ``python -m brainscore.lint`` reads with no argument). With ``--all``, or when a
path that changes what the linters find (``FULL``) changed, it writes every plugin folder, or every
``.py`` file of every plugin folder. It uses only the standard library: it runs
before any install.
"""
import sys
from pathlib import Path

# Equal to brainscore.validation.source_checks.KINDS (a test checks); kept here so that no install is needed.
KINDS = ('benchmarks', 'models', 'data', 'metrics', 'experiments', 'harnesses', 'tools')
# A change of one of these files can change the findings of every plugin.
FULL = ('brainscore/lint.py', 'brainscore/validation/source_checks.py', 'install/peer-revisions.json',
        'pyproject.toml', 'tools/changed_plugins.py', '.github/workflows/plugin-lint.yml')


def plugin_folder(path, root):
    """The plugin folder ``brainscore/<kind>/<name>`` of the repository path ``path``, or None."""
    parts = Path(path).parts
    if len(parts) < 4 or parts[0] != 'brainscore' or parts[1] not in KINDS or parts[2].startswith(('_', '.')):
        return None
    folder = Path(*parts[:3])
    return folder.as_posix() if (root / folder / '__init__.py').is_file() else None


def all_folders(root):
    return sorted(folder.relative_to(root).as_posix() for kind in KINDS
                  for folder in (root / 'brainscore' / kind).glob('*/')
                  if (folder / '__init__.py').is_file() and not folder.name.startswith(('_', '.')))


def changed(paths, root, what, everything=False):
    """The plugin folders (``what='folders'``) or plugin ``.py`` files (``what='files'``) that the changed
    repository paths ``paths`` touch, sorted; all of them when ``everything`` or a ``FULL`` path changed."""
    if everything or any(path in FULL for path in paths):
        folders = all_folders(root)
        if what == 'folders':
            return folders
        return sorted(path.relative_to(root).as_posix() for folder in folders
                      for path in (root / folder).rglob('*.py'))
    if what == 'folders':
        return sorted({folder for path in paths if (folder := plugin_folder(path, root))})
    return sorted({path for path in paths if path.endswith('.py') and plugin_folder(path, root)
                   and (root / path).is_file()})


def main(argv):
    if not argv or argv[0] not in ('folders', 'files') or set(argv[1:]) - {'--all'}:
        sys.exit(__doc__.strip().splitlines()[2].strip())
    paths = [path for path in sys.stdin.buffer.read().decode('utf-8', 'surrogateescape').split('\0') if path]
    root = Path(__file__).resolve().parent.parent
    for line in changed(paths, root, argv[0], everything='--all' in argv[1:]):
        sys.stdout.buffer.write(line.encode('utf-8', 'surrogateescape') + b'\0')


if __name__ == '__main__':
    main(sys.argv[1:])

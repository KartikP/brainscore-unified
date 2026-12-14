"""Every build command in the distributed texts names a data identifier, and a folder of a build is named only as a
folder.

A build command is ``python -m brainscore.data package <x>``, ``python -m brainscore.data <x>`` or
``package_data('<x>'``. ``<x>`` must be a key of ``data_builder_registry``, the placeholder ``<data identifier>``,
or a name that an example of ``docs/`` or ``templates/`` registers itself (``data_builder_registry['MyStudy2026']``).
The folder of a build on the disk (``DataBuilder.folder``) that is not a data identifier may stand in a path or a
module name (``packaged/lahner2024-motion``, ``brainscore.data.ewok``), or on a line that says ``folder``; elsewhere
it reads as a public name, which it is not.

The texts: ``README.md``, ``EXTENDING.md``, each file of ``docs/`` and ``templates/``, each ``README.md`` under
``brainscore/``, and the texts that ``DataBuilder`` makes for each data identifier (the README block, the
missing-source error of ``package_data``, and the listing with its build commands). Like ``test_document_links.py``, the files are the
tracked files of a checkout with ``.git``, else the files that the copy holds: the installed copy of the tests holds
``docs`` and ``templates`` but not the ``brainscore/`` source.
"""
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SKIPPED_FOLDERS = {'.git', '.venv', 'venv', 'node_modules', 'build', 'dist', '__pycache__', '.pytest_cache'}
SUFFIXES = ('.md', '.py', '.ipynb', '.txt')
SOURCE_CHECKOUT = (ROOT / '.git').exists() or (ROOT / 'brainscore' / 'data' / '__init__.py').is_file()

COMMAND = re.compile(r"python -m brainscore\.data(?: package)? ([^\s`'\"()\[\],;]+)"
                     r"|package_data\(\s*['\"]([^'\"]+)['\"]")
PLACEHOLDER = '<data identifier>'
EXAMPLE = re.compile(r"(?:data_builder_registry|data_registry|stimulus_set_registry)\[['\"]([^'\"]+)['\"]\]")


def _distributed(path: Path) -> bool:
    parts = path.parts
    return (path.suffix in SUFFIXES and not SKIPPED_FOLDERS & set(parts)
            and (str(path) in ('README.md', 'EXTENDING.md') or parts[0] in ('docs', 'templates')
                 or (parts[0] == 'brainscore' and path.name == 'README.md')))


def documents() -> list:
    """The distributed texts that this copy holds, relative to the root."""
    if (ROOT / '.git').exists():
        listed = subprocess.run(['git', 'ls-files', '-z'], cwd=ROOT, check=True,
                                capture_output=True, text=True).stdout.split('\0')
        paths = (Path(name) for name in listed if name)
    else:
        paths = (path.relative_to(ROOT) for path in ROOT.rglob('*') if path.is_file())
    return sorted(path for path in paths if _distributed(path) and (ROOT / path).is_file())


def commands(text: str):
    """``(line number, x)`` of each build command of ``text``; a placeholder in angle brackets is read whole."""
    text = text.replace(PLACEHOLDER, '\0')
    for match in COMMAND.finditer(text):
        named = (match.group(1) or match.group(2)).replace('\0', PLACEHOLDER)
        if named.startswith('<') and not named.endswith('>'):          # ``<other words>`` split at a space
            named = text[match.start(1):].split('>', 1)[0] + '>'
        yield text.count('\n', 0, match.start()) + 1, named


def misplaced_folders(text: str, folders: set):
    """``(line number, folder)`` of each folder of a build that ``text`` names outside a path, a module name or a
    line that says ``folder``."""
    if not folders:
        return
    word = re.compile(r'(?<![\w./-])(' + '|'.join(map(re.escape, sorted(folders, key=len, reverse=True)))
                      + r')(?![\w/-]|\.\w)')
    for number, line in enumerate(text.splitlines(), 1):
        if 'folder' not in line:
            yield from ((number, match.group(1)) for match in word.finditer(line))


def problems(name: str, text: str, identifiers: set, examples: set, folders: set) -> list:
    found = [f'{name}:{number}: {named!r} is not a data identifier; a build command takes one'
             for number, named in commands(text)
             if named not in identifiers | examples and named != PLACEHOLDER]
    found += [f'{name}:{number}: {folder!r} is the folder of a build, not a data identifier; name the data '
              'identifier, or say that it is a folder' for number, folder in misplaced_folders(text, folders)]
    return found


def builder_texts(builders: dict, absent: Path) -> dict:
    """The texts that the builders make: each README block, the missing-source error of each build that reads a
    source folder (``package_data`` with an ``absent`` source), and the listing."""
    from brainscore.data import package_data
    from brainscore.data.local import LocalDataMissing
    from brainscore.data.packaging import listing
    texts = {'listing()': listing()}
    for key, builder in builders.items():
        texts[f'DataBuilder.readme({key!r})'] = builder.readme(key)
        if builder.build and not builder.cannot and not builder.fetches:
            with pytest.raises(LocalDataMissing) as missing:
                package_data(key, source=absent)
            texts[f'package_data({key!r}) with no source'] = str(missing.value)
    return texts


@pytest.fixture
def homes(tmp_path, monkeypatch):
    monkeypatch.setenv('BRAINSCORE_DATA_HOME', str(tmp_path / 'data'))
    monkeypatch.setenv('BRAINIO_HOME', str(tmp_path / 'brainio'))


def test_each_build_command_and_folder_in_the_distributed_texts_and_the_builder_texts(homes, tmp_path):
    from brainscore import data_builder_registry
    pages = documents()
    if not SOURCE_CHECKOUT and not pages:
        pytest.skip('this copy of the tests holds none of the distributed texts')
    texts = {str(page): (ROOT / page).read_text(encoding='utf-8') for page in pages}
    builders = {key: data_builder_registry[key]() for key in sorted(data_builder_registry)}
    identifiers = set(builders)
    folders = {builder.folder for builder in builders.values()} - {''} - identifiers
    examples = {named for page, text in texts.items() if page.split('/')[0] in ('docs', 'templates')
                for named in EXAMPLE.findall(text)}
    texts.update(builder_texts(builders, tmp_path / 'absent'))
    read = sum(1 for text in texts.values() for _ in commands(text))
    if SOURCE_CHECKOUT:
        assert {'README.md', 'docs/guides/data.md'} <= set(texts) and any(
            page.startswith('brainscore/') for page in texts), 'the check reads no distributed text in this checkout'
        assert read > 20, f'the check finds only {read} build commands; the pattern no longer reads the texts'
        assert any(name.endswith('with no source') for name in texts), 'the check reads no missing-source error'
    found = [problem for name, text in texts.items()
             for problem in problems(name, text, identifiers, examples, folders)]
    assert not found, '\n'.join(found)


def test_a_command_with_a_folder_an_old_name_or_another_placeholder_is_found():
    text = ("Run `python -m brainscore.data package lebel2023` or `python -m brainscore.data package <name>`.\n"
            "package_data('cneuromod-mario', part='sub-01')  # good\n"
            "python -m brainscore.data                       # the listing, no name\n"
            "`python -m brainscore.data package <data identifier>` and package_data('MyStudy2026')\n"
            "Build the motion data (`lahner2024-motion`) from OpenNeuro.\n"
            "It reads the folder `lahner2024-motion`, in packaged/lahner2024-motion, with brainscore.data.lebel2023.\n")
    found = problems('page', text, identifiers={'cneuromod-mario'}, examples={'MyStudy2026'},
                     folders={'lebel2023', 'lahner2024-motion'})
    assert [line.split(': ', 1)[0] for line in found] == ['page:1', 'page:1', 'page:1', 'page:5']
    assert "'lebel2023' is not" in found[0] and "'<name>' is not" in found[1]
    assert "'lebel2023' is the folder" in found[2] and "'lahner2024-motion' is the folder" in found[3]

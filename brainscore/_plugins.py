"""How brainscore finds its plugins: the plugin folders of each kind (``data``, ``metrics``, ``benchmarks``,
``models``, ``tools``) in brainscore and in each package of the entry point group ``brainscore.plugins``, the
identifiers on their registry lines (read without an import), and the import of a plugin folder."""
import ast
import importlib
import importlib.util
import os
import re
import shlex
import sys
from pathlib import Path
from typing import Dict

from ._load_errors import LoadError, _module_name


_KIND_FOLDERS = ('data', 'metrics', 'benchmarks', 'models', 'tools')


_ENTRY_POINT_GROUP = 'brainscore.plugins'
_outside_packages = None        # read on the first request, not at import


def _plugin_packages() -> tuple:
    """``'brainscore'``, then each package that names itself in the entry point group ``brainscore.plugins``
    (``[project.entry-points."brainscore.plugins"]``, ``my_lab = "my_lab"`` in its ``pyproject.toml``). Only the
    installed metadata is read: no package is imported."""
    global _outside_packages
    if _outside_packages is None:
        from importlib.metadata import entry_points
        named = (point.value.partition(':')[0].strip() for point in entry_points(group=_ENTRY_POINT_GROUP))
        _outside_packages = tuple(dict.fromkeys(name for name in named if name and name != 'brainscore'))
    return ('brainscore',) + _outside_packages


def _missing_package(package: str) -> 'LoadError':
    return LoadError(f"the package '{package}' names itself in the entry point group {_ENTRY_POINT_GROUP}, but "
                     f"Python finds no package '{package}'. An entry point names a top-level package name (no dot). "
                     f"Install it in this environment, or uninstall the distribution that names it.")


def _in_two_packages(key: str, folder: str, owners: list) -> 'LoadError':
    return LoadError(f"'{key}' is registered in more than one package: "
                     + ', '.join(f'{package}/{folder}/{plugin}' for package, plugin in owners)
                     + '. Use a new identifier in one of them.')


def _check_one_package_each(registry: '_Registry') -> None:
    """Raise the ``LoadError`` of a load for the first identifier that is on a registry line of two packages, so
    that a listing shows no single row for it."""
    for key, owners in sorted(_clashes(registry, _owners(registry._packages(), registry._folder,
                                                         registry._name)).items()):
        raise _in_two_packages(key, registry._folder, owners)


def _clashes(registry: '_Registry', owners: Dict[str, list]) -> Dict[str, list]:
    """The entries of ``owners`` (``{identifier: [(package, plugin folder), ...]}``) on a registry line of two
    packages, with the plugin folders of the domain packages of ``registry`` (brainscore_vision,
    brainscore_language) added for an identifier of an outside package: the outside one would hide the domain one.
    Brainscore itself may register a domain identifier again."""
    outside = {key for key, found in owners.items() if any(package != 'brainscore' for package, _ in found)}
    owners = dict(owners)
    for domain in registry._domains if outside else ():
        for key, plugins in _registered(f'brainscore_{domain}', registry._folder, registry._name).items():
            if key in outside:
                owners[key] = owners[key] + [(f'brainscore_{domain}', plugin) for plugin in plugins]
    return {key: found for key, found in owners.items() if len({package for package, _ in found}) > 1}


def _owners(packages: tuple, folder: str, registry: str) -> Dict[str, list]:
    """``{identifier: [(package, plugin folder), ...]}`` of the registry lines in the kind folder ``folder`` of
    each package of ``packages``, read without an import. A package that is not found adds nothing."""
    found: Dict[str, list] = {}
    for package in packages:
        for identifier, plugins in _registered(package, folder, registry).items():
            found.setdefault(identifier, []).extend((package, plugin) for plugin in plugins)
    return found


def _plugin_root(package: str, folder: str):
    """The kind folder ``folder`` of ``package`` (for example brainscore_vision/models), or None. Only a top-level
    package name is searched: a name with a dot is not found, because a search for it would import (run) its parent
    package."""
    if '.' in package:
        return None
    try:
        spec = importlib.util.find_spec(package)
    except (ImportError, ValueError):
        return None
    if spec is None or not spec.submodule_search_locations:
        return None
    return Path(list(spec.submodule_search_locations)[0]) / folder


def _install_command(requirements: Path) -> str:
    """The sentence that tells how to install what a plugin lists, with a command that a shell reads."""
    return f'Install the packages that the plugin lists: `pip install -r {shlex.quote(str(requirements))}`.'


def _plugin_folder(source: str, package_folders) -> 'Path | None':
    """The plugin folder of a registration source (``module.qualname`` or ``file:line``), or None.
    ``package_folders``: the kind folders (for example brainscore/models) in which it is searched."""
    path, line = source.rsplit(':', 1) if ':' in source else (None, '')
    if not line.isdigit():
        parts = source.split('.')
        names = ('.'.join(parts[:end]) for end in range(len(parts) - 1, 0, -1))       # the longest module first
        path = getattr(sys.modules.get(next((name for name in names if name in sys.modules), '')), '__file__', None)
    for root in filter(None, package_folders):
        try:
            parts = Path(path).resolve().relative_to(root.resolve()).parts
        except (TypeError, ValueError):
            continue
        if len(parts) > 1:
            return root / parts[0]
    return None


def _import_plugin(package: str, folder: str, plugin: str, registries: tuple) -> None:
    """Import one plugin folder so that it registers. A failed import removes what the folder
    registered before its error from ``registries`` (the registries of ``brainscore``) and the local
    assets, and raises ``LoadError`` with the cause."""
    from brainscore.data import local
    name = f'{package}.{folder}.{plugin}'
    assets = set(dict.keys(local.REGISTRY))
    try:
        importlib.import_module(name)
    except Exception as error:
        directory = _plugin_root(package, folder) / plugin
        for asset in set(dict.keys(local.REGISTRY)) - assets:      # the local assets it declared
            dict.__delitem__(local.REGISTRY, asset)
        # The source of an entry is a factory of the folder, or a registering statement in a file of it.
        for registry in registries:
            for key, source in list(registry._sources.items()):
                if source.startswith((f'{name}.', f'{directory}{os.sep}')):
                    dict.__delitem__(registry, key)     # a rollback, not a key deleted on purpose
                    registry._sources.pop(key, None)
        requirements = directory / 'requirements.txt'
        module = _module_name(error) if isinstance(error, ModuleNotFoundError) else None
        if isinstance(error, ModuleNotFoundError) and requirements.is_file():
            # Nothing installs the requirements of a plugin of brainscore or of an outside package at its load.
            package = f"the package '{module}'" if module else 'a package (the error above names it)'
            raise LoadError(f'the plugin {name} failed to import: it needs {package}, '
                            f'which is not installed; nothing it registers is loaded. '
                            f'{_install_command(requirements)}') from error
        # No text of the error is copied, also not of a LoadError, which an outside plugin can raise with any text. An
        # identifier of two packages, which stops an import too, is found again in the registry lines.
        clash = next((_in_two_packages(key, folder, owners) for registry in registries if registry._folder == folder
                      for key, owners in _clashes(registry, _owners(registry._packages(), folder, registry._name)).items()
                      if (package, plugin) in owners), None) if isinstance(error, LoadError) else None
        text = str(clash) if clash else f"No module named '{module}'" if module else ''
        reason = type(error).__name__ + (f': {text}' if text else '')
        raise LoadError(f'the plugin {name} failed to import ({reason}); '
                        f'nothing it registers is loaded. Repair its import: run '
                        f'`python -c "import {name}"` to see the error.') from error


def _import_plugins(*folders: str, package: str = 'brainscore', registries: tuple) -> None:
    """Import every plugin folder of the kind folders ``folders`` (all kinds when none is
    named), so that every registry holds every registration. The one way a test or a tool
    sees whole registries. Every folder is tried; then one ``LoadError`` names each folder that
    failed, with its cause.

    A plugin is a folder with an ``__init__.py`` whose name does not start with ``_`` or ``.``;
    a plain module (a shared helper) is not imported. ``registries``: as for ``_import_plugin``.
    """
    failures = []
    if _plugin_root(package, '') is None:
        raise _missing_package(package)
    for folder in folders or _KIND_FOLDERS:
        for init in sorted(_plugin_root(package, folder).glob('*/__init__.py')):
            if not init.parent.name.startswith(('_', '.')):
                try:
                    _import_plugin(package, folder, init.parent.name, registries)
                except LoadError as error:
                    failures.append(error)
    if failures:
        raise LoadError(' '.join(str(error) for error in failures)) from failures[0]


def _registered(package: str, folder: str, registry: str) -> Dict[str, list]:
    """``{identifier: [plugin folder, ...]}`` for each registry line with a literal identifier
    (``registry['<identifier>']``, either quote) in the ``__init__.py`` files of the plugin
    folders of ``package/folder``, read without importing them, as core's plugin loader finds
    them. The one text search of unified, brainscore_vision and brainscore_language."""
    root = _plugin_root(package, folder)
    if root is None:
        return {}
    found: Dict[str, list] = {}
    for init in sorted(root.glob('*/__init__.py')):
        if not init.parent.name.startswith(('_', '.')):
            for identifier in _registry_lines(init.read_text(encoding='utf-8', errors='replace'), registry):
                if init.parent.name not in found.setdefault(identifier, []):
                    found[identifier].append(init.parent.name)
    return found


def _registry_lines(text: str, registry: str) -> list:
    """The literal identifiers of the assignments ``registry['<identifier>'] = ...`` in a file's
    code (comments and text are not code). A file that does not parse is read as text, so a
    broken plugin still claims its identifiers and its error is raised when one is asked for."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return re.findall(r'\b' + registry + r"""\[\s*['"]([^'"]+)['"]\s*\]""", text)
    return [target.slice.value for node in ast.walk(tree) if isinstance(node, (ast.Assign, ast.AnnAssign))
            for target in (node.targets if isinstance(node, ast.Assign) else [node.target])
            if isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name)
            and target.value.id == registry and isinstance(target.slice, ast.Constant)
            and isinstance(target.slice.value, str)]


def _outside_identifiers(package: str, registry: '_Registry') -> set:
    """The identifiers on the registry lines of the outside package ``package``; ``LoadError`` when it is not
    found."""
    if _plugin_root(package, '') is None:
        raise _missing_package(package)
    return set(_registered(package, registry._folder, registry._name))

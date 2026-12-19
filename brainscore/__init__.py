"""
Brain-Score Unified — single package for multimodal model evaluation.

Provides unified load_model, load_benchmark, and score functions that work
across all modalities. New models and benchmarks that comply with the
Subject/BrainScoreModel interface are registered here. Legacy models
in brainscore_vision and brainscore_language are accessible via fallback
registry lookup.
"""

import logging
from importlib.metadata import PackageNotFoundError as _PackageNotFoundError, version as _version
from pathlib import Path
from brainscore_core.plugin_management.import_plugin import PluginNotFoundError
from typing import Dict, Any, Callable, Optional

from .brainscore_model import BrainScoreModel
from ._declared import declares
from ._marks import rowwise
from .selection import (
    CompositeSelector, FunctionalSelection, IndexSelection, LayerSelector,
    RandomSelection, UnitSelection, UnitSelector,
)
from brainscore_core.contract import Subject
from brainscore_core.benchmarks import Benchmark
from brainscore_core.metrics import Metric, Score

__all__ = [
    'model_registry', 'benchmark_registry', 'metric_registry', 'data_registry', 'stimulus_set_registry',
    'data_builder_registry', 'tool_registry', 'LoadError', 'list_models', 'list_benchmarks', 'list_metrics',
    'list_data', 'list_tools',
    'load_model', 'load_benchmark', 'load_metric', 'load_dataset', 'load_stimulus_set', 'load_tool', 'score',
    'PluginNotFoundError', 'BrainScoreModel', 'declares', 'rowwise',
    'CompositeSelector', 'FunctionalSelection', 'IndexSelection', 'LayerSelector', 'RandomSelection',
    'UnitSelection', 'UnitSelector', 'Subject', 'Benchmark', 'Metric', 'Score',
]

_logger = logging.getLogger(__name__)

try:
    __version__ = _version('brainscore')    # the version of the installed package
except _PackageNotFoundError:               # files on the path that pip did not install
    __version__ = None

class _Registry(dict):
    """A registry of one kind, filled on request, that refuses a second registration under a
    key it holds.

    ``import brainscore`` imports no plugin folder. A key that is asked for (``registry[key]``,
    ``key in registry``, ``registry.get(key)``) imports the one plugin folder whose
    ``__init__.py`` has the registry line ``<registry>['<key>']`` (the text search of
    ``_registered``), as brainscore_vision finds a plugin; a key on no line imports nothing.
    Every plugin folder writes each identifier on such a line. Reading
    the whole registry (iteration, ``keys``, ``items``, ``values``, ``len``) imports every plugin
    folder of its kind first, so it sees every registration; ``_import_plugins()`` imports
    every plugin folder of every kind. The same search covers the kind folders of each package that
    names itself in the entry point group ``brainscore.plugins`` (``_plugin_packages``), brainscore
    first; an identifier on a line of two packages raises ``LoadError`` that names both, also when one is an
    outside package and the other is in ``domains`` (brainscore_vision, brainscore_language), whose identifier the
    outside one would hide. A
    registration from another package also arrives when that package is imported. A plugin folder that fails to import raises ``LoadError`` with the
    cause when it is imported; nothing it registered stays.

    A replaced factory would silently change what is scored under that name,
    so a second assignment from another source raises and names both sources.
    The same source again (a module imported a second time) replaces quietly. Remove the entry
    first (``del registry[key]``) to replace it on purpose, as a test does. A registration from
    outside the plugin folder that has the key on its line imports that folder first, so the
    second registration is refused also before the folder was asked for. A registration from
    outside the package brainscore (a script, a notebook, another package) of an identifier on a
    registry line of ``domains`` raises and names both, as it would hide that plugin; only such a
    registration searches the domain folders. Brainscore itself may register a domain identifier again.
    """

    def __init__(self, name: str, folder: str, package: str = 'brainscore', domains: tuple = ()) -> None:
        super().__init__()
        self._sources: Dict[str, str] = {}
        self._name, self._folder, self._package, self._domains = name, folder, package, domains
        self._deleted: set = set()          # keys deleted on purpose: no error when asked again
        self._complete = False

    def _request(self, key, registering: bool = False) -> None:
        """Import the plugin folder that registers ``key``, when the registry does not hold it.
        ``registering``: the key is being registered (perhaps by that folder, while it imports)."""
        if not isinstance(key, str) or dict.__contains__(self, key):
            return
        owners = _owners(self._packages(), self._folder, self._name).get(key)
        if owners is None:
            return
        for clash in _clashes(self, {key: owners}).values():
            raise _in_two_packages(key, self._folder, clash)
        if len(owners) > 1:
            raise LoadError(f"'{key}' is registered by more than one plugin folder of "
                            f"{owners[0][0]}/{self._folder}: {', '.join(plugin for _, plugin in owners)}. "
                            f"Use a new identifier in one of them.")
        package, plugin = owners[0]
        _import_plugin(package, self._folder, plugin)
        if not dict.__contains__(self, key) and key not in self._deleted and not registering:
            raise LoadError(f"{package}/{self._folder}/{plugin}/__init__.py has the line "
                            f"{self._name}['{key}'] but its import registered no '{key}'. Write the "
                            f"registry line at the top level of that file.")

    def _packages(self) -> tuple:
        """The packages whose kind folder this registry searches: brainscore and the outside packages."""
        return _plugin_packages() if self._package == 'brainscore' else (self._package,)

    def _import_all(self) -> None:
        if not self._complete:
            failures = []
            for package in self._packages():        # brainscore first; a failure of one stops no other
                try:
                    _import_plugins(self._folder, package=package)
                except LoadError as error:
                    failures.append(error)
            if failures:
                raise LoadError(' '.join(str(error) for error in failures)) from failures[0]
            self._complete = True

    def __missing__(self, key):
        self._request(key)
        if dict.__contains__(self, key):
            return dict.__getitem__(self, key)
        raise KeyError(key)

    def __contains__(self, key) -> bool:
        self._request(key)
        return dict.__contains__(self, key)

    def get(self, key, default=None):
        return self[key] if key in self else default

    def __iter__(self):
        self._import_all()
        return dict.__iter__(self)

    def __len__(self) -> int:
        self._import_all()
        return dict.__len__(self)

    def keys(self):
        self._import_all()
        return dict.keys(self)

    def items(self):
        self._import_all()
        return dict.items(self)

    def values(self):
        self._import_all()
        return dict.values(self)

    def copy(self) -> dict:
        self._import_all()
        return dict(dict.items(self))

    def __eq__(self, other) -> bool:
        self._import_all()
        return dict.__eq__(self, other)

    __hash__ = None

    def __or__(self, other) -> dict:
        return {**self.copy(), **dict(other)}

    def pop(self, key, *default):
        if key not in self:
            if default:
                return default[0]
            raise KeyError(key)
        value = dict.__getitem__(self, key)
        del self[key]
        return value

    def popitem(self):
        key, value = dict.popitem(self)
        self._sources.pop(key, None)
        return key, value

    def clear(self) -> None:
        dict.clear(self)
        self._sources.clear()
        self._deleted.clear()
        self._complete = False

    @staticmethod
    def _source_of(value, frame) -> str:
        """Name the source of a registration: the factory's module and qualified
        name, or the registering statement (file and line) for a lambda."""
        name = getattr(value, '__qualname__', None)
        if name and '<lambda>' not in name and getattr(value, '__module__', None):
            return f'{value.__module__}.{name}'
        return f'{frame.f_code.co_filename}:{frame.f_lineno}'

    def _register(self, key, value, frame) -> None:
        source = self._source_of(value, frame)
        self._request(key, registering=True)    # the folder whose line names the key registers first
        module = frame.f_globals.get('__name__', '')
        if (self._domains and isinstance(key, str) and not dict.__contains__(self, key)
                and key not in self._deleted and module != 'brainscore' and not module.startswith('brainscore.')):
            domain = [f'brainscore_{name}/{self._folder}/{plugin}' for name in self._domains
                      for plugin in _registered(f'brainscore_{name}', self._folder, self._name).get(key, ())]
            if domain:
                raise ValueError(f'{key!r} is already registered in {", ".join(domain)}; a registration '
                                 f'(by {source}) would hide it. Use another identifier.')
        if dict.__contains__(self, key) and self._sources.get(key) != source:
            raise ValueError(
                f'{key!r} is already registered (by {self._sources.get(key, "unknown")}); '
                f'a second registration (by {source}) would silently replace it. '
                f'Use a new identifier.')
        super().__setitem__(key, value)       # the same source again (a re-import) replaces quietly
        self._sources[key] = source
        self._deleted.discard(key)

    def __setitem__(self, key, value) -> None:
        import sys
        self._register(key, value, sys._getframe(1))

    def update(self, *args, **kwargs) -> None:
        import sys
        frame = sys._getframe(1)
        for key, value in dict(*args, **kwargs).items():
            self._register(key, value, frame)

    def setdefault(self, key, default=None):
        import sys
        if key not in self:
            self._register(key, default, sys._getframe(1))
        return self[key]

    def __ior__(self, other):
        import sys
        frame = sys._getframe(1)
        for key, value in dict(other).items():
            self._register(key, value, frame)
        return self

    def __delitem__(self, key) -> None:
        super().__delitem__(key)
        self._sources.pop(key, None)
        self._deleted.add(key)


# Every plugin folder writes each identifier on a literal registry line (checked by
# tests/test_package/test_plugin_registrations.py).
# ``domains``: the packages brainscore_<domain> whose registry of the same name the loader falls back to.
model_registry: Dict[str, Callable[[], Subject]] = _Registry('model_registry', 'models', domains=('vision', 'language'))
benchmark_registry: Dict[str, Callable[[], Benchmark]] = _Registry('benchmark_registry', 'benchmarks',
                                                                   domains=('vision', 'language'))
metric_registry: Dict[str, Callable[[], Metric]] = _Registry('metric_registry', 'metrics', domains=('vision',))
data_registry: Dict[str, Callable[..., Any]] = _Registry('data_registry', 'data', domains=('vision', 'language'))
stimulus_set_registry: Dict[str, Callable[..., Any]] = _Registry('stimulus_set_registry', 'data', domains=('vision',))
# Factories of how each data plugin is packaged from its source (``brainscore.data.DataBuilder``).
data_builder_registry: Dict[str, Callable[[], Any]] = _Registry('data_builder_registry', 'data')
# Loaders of the tools of ``load_tool``: each takes the tool's configuration and returns a fresh tool.
tool_registry: Dict[str, Callable[..., Any]] = _Registry('tool_registry', 'tools')
_REGISTRIES = (model_registry, benchmark_registry, metric_registry, data_registry,
               stimulus_set_registry, data_builder_registry, tool_registry)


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
    import importlib.util
    if '.' in package:
        return None
    try:
        spec = importlib.util.find_spec(package)
    except (ImportError, ValueError):
        return None
    if spec is None or not spec.submodule_search_locations:
        return None
    return Path(list(spec.submodule_search_locations)[0]) / folder


def _import_plugin(package: str, folder: str, plugin: str) -> None:
    """Import one plugin folder so that it registers. A failed import removes what the folder
    registered before its error and raises ``LoadError`` with the cause."""
    import importlib
    import os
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
        for registry in _REGISTRIES:
            for key, source in list(registry._sources.items()):
                if source.startswith((f'{name}.', f'{directory}{os.sep}')):
                    dict.__delitem__(registry, key)     # a rollback, not a key deleted on purpose
                    registry._sources.pop(key, None)
        raise LoadError(f'the plugin {name} failed to import ({type(error).__name__}: {error}); '
                        f'nothing it registers is loaded. Repair its import: run '
                        f'`python -c "import {name}"` to see the error.') from error


def _import_plugins(*folders: str, package: str = 'brainscore') -> None:
    """Import every plugin folder of the kind folders ``folders`` (all kinds when none is
    named), so that every registry holds every registration. The one way a test or a tool
    sees whole registries. Every folder is tried; then one ``LoadError`` names each folder that
    failed, with its cause.

    A plugin is a folder with an ``__init__.py`` whose name does not start with ``_`` or ``.``;
    a plain module (a shared helper) is not imported.
    """
    failures = []
    if _plugin_root(package, '') is None:
        raise _missing_package(package)
    for folder in folders or _KIND_FOLDERS:
        for init in sorted(_plugin_root(package, folder).glob('*/__init__.py')):
            if not init.parent.name.startswith(('_', '.')):
                try:
                    _import_plugin(package, folder, init.parent.name)
                except LoadError as error:
                    failures.append(error)
    if failures:
        raise LoadError(' '.join(str(error) for error in failures)) from failures[0]


class LoadError(RuntimeError):
    """A registered model or benchmark that cannot load here, with the reason and a next step."""


_ISSUES = {'vision': 'https://github.com/brain-score/vision/issues',
           'language': 'https://github.com/brain-score/language/issues'}
_UNIFIED_ISSUES = 'https://github.com/KartikP/brainscore-unified/issues'     # also in README.md
_GONE_STATUS = {403, 404, 410}
_GONE_CODES = {'403', '404', 'NoSuchKey', 'NoSuchBucket', 'AccessDenied'}
# huggingface_hub 2 names a file that the Hub does not have RemoteEntryNotFoundError (0.36: EntryNotFoundError).
_GONE_CLASSES = {'RepositoryNotFoundError', 'EntryNotFoundError', 'RemoteEntryNotFoundError', 'RevisionNotFoundError',
                 'GatedRepoError', 'FileURLRetrievalError'}


def _chain(error):
    """``(class name, HTTP status, AWS error code)`` of an error and of each error it was raised from."""
    while error is not None:
        aws = getattr(error, 'response', None)
        yield (type(error).__name__, getattr(error, 'code', None) or getattr(aws, 'status_code', None),
               aws.get('Error', {}).get('Code') if isinstance(aws, dict) else None)
        error = error.__cause__ or error.__context__


def _gone(error) -> bool:
    """Whether an error (or one it was raised from) says a download no longer exists."""
    return any(name in _GONE_CLASSES or status in _GONE_STATUS or code in _GONE_CODES
               for name, status, code in _chain(error))


# A request to a server got no answer: an error in the chain whose class comes from a request library and names a
# connection or a timeout. The same error class of other code (a simulator or a policy server here) is not one.
# huggingface_hub 2 requests through httpx2 and httpcore2 (0.36: requests; 1.x: httpx).
_REQUEST_LIBRARIES = {'botocore', 'requests', 'urllib3', 'httpx', 'httpcore', 'httpx2', 'httpcore2', 'huggingface_hub'}


def _connection_failure(error):
    """The first error in the chain of ``error`` that says a request to a server got no answer, or None. A
    missing credential alone is not one: core's fetch tries again unsigned, and only that try needs the network."""
    while error is not None:
        kind = type(error)
        if kind.__module__.split('.')[0] in _REQUEST_LIBRARIES and ('Connect' in kind.__name__ or 'Timeout' in kind.__name__):
            return error
        error = error.__cause__ or error.__context__
    return None


def _private(error) -> bool:
    """Whether a request for a file was refused: a 403, with or without credentials. A file that the
    request reaches is public; a refused one is private. A missing credential or network with no
    refusal is not a refusal: that error stays as it is."""
    return any(status == 403 or code in ('403', 'AccessDenied') for name, status, code in _chain(error))


# The stimulus sets of a data identifier whose build does not write them: the hosted image sets of the vision
# benchmarks (the build of ``allen2022-nsd`` writes its responses).
_HOSTED_STIMULI = {'allen2022-nsd', 'allen2022-nsd-1000'}
# The stimulus sets that also read the THINGS images, which the things-images builder puts in place.
_THINGS_IMAGES = {'cneuromod-things', 'things-eeg2'}
_NO_BUILD = ("It has no local build: docs/guides/data.md names the data sets that are for the Brain-Score "
             f"organization only. Ask the Brain-Score maintainers for access: {_UNIFIED_ISSUES}")
# The assemblies that load with a stimulus set that is for the Brain-Score organization only and has no local build:
# their own build does not make them load.
_PRIVATE_STIMULI = {'Lahner2024-fMRI-timeresolved': 'BOLDMoments'}


def _local_build(identifier: str, files: str = 'neural or behavioral data', command: str | None = None,
                 domain: str = 'unified') -> str:
    """How a user builds a refused file locally: the packaging command of the data identifier ``identifier`` (or of
    the build that writes the file of a registered sha1), or that no such command exists. ``command``: the command
    that the loader names for the refused file (``--part`` for a file of one part); ``domain``: the package whose
    loader was refused."""
    if files == 'stimulus set' and identifier in _HOSTED_STIMULI:
        return _NO_BUILD
    if identifier in _PRIVATE_STIMULI:
        return (f'A local build does not make it load: it loads with the stimulus set {_PRIVATE_STIMULI[identifier]}, '
                f'which is for the Brain-Score organization only and has no local build. Ask the Brain-Score '
                f'maintainers for access: {_UNIFIED_ISSUES}')
    if identifier in data_builder_registry:
        name, builder = identifier, data_builder_registry[identifier]()
    else:
        name, builder = next(((name, factory()) for name, factory in dict.items(data_builder_registry)
                              if identifier in {Path(file).stem.removeprefix('stimulus_').removeprefix('assy_')
                                                for file in factory().sha1}), (None, None))
        if builder is None and domain in _ISSUES:
            return (f'It is for the Brain-Score organization only and has no local build. Ask the Brain-Score '
                    f'maintainers for access: {_ISSUES[domain]}')
        if builder is None:
            return ('Build it locally from the source with the packaging script of its data folder '
                    '(data_packaging/), if it has one.')
    if builder is None or not builder.build:
        return _NO_BUILD
    images = (' It also needs the THINGS images: python -m brainscore.data package things-images --accept-licence '
              'shows their licence and puts them in place.' if files == 'stimulus set' and identifier in _THINGS_IMAGES
              else '')
    accept = ' --accept-licence' if '{accept}' in builder.build else ''
    if not (command or '').startswith(f'python -m brainscore.data package {name}'):
        command = f'python -m brainscore.data package {name}{accept}'
    return (f'Build it locally with: {command} (its README.md, section Rebuild, names the source and its terms).'
            f'{images}')


class _explained:
    """Turn a known load failure into a LoadError with a readable reason and next step."""

    def __init__(self, identifier, domain, files):
        self.identifier, self.domain, self.files = identifier, domain, files

    def __enter__(self):
        return self

    def __exit__(self, kind, error, traceback):
        if error is None or isinstance(error, (PluginNotFoundError, LoadError)):
            return False
        from brainscore_core.plugin_management.import_plugin import PluginDependencyError
        if isinstance(error, PluginDependencyError):
            raise LoadError(str(error)) from error
        if self.files != 'weights' and _private(error):
            raise LoadError(
                f"'{self.identifier}' can't load: the request for its {self.files} was refused "
                f"({type(error).__name__}: {str(error).splitlines()[0][:200]}), so the file is private. "
                f"{_local_build(self.identifier, self.files, getattr(error, 'command', None), self.domain)}"
            ) from error
        failure = _connection_failure(error)
        if failure is not None and not _gone(error):
            raise LoadError(   # no text of the cause, which can hold a signed address or a password
                f"'{self.identifier}' can't load: a request to a server got no answer while its {self.files} loaded "
                f"({type(failure).__name__}; the error above has the address). Next step: check the network "
                f"connection and any proxy setting (HTTPS_PROXY, HTTP_PROXY), or the server that the plugin connects "
                f"to, then load it again.") from error
        if self.domain == 'unified':        # a unified data load: only the private-data and connection texts
            return False
        if _gone(error) and 'NoCredentialsError' not in repr(error):   # no credentials: not gone
            verb = 'is' if self.files == 'stimulus set' else 'are'
            raise LoadError(
                f"'{self.identifier}' can't load: its {self.files} {verb} no longer at the address "
                f"recorded for it ({type(error).__name__}: {str(error).splitlines()[0][:200]}). "
                f"This is a problem with the {self.domain} plugin, not your setup. "
                f"Please tell a maintainer, quoting this message: {_ISSUES[self.domain]}") from error
        if isinstance(error, ModuleNotFoundError):
            raise LoadError(
                f"'{self.identifier}' needs the package '{error.name}', which is not installed. "
                f"Next step: load it with BS_INSTALL_DEPENDENCIES unset (or 'yes'), so Brain-Score "
                f"installs what the plugin lists, or install '{error.name}' yourself.") from error
        return False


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
    import ast
    import re
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return re.findall(r'\b' + registry + r"""\[\s*['"]([^'"]+)['"]\s*\]""", text)
    return [target.slice.value for node in ast.walk(tree) if isinstance(node, (ast.Assign, ast.AnnAssign))
            for target in (node.targets if isinstance(node, ast.Assign) else [node.target])
            if isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name)
            and target.value.id == registry and isinstance(target.slice, ast.Constant)
            and isinstance(target.slice.value, str)]


def _listing(registry: _Registry):
    """The identifiers of the unified registry ``registry`` (those on its registry lines and
    those another package registered), of each package of the entry point group
    ``brainscore.plugins`` (its name is the source) and of the registry of the same name in each of
    its domains (brainscore_vision, brainscore_language), with no plugin import. A package of the
    group that is not found, or an identifier on a registry line of two packages, raises ``LoadError``."""
    import pandas as pd
    outside = [(identifier, package) for package in _plugin_packages()[1:]
               for identifier in sorted(_outside_identifiers(package, registry))]
    _check_one_package_each(registry)
    unified = (set(dict.keys(registry)) | set(_registered(registry._package, registry._folder, registry._name))
               ) - {identifier for identifier, _ in outside}
    rows = [(identifier, 'unified') for identifier in sorted(unified)] + outside
    for domain in registry._domains:
        rows += [(identifier, domain)
                 for identifier in _registered(f'brainscore_{domain}', registry._folder, registry._name)]
    table = pd.DataFrame(rows, columns=['identifier', 'source'])
    return table.drop_duplicates('identifier').reset_index(drop=True)    # load order: unified first


def _outside_identifiers(package: str, registry: _Registry) -> set:
    """The identifiers on the registry lines of the outside package ``package``; ``LoadError`` when it is not
    found."""
    if _plugin_root(package, '') is None:
        raise _missing_package(package)
    return set(_registered(package, registry._folder, registry._name))


def list_models():
    """Every model identifier ``load_model`` can find, as a table of ``identifier`` and ``source``
    (unified, the name of an outside package of the entry point group ``brainscore.plugins``, vision
    or language). Nothing is downloaded or imported to list them."""
    return _listing(model_registry)


def list_benchmarks():
    """Every benchmark identifier ``load_benchmark`` can find, as a table of ``identifier`` and ``source``."""
    return _listing(benchmark_registry)


def list_metrics():
    """Every metric identifier ``load_metric`` can find, as a table of ``identifier`` and ``source``
    (unified or vision)."""
    return _listing(metric_registry)


def list_data():
    """Every data identifier ``load_dataset`` and ``load_stimulus_set`` can find, and every data
    identifier that is build only, as a table of ``identifier``, ``source`` and ``loader`` (the
    function that loads it: ``load_dataset`` or ``load_stimulus_set``; ``build only``: no loader,
    ``python -m brainscore.data package <identifier>`` builds it). A data identifier of both
    loaders is on two rows."""
    import pandas as pd
    tables = [_listing(data_registry).assign(loader='load_dataset'),
              _listing(stimulus_set_registry).assign(loader='load_stimulus_set')]
    loaded = set(tables[0]['identifier']) | set(tables[1]['identifier'])
    built = _listing(data_builder_registry)
    tables.append(built[~built['identifier'].isin(loaded)].assign(loader='build only'))
    return pd.concat(tables, ignore_index=True)


def list_tools() -> tuple:
    """Every tool ``load_tool`` can find, as a sorted tuple of tool identifiers. Nothing is imported to
    list them."""
    outside = {identifier for package in _plugin_packages()[1:]
               for identifier in _outside_identifiers(package, tool_registry)}
    _check_one_package_each(tool_registry)
    return tuple(sorted(set(dict.keys(tool_registry))
                        | set(_registered(tool_registry._package, tool_registry._folder, tool_registry._name))
                        | outside))


def _not_found(kind: str, identifier: str, sources: str, folder: str, listing: str = '',
               registry: str = '', near=()) -> KeyError:
    """The one message of a loader that finds no identifier. ``registry``: the registry whose
    line registers one of your own, named in the message; ``near``: the known identifiers, of
    which the near names are named."""
    import difflib
    lower = {known.lower(): known for known in near}
    close = [lower[known] for known in sorted(lower) if identifier.lower() in known or known in identifier.lower()]
    close = list(dict.fromkeys(close + [lower[known] for known in difflib.get_close_matches(
        identifier.lower(), list(lower), n=5, cutoff=0.6)]))[:5]
    listed = (f" Near names: {', '.join(close)}." if close else '') + (f' {listing} lists them all.' if listing else '')
    own = f" Register one of your own with one line: {registry}['<identifier>'] = <loader>." if registry else ''
    return KeyError(
        f"{kind} identifier '{identifier}' not found in {sources} registries.{listed} A plugin "
        f"registers when its package is imported: a folder brainscore/{folder}/<name>/ is imported "
        f"when an identifier on a registry line of its __init__.py is asked for; a package that names "
        f"itself in the entry point group {_ENTRY_POINT_GROUP} is searched the same way, and a plugin in "
        f"another package registers when you import that package before you load it.{own}")


def load_model(model_identifier: str) -> Subject:
    """Load a model by its model identifier.

    Checks the unified registry first, then falls back to domain-specific
    registries (brainscore_vision, brainscore_language) for legacy models.
    Legacy models are auto-wrapped in their domain adapter. A model that cannot
    load for a known reason (its weights are gone, its packages conflict with
    this environment) raises ``LoadError`` saying why and what to try next.

    A name can be in the unified registry and in a domain registry (a
    brainscore_vision model registered again here with more regions). The plain
    name and ``unified/<name>`` load the unified one; ``legacy/<name>`` loads
    the one of the domain registry.
    """
    registry, _, name = model_identifier.partition('/')
    if registry == 'unified':
        if name not in model_registry:
            raise _not_found('Model', name, 'the unified', 'models', 'brainscore.list_models()')
        return _loaded_from(_unified_model(name), 'unified', name)
    if registry == 'legacy':
        model_identifier = name
    else:
        if model_identifier in model_registry:
            return _loaded_from(_unified_model(model_identifier), 'unified', model_identifier)
    for domain in ('vision', 'language'):
        try:
            with _explained(model_identifier, domain, 'weights'):
                subject = __import__(f'brainscore_{domain}',
                                     fromlist=['load_model']).load_model(model_identifier)
        except PluginNotFoundError:
            continue
        return _loaded_from(subject, domain, model_identifier)
    searched = 'vision or language' if registry == 'legacy' else 'unified, vision, or language'
    raise _not_found('Model', model_identifier, searched, 'models', 'brainscore.list_models()')


def _unified_model(name: str) -> Subject:
    """The model of the unified registration ``name``. Its ``identifier`` must be ``name``, so that the score and
    its provenance name one model; a statement of its channels must fit it."""
    from ._declared import check_loaded
    factory = model_registry[name]
    with _explained(name, 'unified', 'weights'):     # a download that does not reach the server
        subject = factory()
    identifier = getattr(subject, 'identifier', None)
    if identifier != name:
        raise LoadError(f"the registration '{name}' makes a model with the identifier '{identifier}'. Give the "
                        f"model the identifier of its registration: identifier='{name}'.")
    check_loaded(name, factory, subject)
    return subject


def load_benchmark(benchmark_identifier: str, **configuration: Any) -> Benchmark:
    """Load a benchmark by its benchmark identifier.

    Checks the unified registry first, then falls back to domain-specific
    registries. Configuration keywords are passed to unified benchmark factories.
    Domain fallbacks accept benchmark identifiers only.
    """
    from brainscore_core.compatibility import ensure_legacy_benchmark_modalities

    if benchmark_identifier in benchmark_registry:
        with _explained(benchmark_identifier, 'unified', 'data'):
            return benchmark_registry[benchmark_identifier](**configuration)

    if configuration:
        raise TypeError('Benchmark configuration is supported only by unified registry factories')

    for domain, modality in (('vision', 'vision'), ('language', 'text')):
        try:
            with _explained(benchmark_identifier, domain, 'data'):
                benchmark = __import__(f'brainscore_{domain}',
                                       fromlist=['load_benchmark']).load_benchmark(benchmark_identifier)
            return ensure_legacy_benchmark_modalities(benchmark, {modality})
        except PluginNotFoundError:
            continue
    raise _not_found('Benchmark', benchmark_identifier, 'unified, vision, or language', 'benchmarks',
                     'brainscore.list_benchmarks()')


def load_metric(metric_identifier: str, *args, **kwargs) -> Metric:
    """Load a metric by its metric identifier.

    Checks the unified registry first, then falls back to the brainscore_vision
    registry. Metric factories may take arguments (e.g. a region or n_components),
    forwarded here.
    """
    if metric_identifier in metric_registry:
        return metric_registry[metric_identifier](*args, **kwargs)

    try:
        from brainscore_vision import load_metric as load_vision_metric
        return load_vision_metric(metric_identifier, *args, **kwargs)
    except PluginNotFoundError:
        pass

    raise _not_found('Metric', metric_identifier, 'unified or vision', 'metrics',
                     'brainscore.list_metrics()')


def load_dataset(data_identifier: str, *args, **kwargs):
    """Load a dataset (DataAssembly) by its data identifier.

    Checks unified data plugins first, then falls back to the domain repos so
    ``brainscore.load_dataset`` remains the single entry point alongside
    load_model/load_benchmark/load_metric.
    """
    if data_identifier in data_registry:
        with _explained(data_identifier, 'unified', 'neural or behavioral data'):
            return data_registry[data_identifier](*args, **kwargs)

    if args or kwargs:
        raise KeyError(
            f"Data identifier '{data_identifier}' not found in the unified dataset registry; "
            "domain fallbacks do not accept loader arguments.")

    try:
        from brainscore_vision import load_dataset as _vision
        with _explained(data_identifier, 'vision', 'neural or behavioral data'):
            return _vision(data_identifier)
    except PluginNotFoundError:
        pass
    try:
        from brainscore_language import load_dataset as _language
        with _explained(data_identifier, 'language', 'neural or behavioral data'):
            return _language(data_identifier)
    except PluginNotFoundError:
        pass
    raise _not_found('Data', data_identifier, 'unified, vision, or language dataset', 'data',
                     'brainscore.list_data()')


def load_stimulus_set(data_identifier: str, *args, **kwargs):
    """Load a StimulusSet by its data identifier (unified first, then domain repos)."""
    if data_identifier in stimulus_set_registry:
        with _explained(data_identifier, 'unified', 'stimulus set'):
            return stimulus_set_registry[data_identifier](*args, **kwargs)

    if args or kwargs:
        raise KeyError(
            f"Data identifier '{data_identifier}' not found in the unified stimulus set registry; "
            "domain fallbacks do not accept loader arguments.")

    try:
        from brainscore_vision import load_stimulus_set as _vision
        with _explained(data_identifier, 'vision', 'stimulus set'):
            return _vision(data_identifier)
    except PluginNotFoundError:
        pass
    raise _not_found('Data', data_identifier, 'unified or vision stimulus set', 'data',
                     'brainscore.list_data()')


def load_tool(tool_identifier: str, **configuration: Any) -> Any:
    """Load a fresh tool by its tool identifier, with its configuration. A tool that saves its fitted
    state loads that state with ``artifact=<path>``."""
    if tool_identifier not in tool_registry:
        raise _not_found('Tool', tool_identifier, 'the unified', 'tools', 'brainscore.list_tools()',
                         'tool_registry')
    return tool_registry[tool_identifier](**configuration)


# For each subject ``load_model`` made: the registry it took it from ('unified', 'vision' or
# 'language', the sources of ``list_models()``) and the plain identifier it was asked for, so that
# a score states both also when it is given the object.
_SUBJECT_SOURCES = __import__('weakref').WeakKeyDictionary()


def _loaded_from(subject: Subject, source: str, identifier: str) -> Subject:
    try:
        _SUBJECT_SOURCES[subject] = (source, identifier)
    except TypeError:
        pass        # a subject that takes no weak reference states no source on its score
    return subject


def _stamp_subject(result, subject, asked=None, source=None) -> str:
    """Write the one statement of a score about its subject; returns the plain identifier.

    ``model_identifier``: the identifier ``load_model`` was asked for without its registry
    (``alexnet`` for ``'alexnet'``, ``'unified/alexnet'`` and ``'legacy/alexnet'``), else the
    subject's own identifier. ``asked``: the identifier ``score`` was given, when it was one.
    ``subject_source``: the registry ``load_model`` took it from, or
    ``None`` for a subject that ``brainscore.load_model`` did not make. ``source``: the registry, stated by the
    caller, for a score with no loaded subject (the N/A answer of a registration that states its channels).
    """
    try:
        known, identifier = _SUBJECT_SOURCES.get(subject, (None, None))
    except TypeError:
        known, identifier = None, None
    source = source or known
    if isinstance(asked, str):
        identifier = asked.partition('/')[2] if asked.startswith(('unified/', 'legacy/')) else asked
    identifier = identifier or _resolve_identifier(subject, 'custom-model')
    if result is not None:
        result.attrs.update(model_identifier=identifier, subject_source=source)
    return identifier


def _resolve_identifier(obj, default: str) -> str:
    """Best-effort identifier for a model/benchmark object (property or method)."""
    ident = getattr(obj, 'identifier', None)
    if callable(ident):
        try:
            ident = ident()
        except Exception:
            ident = None
    return ident or default


def _raise_gpu_out_of_memory(error: Exception, benchmark_id: str, model_id: str) -> None:
    """Raise the memory error of the memory check, from ``error``, when ``error`` is torch's GPU out-of-memory
    error. torch is not imported for this: an error of torch needs a torch that is loaded."""
    import sys
    torch = sys.modules.get('torch')
    if torch is not None and isinstance(error, getattr(torch.cuda, 'OutOfMemoryError', ())):
        from brainscore_core.memory import MemoryError as RunMemoryError
        raise RunMemoryError(
            f'The GPU ran out of memory while {benchmark_id} ran {model_id} ({error}). Next step: free the GPU of '
            'other processes (nvidia-smi lists them), run on a GPU with more memory, or run the model on the CPU.'
        ) from error


def score(model_identifier, benchmark_identifier,
          check_mem: bool = True) -> Score:
    """Score a subject on a benchmark.

    Each argument is either an identifier ``str`` — loaded from the unified
    registry (with domain fallbacks) — or an already-constructed object (a
    ``Subject`` / benchmark). Passing objects lets you score a subject you just
    built without registering it first::

        subject = BrainScoreModel('my-vlm', ...)
        score(subject, 'MajajHong2015public.IT-pls')

    then runs the benchmark on the subject.

    The score states the plain identifier of the model (``model_identifier``: ``alexnet`` for
    ``'alexnet'``, ``'unified/alexnet'``, ``'legacy/alexnet'`` and the object of each) and the
    registry ``load_model`` took it from (``subject_source``: ``'unified'``, ``'vision'`` or
    ``'language'``, as ``list_models()`` names them; ``None`` for a subject that
    ``brainscore.load_model`` did not make, also one of ``brainscore_vision.load_model``).

    An incompatible pair, known from the declarations, returns the N/A result
    before any compute (``brainscore_core.score_status.na_score``: NaN,
    ``attrs['status'] == 'N/A'``, ``reason``, ``missing_channels``). A subject that
    predicts the units of a space itself (the trait ``units:<space>``) on a benchmark
    with no direct step for that space is N/A in the same way. On an old
    benchmark, which states no requested output, a task or recording the subject
    refuses before any input of the benchmark reached it is N/A too, with the
    refusal as the reason. Any other refusal when the run starts (a subject that
    refuses a session after an input, a benchmark's own check) raises
    ``ExecutionNotFeasibleError``; a malformed declaration
    (``ValueError``) and a memory-check failure raise too. A run that gives a value
    that is not a number raises ``ValueError``, unless the score states an invalid
    result (``result_validity == 'invalid'`` with its reason).
    """
    import numpy as np
    from brainscore_core.compatibility import CompatibilityError, check_compatibility
    from brainscore_core.extraction_cache import weight_fingerprint_scope
    from brainscore_core.memory import check_memory
    from brainscore_core.score_status import na_score
    from brainscore_core.score_metadata import (
        requested_output_channels_for_score,
        stamp_score_metadata,
    )
    try:
        from brainscore_core.score_metadata import record_measures
    except ImportError as error:
        raise ImportError(
            'brainscore needs a brainscore_core with score_metadata.record_measures; '
            'install the core revision named in install/peer-revisions.json'
        ) from error

    import time as _time
    # accept either an identifier string or an already-built object
    from brainscore_core.preflight import check_cache_directory
    from ._cache_drives import check_cache_drives
    check_cache_drives()      # before the check below, which would make the folder
    check_cache_directory()
    if isinstance(benchmark_identifier, str):
        from brainscore.data.local import check_benchmark_assets
        check_benchmark_assets(benchmark_identifier)
    benchmark = (load_benchmark(benchmark_identifier)
                 if isinstance(benchmark_identifier, str) else benchmark_identifier)
    # A registration that states its channels gives the N/A answer of a refused pair before the weights load.
    from ._declared import declared_refusal
    refused = declared_refusal(model_identifier, benchmark) if isinstance(model_identifier, str) else None
    if refused is not None:
        result = na_score(refused)
        _stamp_subject(result, None, model_identifier, source='unified')
        result.attrs.update(benchmark_identifier=(
            benchmark_identifier if isinstance(benchmark_identifier, str)
            else _resolve_identifier(benchmark, 'custom-benchmark')))
        return result
    subject = (load_model(model_identifier)
               if isinstance(model_identifier, str) else model_identifier)
    model_id = _stamp_subject(None, subject, model_identifier)
    benchmark_id = (benchmark_identifier if isinstance(benchmark_identifier, str)
                    else _resolve_identifier(benchmark, 'custom-benchmark'))
    requested_channels = requested_output_channels_for_score(benchmark)

    # N/A is made before any compute (rules 5.6, 5.7): at the declaration check, and for
    # an old benchmark's task refused before any input reached the subject (below). Any
    # other refusal during the run is an error.
    try:
        compatibility = check_compatibility(subject, benchmark)
        # A subject that predicts the units of a space itself (units:<space>) on a benchmark with no direct step
        # for that space: N/A from the declarations, as a missing trait (one identifier is one path).
        from .benchmarks._voxel_benchmark import check_direct_step
        check_direct_step(subject, benchmark)
    except CompatibilityError as error:
        result = na_score(error)
        if isinstance(subject, BrainScoreModel):
            # A format a wired part derives but no statement declares: name the line to write
            # (the text of the session refusal; read from the wiring, nothing runs).
            from ._model.owners import statement_hint
            result.attrs['reason'] += statement_hint(subject, result.attrs['missing_channels'],
                                                     getattr(benchmark, 'required_traits', None) or ())
        _stamp_subject(result, subject, model_identifier)
        result.attrs.update(benchmark_identifier=benchmark_id)
        return result
    memory_check = 'not run: check_mem=False'     # recorded on the score: no silent fallback
    if check_mem:
        memory_check = check_memory(subject, benchmark)

    # A legacy domain benchmark (marked by its domain loader) receives the
    # permanent facade, which runs its calls as sessions through participate.
    from brainscore_core.legacy_facade import (
        LegacyBenchmarkFacade, declared_visual_degrees, record_replaced_answers,
        subject_for_benchmark)
    received = subject_for_benchmark(subject, benchmark,
                                     visual_degrees=declared_visual_degrees(subject))

    _t0 = _time.time()
    # A session no note names belongs to this score's subject, also when this score runs inside another.
    try:
        with weight_fingerprint_scope(), record_measures(subject=getattr(subject, 'identifier', None)) as measures:
            result = benchmark(received)
    except CompatibilityError as error:
        if not isinstance(received, LegacyBenchmarkFacade):
            raise       # a benchmark's own CompatibilityError after compute is an error
        # An old benchmark's task or recording that the subject refused before any input
        # of the benchmark reached it (the legacy facade): N/A, as at the declaration check.
        result = na_score(error)
        _stamp_subject(result, subject, model_identifier)
        result.attrs.update(benchmark_identifier=benchmark_id)
        return result
    except Exception as error:
        _raise_gpu_out_of_memory(error, benchmark_id, model_id)
        raise
    # The run must leave the subject as it found it: every intervention a session
    # of the benchmark applied is undone. Interventions the caller applied stay.
    measures.check_released(benchmark_id, model_id)
    # The same uniform answer for every stimulus (every response record states the method
    # 'uniform') gives a correlation metric terms with no variance: the value is not defined.
    # An old benchmark cannot state that, so score() states the invalid result for it.
    if (not np.isfinite(np.asarray(result, dtype=float)).all() and measures.responses
            and all(record.get('method') == 'uniform' for record in measures.responses)
            and result.attrs.get('result_validity') != 'invalid'):
        result.attrs.update(
            result_validity='invalid',
            result_validity_reason=(
                'the subject gave the same uniform answer for every stimulus; the metric '
                'compares terms that then have no variance, and that value is not defined'))
    # A value that is not a number is never a score (every benchmark, the old ones too): it is an
    # error of the run, unless the score states an invalid result with its reason.
    if (not np.isfinite(np.asarray(result, dtype=float)).all()
            and not (result.attrs.get('result_validity') == 'invalid'
                     and result.attrs.get('result_validity_reason'))):
        raise ValueError(
            f'{benchmark_id} gave {model_id} a value that is not a number '
            f'({np.asarray(result, dtype=float).tolist()}) and states no invalid result; '
            'a value that is not a number is never a score')
    result.attrs['runtime_sec'] = round(_time.time() - _t0, 2)
    _stamp_subject(result, subject, model_identifier)
    # A benchmark can supply a qualified identity for settings or data subsets.
    stamp_score_metadata(
        result,
        subject,
        requested_channels=requested_channels,
        entry_point='brainscore',
        measures=measures,
        benchmark=benchmark,
        benchmark_identifier=benchmark_id,
    )
    result.attrs['compatibility'] = compatibility.as_attrs()
    result.attrs['memory_check'] = memory_check
    record_replaced_answers(result, received)
    return result


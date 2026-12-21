"""The registry of one kind of plugin (``brainscore.model_registry`` and the six others), filled on request."""
import contextlib
import sys
from typing import Dict

from ._load_errors import LoadError
import brainscore._plugins as _plugins


def _all_registries() -> tuple:
    """The registries of brainscore, from which a plugin folder that fails to import is removed."""
    from brainscore import _REGISTRIES      # brainscore imports this module before it makes them
    return _REGISTRIES


class _Registry(dict):
    """A registry of one kind, filled on request, that refuses a second registration under a
    key it holds.

    ``import brainscore`` imports no plugin folder. A key that is asked for (``registry[key]``,
    ``key in registry``, ``registry.get(key)``) imports the one plugin folder whose
    ``__init__.py`` has the registry line ``<registry>['<key>']`` (the text search of
    ``_registered``), as brainscore_vision finds a plugin; a key on no line imports nothing.
    Every plugin folder writes each identifier on such a line. Reading
    the whole registry (iteration, ``keys``, ``items``, ``values``, ``len``) imports every plugin
    folder of its kind first, so it sees every registration; ``_plugins._import_plugins()`` imports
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
        owners = _plugins._owners(self._packages(), self._folder, self._name).get(key)
        if owners is None:
            return
        for clash in _plugins._clashes(self, {key: owners}).values():
            raise _plugins._in_two_packages(key, self._folder, clash)
        if len(owners) > 1:
            raise LoadError(f"'{key}' is registered by more than one plugin folder of "
                            f"{owners[0][0]}/{self._folder}: {', '.join(plugin for _, plugin in owners)}. "
                            f"Use a new identifier in one of them.")
        package, plugin = owners[0]
        _plugins._import_plugin(package, self._folder, plugin, _all_registries())
        if not dict.__contains__(self, key) and key not in self._deleted and not registering:
            raise LoadError(f"{package}/{self._folder}/{plugin}/__init__.py has the line "
                            f"{self._name}['{key}'] but its import registered no '{key}'. Write the "
                            f"registry line at the top level of that file.")

    @contextlib.contextmanager
    def _explains_missing_package(self, key):
        """Around a call of the factory of ``key``: a ``ModuleNotFoundError`` becomes a ``LoadError`` that names the
        package and the install command of the plugin folder that registered ``key``, when that folder has a
        ``requirements.txt``. An absent module of brainscore itself is an error of the code and stays as it is.
        Nothing installs a package at the load."""
        try:
            yield
        except ModuleNotFoundError as error:
            package = error.name or str(error)
            if package.split('.')[0] == 'brainscore':
                raise
            folder = _plugins._plugin_folder(self._sources.get(key) or '', [
                _plugins._plugin_root(package_, self._folder) for package_ in self._packages()])
            listed = folder is not None and (folder / 'requirements.txt').is_file()
            # The text of a plugin's own message (how to install a package that needs more than its name).
            own = '' if str(error).startswith('No module named') else f' {error}.'
            step = (_plugins._install_command(folder / 'requirements.txt') if listed else
                    f"Next step: install '{package.split('.')[0]}' in this environment"
                    + (f', and list it in {folder / "requirements.txt"} if the plugin is yours.' if folder else '.'))
            raise LoadError(f"'{key}' can't load: it needs the package '{package}', which is not installed.{own} "
                            f"{step}") from error

    def _packages(self) -> tuple:
        """The packages whose kind folder this registry searches: brainscore and the outside packages."""
        return _plugins._plugin_packages() if self._package == 'brainscore' else (self._package,)

    def _import_all(self) -> None:
        if not self._complete:
            failures = []
            for package in self._packages():        # brainscore first; a failure of one stops no other
                try:
                    _plugins._import_plugins(self._folder, package=package, registries=_all_registries())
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
                      for plugin in _plugins._registered(f'brainscore_{name}', self._folder, self._name).get(key, ())]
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
        self._register(key, value, sys._getframe(1))

    def update(self, *args, **kwargs) -> None:
        frame = sys._getframe(1)
        for key, value in dict(*args, **kwargs).items():
            self._register(key, value, frame)

    def setdefault(self, key, default=None):
        if key not in self:
            self._register(key, default, sys._getframe(1))
        return self[key]

    def __ior__(self, other):
        frame = sys._getframe(1)
        for key, value in dict(other).items():
            self._register(key, value, frame)
        return self

    def __delitem__(self, key) -> None:
        super().__delitem__(key)
        self._sources.pop(key, None)
        self._deleted.add(key)

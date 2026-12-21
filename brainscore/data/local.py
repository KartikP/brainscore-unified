"""Assets a user must obtain themselves, and how to convert them.

Some benchmarks cannot ship their inputs. Stimuli are usually the reason —
films, copyrighted text, face photographs — and occasionally the neural data or
an atlas carries its own agreement. Brain-Score can still *score* those
benchmarks; it just cannot hand over the bytes.

The pattern is the same every time: the user downloads something from the
provider, puts it somewhere, and a one-off script converts it into the form the
benchmark reads. What differs is the URL, the licence reason, and the command.
This module holds those three things per asset so that a missing file produces
instructions instead of a stack trace, and so a user can ask what they are
missing before starting a run rather than during one.

Each data plugin declares its own assets in its ``__init__.py``, beside its
registry lines. Plugin ``__init__`` files import no ML library, so listing the
assets (``python -m brainscore.data``) stays light. Declaring an asset::

    from brainscore.data import local

    LANA_ATLAS = local.register(local.LocalAsset(
        name='lana-atlas',                     # read at $BRAINSCORE_DATA_HOME/lana-atlas
        kind='atlas',
        why_local='Fedorenko-lab resource distributed under its own terms.',
        source='https://osf.io/kzwbh/',
        obtain='The "FS Atlas" archive; unzip it.',
    ))

Reading it::

    path = local.path(LANA_ATLAS.name)         # raises LocalDataMissing if absent

Seeing which local assets are present, without running anything::

    python -c "from brainscore.data import local; print(local.status())"

``python -m brainscore.data`` lists each data identifier with its build command.
"""

import logging
import os
import pathlib
import re

from brainscore import LoadError
from dataclasses import dataclass, field
from typing import Dict, List, Optional


__all__ = [
    'LocalDataMissing', 'data_home', 'LocalAsset', 'REGISTRY', 'register', 'path', 'status', 'check_benchmark_assets',
]


class LocalDataMissing(LoadError, FileNotFoundError):
    """A required local asset is absent. The message says what is absent, where it is expected and the command
    that makes it. A ``LoadError`` and a ``FileNotFoundError``, so that either ``except`` catches it."""


HOME_VARIABLE = 'BRAINSCORE_DATA_HOME'


def data_home() -> pathlib.Path:
    """The one folder of local unified data: ``$BRAINSCORE_DATA_HOME``, else ``~/brainscore-data``.

    It holds ``sources/<folder>`` (the original source of a build of ``package_data``) and one folder
    for each local asset, ``<asset name>``. A data set on another drive: put a link at its place.
    """
    value = os.environ.get(HOME_VARIABLE)
    if value is None:
        return pathlib.Path.home() / 'brainscore-data'
    try:
        home = pathlib.Path(value).expanduser()
    except RuntimeError:                 # ~name of a user that does not exist
        home = pathlib.Path(value)
    if not value.strip() or not home.is_absolute():
        raise ValueError(f'{HOME_VARIABLE}={value!r} names no absolute folder. Set it to an absolute path '
                         f'(or a path that starts with ~), or unset it to use {pathlib.Path.home() / "brainscore-data"}.')
    return home


@dataclass(frozen=True)
class LocalAsset:
    """One file or directory the user supplies, at ``$BRAINSCORE_DATA_HOME/<name>``.

    :param name: stable identifier, referenced by :func:`path`, and the folder name of its place
    :param kind: ``stimuli``, ``neural data`` or ``atlas`` — what is withheld
    :param why_local: why Brain-Score cannot ship it; shown to the user
    :param source: where to get it
    :param obtain: what to download, in a sentence
    :param prepare: shell command that writes this asset from the download, if the benchmark does not read the
        download itself: ``python -m brainscore.data package <data identifier>`` reads
        ``$BRAINSCORE_DATA_HOME/sources/<folder of the build>``. Downloads that are read directly leave this empty.
    :param used_by: registered benchmark identifiers that need it; empty when
        only settings that no registered benchmark uses need it
    """

    name: str
    kind: str
    why_local: str
    source: str
    obtain: str
    prepare: str = ''
    used_by: List[str] = field(default_factory=list)

    def resolved(self) -> pathlib.Path:
        """Where it is expected: ``$BRAINSCORE_DATA_HOME/<name>``."""
        return data_home() / self.name

    def present(self) -> bool:
        return self.resolved().exists()

    def _build_source(self) -> Optional[pathlib.Path]:
        """The folder from which ``prepare`` reads the download, when it is the build of a data identifier
        (``python -m brainscore.data package <data identifier>``); None for a build that fetches its source
        itself and for another command."""
        from brainscore import data_builder_registry
        from brainscore.data.packaging import _identifiers_of, source_folder
        command = re.match(r'python -m brainscore\.data package (\S+)', self.prepare)
        if command is None or command.group(1) not in data_builder_registry:
            return None
        builder = data_builder_registry[command.group(1)]()
        return None if builder.fetches else source_folder(builder.folder or _identifiers_of(command.group(1))[0])

    def instructions(self) -> str:
        lines = [
            f'{self.name} ({self.kind}) is required but was not found at',
            f'    {self.resolved()}',
            '',
            f'Why you have to fetch it: {self.why_local}',
            f'Get it from: {self.source}',
            f'What to download: {self.obtain}',
            '',
        ]
        if self.prepare:        # the path above is the output of the command, never the place of the download
            source = self._build_source()
            if source is not None:
                lines += ['Then put it in the source folder of the build:', f'    {source}', '']
            lines += ['Then run:', f'    {self.prepare}',
                      f'It writes the files at the path at the top ({HOME_VARIABLE}/{self.name}); the download does not go there. If you already '
                      'have the files that it writes, put a link there to them.']
        else:
            lines += [f'Then put it at the path above ({HOME_VARIABLE}/{self.name}), or put a link there '
                      f'to where it already is.']
        if self.used_by:
            lines += ['', f'Needed by: {", ".join(self.used_by)}']
        return '\n'.join(lines)


class _Assets(dict):
    """The declared assets. A data plugin folder declares its assets when it is imported, and a
    folder is imported on request; so a read of the assets imports every data plugin folder first."""

    def __init__(self) -> None:
        super().__init__()
        self._complete = False

    def _import_all(self) -> None:
        if not self._complete:
            self._complete = True
            from brainscore import _REGISTRIES, _plugins
            try:
                _plugins._import_plugins('data', registries=_REGISTRIES)
            except BaseException:
                self._complete = False       # the next read tries again and raises again
                raise

    def __getitem__(self, name):
        if not dict.__contains__(self, name):
            self._import_all()
        return dict.__getitem__(self, name)

    def __contains__(self, name) -> bool:
        self._import_all()
        return dict.__contains__(self, name)

    def get(self, name, default=None):
        return dict.__getitem__(self, name) if name in self else default

    def __iter__(self):
        self._import_all()
        return dict.__iter__(self)

    def __len__(self) -> int:
        self._import_all()
        return dict.__len__(self)

    def keys(self):
        self._import_all()
        return dict.keys(self)

    def values(self):
        self._import_all()
        return dict.values(self)

    def items(self):
        self._import_all()
        return dict.items(self)

    def copy(self) -> dict:
        self._import_all()
        return dict(dict.items(self))

    def __eq__(self, other) -> bool:
        self._import_all()
        return dict.__eq__(self, other)

    __hash__ = None

    def __or__(self, other) -> dict:
        return {**self.copy(), **dict(other)}

    def clear(self) -> None:
        dict.clear(self)
        self._complete = False


REGISTRY: Dict[str, LocalAsset] = _Assets()


def register(asset: LocalAsset) -> LocalAsset:
    """Declare an asset. A second asset with the same name is refused."""
    if dict.__contains__(REGISTRY, asset.name):
        raise ValueError(f'a local asset named {asset.name!r} is already declared')
    REGISTRY[asset.name] = asset
    return asset


def path(name: str) -> pathlib.Path:
    """Resolve an asset, raising instructions if it is not there."""
    try:
        asset = REGISTRY[name]
    except KeyError:
        raise KeyError(
            f'no local asset named {name!r}; '
            f'known: {sorted(REGISTRY)}') from None
    resolved = asset.resolved()
    if not resolved.exists():
        raise LocalDataMissing(asset.instructions())
    return resolved


def status(name: Optional[str] = None) -> List[dict]:
    """Presence of every declared asset, for a pre-run check."""
    assets = [REGISTRY[name]] if name else list(REGISTRY.values())
    rows = []
    for asset in sorted(assets, key=lambda a: a.name):
        rows.append({'name': asset.name, 'kind': asset.kind, 'present': asset.present(),
                     'path': str(asset.resolved()), 'used_by': asset.used_by})
    return rows


def format_status() -> str:
    rows = status()
    if not rows:
        return 'no local assets are declared'
    width = max(len(r['name']) for r in rows)
    lines = [f"{'':2s} {'asset'.ljust(width)}  {'kind':12s} path", '']
    for row in rows:
        lines.append(f"{'ok' if row['present'] else '--'} "
                     f"{row['name'].ljust(width)}  {row['kind']:12s} {row['path']}")
    missing = [r['name'] for r in rows if not r['present']]
    lines.append('')
    lines.append(f'{len(rows) - len(missing)}/{len(rows)} present'
                 + (f"; missing: {', '.join(missing)}" if missing else ''))
    if missing:
        lines.append('Run  python -m brainscore.data <data identifier>  for how to obtain the files of one.')
    return '\n'.join(lines)


def check_benchmark_assets(identifier: str) -> None:
    """Check declared local assets without constructing a model or reading data.

    A data folder that fails to import is a warning here, so it stops no other benchmark. A later
    read of its data or of an asset it declares raises ``LoadError``.
    """
    try:
        REGISTRY._import_all()
    except LoadError as error:
        logging.getLogger(__name__).warning(str(error))
    for asset in list(dict.values(REGISTRY)):       # the folders that did import; no second try
        if identifier in asset.used_by:
            path(asset.name)

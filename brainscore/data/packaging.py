"""Package a data plugin's files from the original source: ``package_data(data_identifier)``.

Each data plugin registers a factory of one :class:`DataBuilder` per build beside its registration
(Contract Rules 11.4), under each data identifier that the build makes: one statement, one key for
each data identifier (``data_builder_registry['A'] = data_builder_registry['B'] = factory``). A data
identifier with no loader (an atlas, a folder of images) is build only::

    data_builder_registry['MyStudy2026'] = lambda: DataBuilder(
        source='https://example.org/mystudy2026; licence CC-BY 4.0',
        access='public',
        layout='responses.mat and the stimuli/ folder, as the download unpacks',
        needs='scipy; 2 GB of disk; minutes',
        writes='assy_MyStudy2026.nc, stimulus_MyStudy2026.csv',
        build='python -m brainscore.data.mystudy2026.data_packaging.package --source {source} --out {output}',
        sha1={'assy_MyStudy2026.nc': ASSEMBLY_SHA1},
    )

The source folder is the ``source`` argument, else ``$BRAINSCORE_DATA_HOME/sources/<folder>``,
else ``~/brainscore-data/sources/<folder>``, where ``<folder>`` is the builder's ``folder``. The
output is ``output``, else the place where the plugin's benchmarks read the data (``reads``).
Nothing is ever uploaded.
"""
import base64
import dataclasses
from dataclasses import dataclass, field
import errno
import fnmatch
import hashlib
import json
import os
from pathlib import Path
import runpy
import shlex
import shutil
import stat
import sys
import tempfile
import warnings
import importlib.util

from brainscore import data_builder_registry
import brainscore.data.local as local
from brainscore.data._local_build import write_new
from brainscore.data.local import HOME_VARIABLE, LocalDataMissing, data_home
from brainscore import _plugins
from brainscore_core.supported_data_standards import sha1_hash
import numpy as np
import pandas as pd
import xarray as xr

__all__ = ['source_folder', 'TOLERANCE', 'brainio_home', 'listing']

_LISTED_FILES = 20      # files printed one by one; the rest are only in build.json


@dataclass(frozen=True)
class DataBuilder:
    """The facts of one packaged dataset, and the command that packages it.

    :param source: what data is needed and from where: the address and the licence, as the source states them
    :param access: what access it needs: public, an account, a data-use agreement or private, and how to ask
    :param layout: the files ``package_data`` expects in the source folder
    :param needs: the tools, the disk space and the time
    :param writes: the files written
    :param reads: where the benchmarks read the output, the default output: the name of a local
        asset (its folder), ``'brainio'`` (each file with a registered sha1 at
        ``$BRAINIO_HOME/<sha1>/<file name>``, where the loader reads it in place of the download),
        or empty: no local place (``$BRAINSCORE_DATA_HOME/packaged/<name>``; ``writes`` says how
        the files are used)
    :param then: the one step that remains after the data is where the benchmarks read it, if any
    :param build: the plugin's ``data_packaging`` script as a command line
        (``python -m <module> <arguments>``);
        ``{source}``, ``{output}`` and ``{work}`` (a private folder for downloads and
        intermediate files, deleted after the build) are filled in, ``{part}`` (empty, or the
        part ``package_data`` was given) in a command that can package a part, and ``{accept}``
        (``yes`` when the user accepts the licence of the data with ``--accept-licence``, else ``no``)
        in a command that downloads licensed data only then. A script reads the
        source and never changes or deletes a file in it. A script may write the file
        ``.not-verified`` in its output, one line for each input that no pinned record checks (a source
        that the user gives): ``build.json`` records the lines under ``not verified`` and the command
        prints them. Empty when there is no builder.
    :param sha1: file name to the sha1 the plugin registers for it
    :param cannot: when no builder exists yet: what is known and what a maintainer needs
    :param requires: glob patterns under the source folder that must each match a file or
        folder (`` | `` separates alternatives); a source that lacks one gets the missing-source
        error. A source that is one file is matched by its name.
    :param fetches: the script fetches its public source itself; no source folder is needed,
        and one that exists is only read
    :param folder: the name of the build's places on the disk (``sources/<folder>``,
        ``packaged/<folder>``) and of its record in ``build.json`` and ``expected.json``; not a
        public name. Empty: its first data identifier
    """

    source: str
    access: str
    layout: str
    needs: str
    writes: str
    build: str = ''
    reads: str = ''
    then: str = ''
    sha1: dict = field(default_factory=dict)
    cannot: str = ''
    requires: tuple = ()
    fetches: bool = False
    folder: str = ''

    def readme(self, data_identifier: str) -> str:
        """The block of the plugin README's ``## Rebuild`` section, headed by the data identifiers of the build
        that ``data_identifier`` names."""
        identifiers = _identifiers_of(data_identifier)
        name = self.folder or identifiers[0]
        if self.build:
            command = f'`python -m brainscore.data package {identifiers[0]}' + (
                ' --accept-licence`' if '{accept}' in self.build else '`')
            if self.fetches:
                command += f'. Source folder: {self.layout}'
            else:
                command += (f' with the source in `~/brainscore-data/sources/{name}` '
                            f'(or `--source <folder>`): {self.layout}')
            command = command.rstrip('.') + (f'. Output (or `--output <new folder>`): {self._place_text(name)}. A run '
                                             'into an output that exists is refused: to build again, delete the '
                                             'folder, then run the command again.')
            if '{part}' in self.build:
                command += (' One part only: add `--part <part>` (a part as Writes states); it adds a part that the '
                            'build.json of the output does not list; a run whose shared files differ from those of the '
                            'output is refused. The command without `--part` on an output that exists is refused, '
                            'also when the output has parts.')
        elif self.cannot:
            command = f'none yet. {self.cannot}'
        else:
            command = 'none: nothing to package.'
        recorded = _expected(name, self) if self.build else {}
        check = ('; '.join(f'sha1 of `{file}` is `{value}`' for file, value in self.sha1.items())
                 or (f'the sha1 and exact content digest of {len(recorded)} files in `data_packaging/expected.json`; '
                     'each other file: its counts or byte size in `build.json`' if recorded else '')
                 or ('the printed counts; no sha1 is recorded for these files' if self.build
                     else 'nothing to compare.'))
        return '\n'.join([
            f'### {", ".join(identifiers)}', '',
            f'- Source: {self.source}',
            f'- Access: {self.access}',
            f'- Needs: {self.needs}',
            f'- Command: {command}',
            f'- Writes: {self.writes}' + (f' Then: {self.then}' if self.then else ''),
            f'- Check: {check}',
        ])

    def _place_text(self, name: str) -> str:
        if self.reads == 'brainio':
            return ('each identical file at `$BRAINIO_HOME/<sha1>/<file name>` (`~/.brainio` by default), '
                    f'where the loader reads it; the build record in `$BRAINIO_HOME/packaged/{name}`'
                    + (', with each other file, which the loader reads first' if name in _READS_LOCAL_BUILD else ''))
        if self.reads:
            return f'the folder the benchmarks read, `$BRAINSCORE_DATA_HOME/{self.reads}` (`~/brainscore-data/{self.reads}` by default)'
        return f'`~/brainscore-data/packaged/{name}`'


def source_folder(name: str) -> Path:
    """Where the source of ``name`` is expected when no folder is given (the same rule for
    every plugin)."""
    return data_home() / 'sources' / name


def _identifiers_of(data_identifier: str) -> tuple:
    """The data identifiers that the build of ``data_identifier`` makes (the keys of its one factory), in the order of
    the registration lines; ``(data_identifier,)`` when no builder is registered under it."""
    factory = data_builder_registry.get(data_identifier)
    order = list(_plugins._registered('brainscore', 'data', 'data_builder_registry'))
    keys = [key for key, value in dict.items(data_builder_registry) if value is factory]
    return tuple(sorted(keys, key=lambda key: order.index(key) if key in order else len(order))) or (data_identifier,)


def _builder(data_identifier: str) -> DataBuilder:
    if data_identifier not in data_builder_registry:
        from brainscore import _known, _not_found
        raise ValueError(_not_found('Data', data_identifier, 'the unified data builder', 'data',
                                    '`python -m brainscore.data`', near=_known(data_builder_registry)).args[0])
    return data_builder_registry[data_identifier]()


def _missing(name: str, builder: DataBuilder, source: Path, problem: str = '', identifiers: tuple = ()) -> str:
    """``name``: the folder of the build; ``identifiers``: its data identifiers (default: ``name``)."""
    identifiers = identifiers or (name,)
    shown = ', '.join(identifiers)
    where = ([f'The source of {shown} at', f'    {source}', f'is incomplete: {problem}'] if problem
             else [f'The source of {shown} is not at', f'    {source}'])
    return '\n'.join([
        *where, '',
        f'Data needed: {builder.source}',
        f'Access: {builder.access}',
        f'Put it in that folder, laid out as: {builder.layout}',
        f'Needs: {builder.needs}', '',
        f'Then run again:  python -m brainscore.data package {identifiers[0]}',
        f'(or give another folder with --source, or set {HOME_VARIABLE} so that '
        f'{HOME_VARIABLE}/sources/{name} is the folder)',
    ])


def _lacks(source: Path, patterns: tuple) -> str:
    """The first required pattern that matches nothing in ``source``, or ''."""
    for pattern in patterns:
        alternatives = [alternative.strip() for alternative in pattern.split('|')]
        if source.is_file():
            found = any(fnmatch.fnmatch(source.name, alternative.rsplit('/', 1)[-1]) for alternative in alternatives)
        else:
            found = any(next(source.glob(alternative), None) is not None for alternative in alternatives)
        if not found:
            return f'nothing matches {pattern}'
    return ''


_source_given = True     # whether the user gave the source of the script that runs now (a script run alone: yes)


def _run(command: str, source: Path, output: Path, work: Path, part: str = '', given: bool = True) -> None:
    """Run a ``python -m`` command line in this process, as the plugin's script; ``given``: the user gave
    ``source`` (a script reads it as ``_source_given``, also when it is the default source folder)."""
    global _source_given
    words = shlex.split(command.format(**{key: shlex.quote(str(value)) for key, value in
                                          (('source', source), ('output', output), ('work', work),
                                           ('part', part))}))
    if words[:2] != ['python', '-m'] or len(words) < 3:
        raise ValueError(f'a build command is "python -m <module> ...", not {command!r}')
    argv, before = sys.argv, _source_given
    sys.argv, _source_given = words[2:], given
    try:
        with warnings.catch_warnings():
            # The script's module may be imported already (by a test or a plugin); that is harmless.
            warnings.filterwarnings('ignore', message='.*found in sys.modules after import', category=RuntimeWarning)
            runpy.run_module(words[2], run_name='__main__', alter_sys=True)
    except SystemExit as stop:
        if stop.code not in (None, 0):
            raise RuntimeError(f'{words[2]} stopped: {stop.code}') from None
    finally:
        sys.argv, _source_given = argv, before


TOLERANCE = 1e-6       # a finite float agrees when |built - expected| <= TOLERANCE * max(1, |expected|)
NO_PARSER = object()   # what _read gives for a kind compared by bytes only (JSON null is content)


def _read(path: Path):
    """The parsed content of a file, or ``NO_PARSER`` for a kind compared by bytes only.

    A table is read as the LeBel loader reads it (``keep_default_na=False``: text such as ``NA``
    stays text); a netCDF file as xarray loads it; JSON as its structure.
    """
    if path.suffix == '.csv':
        return pd.read_csv(path, keep_default_na=False)
    if path.suffix == '.json':
        return json.loads(path.read_text())
    if path.suffix == '.nc':
        with xr.open_dataset(path) as data:
            return data.load()
    return NO_PARSER


def _counts(content) -> str:
    """The counts a person reads: rows of a table, dimension sizes of a netCDF file, items of a JSON list."""
    if hasattr(content, 'columns'):
        return f'rows {len(content)}'
    if hasattr(content, 'data_vars'):
        return ', '.join(f'{dim} {size}' for dim, size in content.sizes.items())
    return f'items {len(content)}' if isinstance(content, list) else ''


def _array_differences(built, expected, where: str, exact: bool = False) -> list:
    """Type kind and shape exactly; missing values at the same places; each float within the tolerance
    of its own expected value (``exact``: equal); every other value equal."""
    built, expected = np.asarray(built), np.asarray(expected)
    if built.dtype.kind != expected.dtype.kind or built.shape != expected.shape:
        return [f'{where}: type {built.dtype.kind} shape {built.shape} != type {expected.dtype.kind} '
                f'shape {expected.shape}']
    if built.dtype.kind != 'f':
        differ = int(np.sum(built != expected))
        return [f'{where}: {differ} values differ'] if differ else []
    missing = np.isnan(built)
    if (missing != np.isnan(expected)).any():
        return [f'{where}: missing values at other places']
    with np.errstate(invalid='ignore'):
        gap = np.abs(built - expected)
        finite = np.isfinite(built) & np.isfinite(expected)      # infinities must be equal exactly
        off = ~((built == expected) | missing
                | (not exact and finite & (gap <= TOLERANCE * np.maximum(1, np.abs(expected)))))
    return [f'{where}: {int(off.sum())} values differ, the largest by {np.nanmax(gap[off]):.6g}'] if off.any() else []


def _table_differences(built, expected) -> list:
    if list(built.columns) != list(expected.columns) or len(built) != len(expected):
        return [f'columns {list(built.columns)}, rows {len(built)} != columns {list(expected.columns)}, '
                f'rows {len(expected)}']
    return [found for column in expected.columns for found in
            _array_differences(built[column].to_numpy(), expected[column].to_numpy(), f'column {column}')]


def _netcdf_differences(built, expected) -> list:
    if dict(built.sizes) != dict(expected.sizes):
        return [f'dimensions {dict(built.sizes)} != {dict(expected.sizes)}']
    found = []
    for kind, built_part, expected_part in (('coordinate', built.coords, expected.coords),
                                            ('variable', built.data_vars, expected.data_vars)):
        if set(built_part) != set(expected_part):
            found.append(f'{kind} names {sorted(built_part)} != {sorted(expected_part)}')
        for name in sorted(set(built_part) & set(expected_part)):
            if built_part[name].dims != expected_part[name].dims:
                found.append(f'{kind} {name}: dimensions {built_part[name].dims} != {expected_part[name].dims}')
            else:
                found += _array_differences(built_part[name].values, expected_part[name].values,
                                            f'{kind} {name}', exact=kind == 'coordinate')
    return found


def _json_differences(built, expected, where: str = '$') -> list:
    if type(built) is not type(expected):
        return [f'{where}: {type(built).__name__} != {type(expected).__name__}']
    if isinstance(expected, dict):
        if set(built) != set(expected):
            return [f'{where}: keys {sorted(built)} != {sorted(expected)}']
        return [found for key in expected for found in _json_differences(built[key], expected[key], f'{where}[{key!r}]')]
    if isinstance(expected, list):
        if len(built) != len(expected):
            return [f'{where}: {len(built)} items != {len(expected)}']
        return [found for index, (b, e) in enumerate(zip(built, expected))
                for found in _json_differences(b, e, f'{where}[{index}]')]
    if isinstance(expected, float):
        return _array_differences([built], [expected], where)
    return [] if built == expected else [f'{where}: {built!r} != {expected!r}']


def _differences(built, expected) -> list:
    """What differs between two parsed contents of the same kind (one comparison for each kind)."""
    if hasattr(expected, 'columns'):
        return _table_differences(built, expected)
    if hasattr(expected, 'data_vars'):
        return _netcdf_differences(built, expected)
    return _json_differences(built, expected)


def _content_digest(content) -> str:
    """The exact digest of a parsed content: the record that decides when no registered copy is here.

    JSON: its canonical text (types, structure and escaping are kept; a float's text round-trips
    to its exact bits). A table or netCDF file: for each column, coordinate and variable its name,
    dimensions, type and shape, then its values (numbers by their bytes, other values as JSON text).
    """
    if not hasattr(content, 'columns') and not hasattr(content, 'data_vars'):
        return hashlib.sha1(json.dumps(content, sort_keys=True).encode()).hexdigest()
    digest = hashlib.sha1()
    for name, dims, values in _parts(content):      # each header fixes the length of the values after it
        digest.update(json.dumps([name, dims, values.dtype.str, values.shape]).encode())
        digest.update(_value_bytes(values))
    return digest.hexdigest()


def _parts(content) -> list:
    """``(name, dimensions, values)`` of each column of a table, or each coordinate and variable of a
    netCDF file (sorted by name: a map has no order)."""
    if hasattr(content, 'columns'):
        return [(f'column {column}', ['row'], content[column].to_numpy()) for column in content.columns]
    return [(f'{kind} {name}', list(map(str, part.dims)), part.values)
            for kind, items in (('coordinate', content.coords), ('variable', content.data_vars))
            for name, part in sorted(items.items(), key=lambda item: str(item[0]))]


def _value_bytes(values) -> bytes:
    """The values of an array as the exact digest reads them: numbers by their bytes, others as JSON text."""
    return (values.tobytes() if values.dtype.kind in 'biufc'
            else json.dumps(values.ravel().tolist(), default=repr).encode())


_SAMPLE = 20_000        # float values that a record keeps of each float array, at positions seeded by 0
_PIECE = 1 << 22        # values read at a time: the record of a large array adds about 100 MB to the array


def _pieces(values):
    """The values of an array in C order, ``_PIECE`` at a time: a view of a contiguous array, else small copies."""
    flat = values.reshape(-1) if values.flags.c_contiguous else values.flat
    for start in range(0, values.size, _PIECE):
        yield np.asarray(flat[start:start + _PIECE])


def _sampled(values):
    """The float64 values of an array at its sample positions, which the seed 0 and its size give."""
    positions = np.random.default_rng(0).choice(values.size, min(values.size, _SAMPLE), replace=False)
    found = values[np.unravel_index(positions, values.shape)] if values.ndim else values.reshape(1)[positions]
    return found.astype(np.float64)       # by index: no copy of the whole array


def _places(values) -> tuple:
    """``(sha1, count of missing values)`` of each value coded as one byte: 0 (finite), 1 (missing),
    2 (+infinity) or 3 (-infinity)."""
    digest, missing = hashlib.sha1(), 0
    for piece in _pieces(values):
        code = np.isnan(piece).view(np.uint8)
        missing += int(np.count_nonzero(code))
        code[np.isposinf(piece)], code[np.isneginf(piece)] = 2, 3
        digest.update(code)
    return digest.hexdigest(), missing


_STATISTICS = ('minimum', 'maximum', 'mean', 'deviation')


def _statistics(values) -> dict:
    """Minimum, maximum, mean and standard deviation of the finite values (float64), or ``None`` each; read
    in pieces in two passes (the sum, then the squares about the mean)."""
    finite = lambda piece: piece if np.isfinite(piece).all() else piece[np.isfinite(piece)]   # noqa: E731
    count, total, low, high = 0, 0.0, np.inf, -np.inf
    for piece in map(finite, _pieces(values)):
        if piece.size:
            count, total = count + piece.size, total + float(piece.sum(dtype=np.float64))
            low, high = min(low, float(piece.min())), max(high, float(piece.max()))
    if count == 0:
        return dict.fromkeys(_STATISTICS)
    mean = total / count
    squares = sum(float(np.square(piece.astype(np.float64) - mean).sum()) for piece in map(finite, _pieces(values)))
    return dict(zip(_STATISTICS, (low, high, mean, float(np.sqrt(squares / count)))))


def _content_record(content) -> dict:
    """The reference record of a parsed table or netCDF file: for each part its name, dimensions, type and
    shape; a coordinate or an array that is not float: the exact digest of its values; another float
    array: the digest of its ``_places``, the count of missing values, ``_statistics`` and ``_sampled``
    values (base64 of float64 bytes)."""
    if not hasattr(content, 'columns') and not hasattr(content, 'data_vars'):
        raise ValueError('a record is made of a table or a netCDF file')
    parts = []
    for name, dims, values in _parts(content):
        part = {'name': name, 'dims': dims, 'type': values.dtype.str, 'shape': list(values.shape)}
        if values.dtype.kind == 'f' and not name.startswith('coordinate '):
            places, missing = _places(values)
            part.update(places=places, missing=missing, **_statistics(values),
                        sample=base64.b64encode(_sampled(values).astype('<f8')).decode())
        else:
            part['digest'] = hashlib.sha1(_value_bytes(values)).hexdigest()
        parts.append(part)
    return {'kind': 'table' if hasattr(content, 'columns') else 'netcdf', 'sample': _SAMPLE, 'parts': parts}


def _record_differences(content, record: dict, gaps: list | None = None) -> list:
    """What differs from the record: structure, names, dimensions, type kind, shape, exact digests and
    places exactly; each sampled value by the rule of ``_array_differences``; each statistic within
    ``TOLERANCE * max(1, largest absolute value of the record)``. ``gaps`` gets the largest sampled gaps."""
    kind = 'table' if hasattr(content, 'columns') else 'netcdf' if hasattr(content, 'data_vars') else 'other'
    if kind != record['kind'] or record['sample'] != _SAMPLE:
        return [f"a {kind} file with a sample of {_SAMPLE} != a {record['kind']} record with a sample of "
                f"{record['sample']}"]
    parts = _parts(content)
    names, expected = [name for name, _, _ in parts], [part['name'] for part in record['parts']]
    if names != expected:
        return [f'names {names} != {expected}']
    found = []
    for (name, dims, values), part in zip(parts, record['parts']):
        if dims != part['dims'] or values.dtype.kind != np.dtype(part['type']).kind or list(values.shape) != part['shape']:
            found.append(f"{name}: dimensions {dims} type {values.dtype.kind} shape {list(values.shape)} != dimensions "
                         f"{part['dims']} type {np.dtype(part['type']).kind} shape {part['shape']}")
        elif 'digest' in part:
            if hashlib.sha1(_value_bytes(values)).hexdigest() != part['digest']:
                found.append(f'{name}: its values differ from the exact digest of the record')
        elif _places(values)[0] != part['places']:
            found.append(f'{name}: missing values or infinities at other places')
        else:
            sample, sampled = np.frombuffer(base64.b64decode(part['sample']), dtype='<f8'), _sampled(values)
            found += _array_differences(sampled, sample, f'{name} sampled values')
            if gaps is not None:        # the places are equal: the same values are finite in both
                with np.errstate(invalid='ignore'):     # an infinity minus itself is not a difference
                    gaps.append(float(np.abs(sampled - sample)[np.isfinite(sample)].max(initial=0)))
            built = _statistics(values)
            bound = TOLERANCE * max(1, abs(part['minimum'] or 0), abs(part['maximum'] or 0))
            for statistic in _STATISTICS:
                if (built[statistic] is None) != (part[statistic] is None) or (part[statistic] is not None and not (
                        built[statistic] == part[statistic] or abs(built[statistic] - part[statistic]) <= bound)):
                    found.append(f'{name}: {statistic} {built[statistic]} != {part[statistic]} (bound {bound:.3g})')
    return found


_AGREES = 'agrees with the record'      # the outcome of a file that agrees with its reference record
_READABLE = ('identical', 'same content, bytes differ', _AGREES)     # the outcomes of a check that passed
# The plugins whose loaders read a file of the default output before the hosted file.
_READS_LOCAL_BUILD = ('lebel2023', 'lahner2024-timeresolved', 'lahner2024-motion')


def brainio_home() -> Path:
    """Where brainio keeps hosted files: ``$BRAINIO_HOME/<sha1>/<file name>``."""
    return Path(os.environ.get('BRAINIO_HOME') or '~/.brainio').expanduser().absolute()


def _packaging_folder(builder: DataBuilder) -> Path | None:
    """The plugin's ``data_packaging`` folder: the folder of the build script, or ``None`` when the
    script (or its package) does not exist yet. A missing dependency of an existing package is raised."""
    module = shlex.split(builder.build)[2]
    try:
        spec = importlib.util.find_spec(module)
    except ModuleNotFoundError as missing:
        if missing.name != module and not module.startswith(f'{missing.name}.'):
            raise
        spec = None
    return Path(spec.origin).parent if spec is not None else None


def _expected(name: str, builder: DataBuilder) -> dict:
    """``{file path: entry of build.json}`` that a cloud run recorded in ``data_packaging/expected.json``."""
    folder = _packaging_folder(builder)
    path = folder / 'expected.json' if folder is not None else None      # no script yet: no record
    return json.loads(path.read_text()).get(name, {}) if path is not None and path.exists() else {}


def _registered_copy(builder: DataBuilder, file: str, sha1: str) -> Path | None:
    """The registered file on this machine, found by its sha1: the brainio cache or the plugin folder."""
    folder = _packaging_folder(builder)
    for candidate in [brainio_home() / sha1 / file] + ([folder.parent / file] if folder is not None else []):
        if candidate.is_file() and sha1_hash(candidate) == sha1:
            return candidate
    return None


def _check(builder: DataBuilder, recorded: dict, relative: str, entry: dict, content) -> tuple:
    """``(outcome, problem)`` of one written file against its expected record; ``problem`` is '' or why it fails."""
    file = Path(relative).name
    sha1 = builder.sha1.get(file) or recorded.get('sha1')
    if not sha1:
        return f"no expected record: {entry['counts'] or str(entry['bytes']) + ' bytes'}", ''
    if sha1 == entry['sha1']:
        return 'identical', ''
    copy = _registered_copy(builder, file, sha1)
    if copy and content is not NO_PARSER:
        differences = _differences(content, _read(copy))
        if differences:
            return 'failed', f'its content differs from the registered copy {copy}: ' + '; '.join(
                differences[:5]) + (f'; and {len(differences) - 5} more' if len(differences) > 5 else '')
        return 'same content, bytes differ', ''
    if copy:
        return 'failed', f'its bytes differ from the registered copy {copy}, and only bytes are compared for this kind'
    if recorded.get('digest') and entry['digest'] == recorded['digest']:
        return 'same content, bytes differ', ''
    if recorded.get('digest') and entry['digest']:       # an exact digest decides alone: a record never overrides it
        return 'failed', ('its content differs from the record, and no registered copy is on this machine to '
                          f'measure the difference: put the registered file at {brainio_home() / sha1 / file}')
    if recorded.get('record') and content is not NO_PARSER:
        gaps = []
        differences = _record_differences(content, recorded['record'], gaps)
        if differences:
            return 'failed', ('its content differs from the reference record, and no registered copy is on this '
                              'machine: ' + '; '.join(differences[:5])
                              + (f'; and {len(differences) - 5} more' if len(differences) > 5 else ''))
        entry['largest sampled difference'] = max(gaps, default=0.0)
        return _AGREES, ''
    return 'failed', (f'its sha1 differs from the expected {sha1}, and no registered copy is on this machine '
                      f'to compare the content: put the registered file at {brainio_home() / sha1 / file} '
                      '(`brainscore.load_dataset` fetches a hosted file there), then run again with --output')


def package_data(data_identifier: str, source: str | Path | None = None,
                 output: str | Path | None = None, part: str | None = None, *,
                 accept_licence: bool = False) -> Path | None:
    """Package the files of ``data_identifier`` from its original source: the whole build that makes it, with each
    other data identifier of that build (the messages name them all). A name that is not a data identifier of a
    builder is refused with the near names.

    ``accept_licence``: the user accepts the licence of the data (``--accept-licence``), for a plugin that
    downloads licensed data only then (its ``build`` has ``{accept}``).

    ``part`` packages a part of a large dataset (for example one participant or one session),
    when the plugin's command can (its ``build`` has ``{part}``); its writes say what a part is.
    The script writes a part under the folder of its name (``subj01``, ``sub-01/ses-01``) or as
    flat files whose names start with the part and ``_`` (``sub-01_test.nc``); ``build.json`` lists
    the files of each part. The files that all parts share (shared tables) are made again by each run.

    The build is made and checked in a private folder beside the output, then moved into place: an output that
    exists is complete and checked, and a failed check publishes nothing. A run into an output that exists is
    refused with one text: to build again, delete the folder, then run the command again; for a build in parts, the
    text also says that ``part`` adds one part. Only ``part`` adds to an output of the same data: a part that its
    ``build.json`` does not list. A file that the parts share and that the run makes must have the
    same content as the copy in the output, which must be there when ``build.json`` lists it; else the run is
    refused before any change. ``build.json`` is written last: a part is complete when it lists it, and a part that
    it does not list is built again over the files that a stopped run left.

    One run builds into an output at a time, and one run that fetches its source at a time (the scripts
    share download folders under ``$BRAINSCORE_DATA_HOME/sources``); a second run is refused.

    Returns the output folder, or ``None`` when there is nothing to package.
    Raises ``LocalDataMissing`` with what to get and where to put it when the source
    is missing, and ``NotImplementedError`` when no builder exists yet.
    """
    data_home()             # a data home that names no absolute folder is refused before any folder is made
    builder = _builder(data_identifier)
    identifiers = _identifiers_of(data_identifier)
    name = builder.folder or identifiers[0]     # the places on the disk and the records keep this name
    shown = ', '.join(identifiers)
    if builder.cannot:
        raise NotImplementedError(
            f'{shown} cannot be packaged from its source yet. {builder.cannot}\n'
            f'Known source: {builder.source}\nAccess: {builder.access}')
    if not builder.build:
        print(f'{shown}: nothing to package. {builder.writes}')
        return None
    if part and '{part}' not in builder.build:
        raise ValueError(f'{shown} is packaged whole: its command takes no part. Run it without a part.')
    if part and (part.startswith('/') or any(step in ('', '.', '..') for step in part.split('/'))):
        raise ValueError(f'{part!r}: a part is the relative name of the folder it is written in '
                         '(for example subj01 or sub-01/ses-01), with no empty, "." or ".." step')
    native = Path(source).expanduser() if source is not None else source_folder(name)
    if not builder.fetches:
        if not native.exists():
            raise LocalDataMissing(_missing(name, builder, native, identifiers=identifiers))
        lacks = _lacks(native, builder.requires)
        if lacks:
            raise LocalDataMissing(_missing(name, builder, native, lacks, identifiers))
    read_place = _read_place(name, builder).absolute()
    destination = Path(output).expanduser().absolute() if output is not None else read_place
    # One build into an output at a time; one build that fetches its source at a time (the scripts
    # share download folders under the data home, such as sources/cneuromod).
    locks = []
    try:
        if '{part}' in builder.build:
            locks.append(_lock(destination.with_name(f'.brainscore-build-{destination.name}.lock'), destination))
        if builder.fetches:
            locks.append(_lock(data_home() / 'sources' / '.brainscore-fetch.lock', data_home() / 'sources'))
        if '{accept}' in builder.build:
            builder = dataclasses.replace(builder, build=builder.build.replace(
                '{accept}', 'yes' if accept_licence else 'no'))
        return _package(name, builder, native, destination, read_place, part, source is not None, identifiers)
    finally:
        for lock in locks:
            os.close(lock)


def _package(name: str, builder: DataBuilder, native: Path, destination: Path, read_place: Path,
             part: str | None, given: bool, identifiers: tuple = ()) -> Path:
    identifiers = identifiers or (name,)
    shown = ', '.join(identifiers)
    record = _added_to(name, builder, destination, part) if os.path.lexists(destination) else None
    if builder.reads == 'brainio' and destination == read_place:
        for file, sha1 in builder.sha1.items():     # the loader would refuse an entry that is not the file
            place = brainio_home() / sha1 / file
            if os.path.lexists(place) and not (place.is_file() and sha1_hash(place) == sha1):
                raise FileExistsError(f'{place} is not the registered file (sha1 {sha1}), and the loader refuses '
                                      'it. It is kept: move it away, then run again.')
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Build beside the destination in new private folders, and publish only after the check: an interrupted build
    # must not look like a ready dataset.
    staging, work = (Path(tempfile.mkdtemp(prefix=f'.brainscore-{kind}-', dir=destination.parent))
                     for kind in ('build', 'work'))
    placed, keep = {}, False
    try:
        unverified = _run_script(name, builder, native, staging, work, part, given, identifiers)
        keep = True             # from here a completed build is kept when the check fails or stops
        files = _checked_build(builder, staging, destination, part, shown, unverified, name)
        keep = False
        _publish(name, builder, staging, destination, read_place, part, files, record, unverified, placed, shown)
    except BaseException as failure:
        if not placed:
            raise
        retained = ('These hosted files were published by this call as the registered files, and they stay:\n'
                    + '\n'.join(f'    {place}' for place in placed.values()))
        if not isinstance(failure, Exception):      # an interrupt stays an interrupt, with the list as a note
            failure.add_note(retained)
            raise
        raise RuntimeError(f'{failure}\n{retained}') from failure
    finally:
        shutil.rmtree(work, ignore_errors=True)
        if staging.exists() and not keep:
            shutil.rmtree(staging)
    _report(name, builder, destination, read_place, files, placed, shown)
    return destination


def _run_script(name: str, builder: DataBuilder, native: Path, staging: Path, work: Path, part: str | None,
                given: bool, identifiers: tuple) -> list:
    """Run the data script into ``staging``; return the lines of its ``.not-verified`` note, printed here."""
    try:
        _run(builder.build, native, staging, work, part or '', given)
    except FileNotFoundError as missing:
        if builder.fetches:
            raise
        # A required input the script did not find: the source is incomplete.
        raise LocalDataMissing(_missing(name, builder, native, str(missing), identifiers)) from missing
    staging.chmod(0o700)    # private again, whatever mode the script gave it
    note, unverified = staging / '.not-verified', []
    if note.is_file():
        unverified = note.read_text().splitlines()
        note.unlink()
    for line in unverified:
        print(f'Not verified: {line}', flush=True)
    return unverified


def _checked_build(builder: DataBuilder, staging: Path, destination: Path, part: str | None, shown: str,
                   unverified: list, name: str) -> dict:
    """The entry of each built file, by its path in ``staging``; a check that fails or stops names the kept folder."""
    origin = {'not verified': unverified} if unverified else {}     # in the entry of each file of this run
    kept = (f'The built files are kept in this folder, which this call made; nothing reached {destination}:'
            f'\n    {staging}\nA new run of the command builds again. The folder can be deleted when it is no '
            'longer needed.')
    try:
        files, problems, recorded = {}, [], _expected(name, builder)
        for path in sorted(p for p in staging.rglob('*') if p.is_file()):
            if path.is_symlink():
                raise ValueError('a data script must not create symlinks')
            relative = path.relative_to(staging).as_posix()
            content = _read(path)
            entry = files[relative] = {'bytes': path.stat().st_size, 'sha1': sha1_hash(path),
                                       'counts': '' if content is NO_PARSER else _counts(content),
                                       'digest': None if content is NO_PARSER else _content_digest(content),
                                       **origin}
            entry['check'], problem = _check(builder, recorded.get(relative, {}), relative, entry, content)
            if problem:
                problems.append(f'  {relative}: {problem}')
    except BaseException as failure:
        if not isinstance(failure, Exception):      # an interrupt stays an interrupt, with the kept path
            failure.add_note(kept)
            raise
        raise RuntimeError(f'The check of the built {shown} files stopped: {failure}\n{kept}') from failure
    if part and not any(_of_part(relative, part) for relative in files):
        problems.append(f'  the script wrote no file of the part {part}: a part is written under the folder of its '
                        'name or as flat files whose names start with it and "_", and --part names it')
    for relative in files if part else ():
        if _of_part(relative, part):
            files[relative]['part'] = part      # build.json lists the files of each part
    problems += [f'  {relative}: a file of an unfinished step (".part"): the script stopped before it was '
                 'complete' for relative in files if '.part' in Path(relative).suffixes]
    if problems:
        raise ValueError('\n'.join([f'The check of the built {shown} files failed.', *problems, kept]))
    return files


def _publish(name: str, builder: DataBuilder, staging: Path, destination: Path, read_place: Path, part: str | None,
             files: dict, record, unverified: list, placed: dict, shown: str) -> None:
    """Make the checked build private and publish it: a new part of ``record``, or the new folder ``destination``.
    ``placed`` gets each hosted file that is published."""
    for entry in [staging, *staging.rglob('*')]:    # keep packaged data private: some sources forbid redistribution
        entry.chmod(0o700 if entry.is_dir() else 0o600)
    if record is not None:
        _add_part(shown, builder, staging, destination, part, files, record)
    else:
        (staging / 'build.json').write_text(json.dumps(
            {'schema_version': 4, 'name': name, 'source': builder.source, 'files': files,
             **({'parts': [part]} if part else {}), **({'not verified': unverified} if unverified else {})},
            indent=2, allow_nan=False) + '\n')
        (staging / 'build.json').chmod(0o600)
        if os.path.lexists(destination):
            raise FileExistsError('the output appeared during the build; nothing replaced')
        # Publish last, after the record and the permissions, so that little can fail after it. A hosted
        # file is published only when it is the registered file, so it stays when a later step fails.
        if builder.reads == 'brainio' and destination == read_place:
            _place_hosted(builder, staging, files, placed)
        os.rename(staging, destination)     # never replaces a folder that holds a file


def _of_part(relative: str, part: str) -> bool:
    """Whether the file ``relative`` of an output is of ``part``: in the folder of the part (``subj01/betas.npy``),
    or a flat file of the part (``sub-01_test.nc`` of the part ``sub-01``)."""
    return relative.startswith(part + '/') or (relative.startswith(part + '_') and '/' not in relative[len(part):])


def _lock(lock: Path, place: Path) -> int:
    """Hold the kernel lock (``flock``) of the file ``lock`` of ``place``: a second run that needs it is refused while
    one holds it. The lock ends with the close of the returned descriptor or with its process, also a killed one, and
    a process that the build starts does not inherit it. The file is kept and never written: a removal could let two
    runs hold two files of one name."""
    import fcntl
    lock.parent.mkdir(parents=True, exist_ok=True)
    handle = os.open(lock, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    try:
        if not stat.S_ISREG(os.fstat(handle).st_mode):
            raise OSError(errno.EEXIST, 'the lock is not a regular file', str(lock))
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(handle)
        raise FileExistsError(f'another run packages into {place} now: run again when it ends') from None
    except BaseException:
        os.close(handle)
        raise
    return handle


def _exists(destination: Path, why: str = '', parts: bool = False) -> FileExistsError:
    """The refusal of a run into an output that exists, with its remedy; ``parts``: the command can add a part."""
    return FileExistsError(f'The output {destination} exists{why}. To build {"all of it " if parts else ""}again, '
                           f'delete the folder {destination}, then run the command again.'
                           + (' To add one part, run the command with --part <part>.' if parts else ''))


def _added_to(name: str, builder: DataBuilder, destination: Path, part: str | None) -> dict:
    """The ``build.json`` of the output that exists, when this run adds a part to it; else the refusal of the run."""
    if not part:
        raise _exists(destination, parts='{part}' in builder.build)
    if not destination.is_dir():
        raise _exists(destination)
    try:
        record = json.loads((destination / 'build.json').read_text())
    except (OSError, ValueError):
        record = None
    if not isinstance(record, dict) or record.get('name') != name or not isinstance(record.get('files'), dict):
        raise _exists(destination, f', and it has no build.json of {name}')
    if 'parts' not in record:
        raise _exists(destination, ', and its build.json lists every part')
    if any(part == done or part.startswith(done + '/') for done in record['parts']):
        raise _exists(destination, f', and its build.json lists the part {part}')
    return record


def _same_file(built: Path, existing: Path) -> bool:
    """The same bytes, or the same content (a ``.npz`` file holds the time it was written)."""
    if sha1_hash(built) == sha1_hash(existing):
        return True
    if built.suffix == '.npz':
        with np.load(built) as one, np.load(existing) as other:
            return set(one) == set(other) and not any(
                _array_differences(one[key], other[key], key, exact=True) for key in one)
    content = _read(built)
    return content is not NO_PARSER and not _differences(content, _read(existing))


def _add_part(name: str, builder: DataBuilder, staging: Path, destination: Path, part: str,
              files: dict, record: dict) -> None:
    """Add the part ``part`` of the run in ``staging`` to the output of ``record`` (its ``build.json``); ``name``: the
    data identifiers of the build, for the message.

    A file of a part that ``record`` lists stays as it is. A shared file that ``record`` lists must be in the output
    and have the same content as the new one; else nothing is changed. The other files of the run are moved in (over
    the files that a stopped run left), and ``build.json`` is written last: it lists them and the new parts.
    """
    listed, done = record['files'], record['parts']
    old = [relative for relative in files if any(_of_part(relative, one) for one in done)]
    shared = [relative for relative in files if relative in listed and relative not in old]
    differ = [relative for relative in shared if not (destination / relative).is_file()
              or not _same_file(staging / relative, destination / relative)]
    if differ:
        raise _exists(destination, f', and its shared files {", ".join(differ)} are absent or differ from the files '
                                   'that this run makes. Nothing is changed')
    added = [relative for relative in files if relative not in old and relative not in shared]
    for relative in added:
        (destination / relative).parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.replace(staging / relative, destination / relative)
    entries = {**listed, **{relative: files[relative] for relative in added}}
    new = {**record, 'source': builder.source, 'files': entries, 'not verified': list(dict.fromkeys(
        line for entry in entries.values() if isinstance(entry, dict) for line in entry.get('not verified', [])))}
    if not new['not verified']:
        del new['not verified']
    new['parts'] = [one for one in done if not one.startswith(part + '/')] + [part]
    write_new(destination / 'build.json', lambda path: path.write_text(json.dumps(new, indent=2, allow_nan=False) + '\n'))
    print(f'{name}: {len(added)} files of the part {part} are added to {destination}.')


def _read_place(name: str, builder: DataBuilder) -> Path:
    """Where the plugin's benchmarks read the output: the default output folder."""
    if builder.reads == 'brainio':
        return brainio_home() / 'packaged' / name
    if builder.reads:
        return local.REGISTRY[builder.reads].resolved()
    return data_home() / 'packaged' / name


def _place_hosted(builder: DataBuilder, staging: Path, files: dict, placed: dict) -> None:
    """Publish each identical hosted file at ``$BRAINIO_HOME/<sha1>/<file name>``; add it to ``placed``.

    ``os.link`` never replaces an entry (a broken link counts as one): the registered file already
    there is kept, any other entry stops the call. The staging folder is under ``$BRAINIO_HOME``.
    """
    for relative, entry in files.items():
        file = Path(relative).name
        if entry['check'] != 'identical' or file not in builder.sha1:
            continue
        place = brainio_home() / entry['sha1'] / file
        place.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        try:
            os.link(staging / relative, place)
        except FileExistsError:
            if place.is_file() and sha1_hash(place) == entry['sha1']:
                continue
            raise FileExistsError(f'{place} appeared during the build and is not the registered file; '
                                  'it is kept: move it away, then run again.') from None
        placed[relative] = place                  # recorded at once: the link is done
        os.unlink(staging / relative)


def _report(name: str, builder: DataBuilder, destination: Path, read_place: Path,
            files: dict, placed: dict, shown: str = '') -> None:
    """``name``: the folder of the build; ``shown``: its data identifiers (default: ``name``)."""
    print(f'Packaged {shown or name}.')
    for index, (relative, entry) in enumerate(files.items()):
        if index == _LISTED_FILES:
            print(f'  ... and {len(files) - index} more files (all in build.json)')
            break
        counts = entry['counts']
        print(f"  {relative}  {entry['bytes']} bytes  sha1 {entry['sha1']}" + (f'  ({counts})' if counts else ''))
        largest = entry.get('largest sampled difference')
        print(f"    check: {entry['check']}" + ('' if largest is None else f' (the largest sampled difference {largest:.6g})'))
    # (i) where the data is now, (ii) whether the benchmarks read it there, (iii) the check.
    # the built files that the loader reads from the local build
    built = [relative for relative, entry in files.items()
             if name in _READS_LOCAL_BUILD and entry['check'] in _READABLE[1:]]
    if placed:
        print('The data is now in:')
        for place in placed.values():
            print(f'    {place}')
        print(f'    {destination} (build.json' + (', and the files that are not placed)' if len(placed) < len(files) else ')'))
    else:
        print(f'The data is now in: {destination}')
    if destination != read_place:
        if builder.reads == 'brainio':
            identical = [relative for relative, entry in files.items() if entry['check'] == 'identical']
            other = [relative for relative in files if relative not in identical + built]
            step = f'The loader reads a hosted file only at {brainio_home()}/<sha1>/<file name>.'
            if identical:
                step += f' One step remains for {", ".join(identical)}: run again without --output to place it there.'
            if built:
                step += (f' One step remains for {", ".join(built)}: run again without --output; the loader reads '
                         f'it in {read_place}.')
            if other:
                step += (f' The loader accepts only the registered bytes, so no packaging run makes {", ".join(other)} '
                         'readable; the benchmarks read the hosted file.')
        elif builder.reads:
            step = (f'The benchmarks read {read_place}; one step remains: move the folder there, '
                    'or put a link there to it.')
        else:
            step = builder.writes
    elif builder.reads == 'brainio':
        kept = [relative for relative in files if Path(relative).name in builder.sha1
                and relative not in placed and relative not in built]
        unread = [relative for relative in files if Path(relative).name not in builder.sha1]
        step = 'The loader reads each placed file there in place of the download.' if placed else ''
        if built:
            step += f' The loader reads {", ".join(built)} in {destination} before it asks for the hosted file.'
        if kept:
            step += (f' The loader accepts only the registered bytes, so for {", ".join(kept)} the benchmarks '
                     'read the hosted file (already on this machine, or downloaded on first use).')
        if unread:
            step += f' {", ".join(unread)}: no registered sha1, so no loader reads it.'
        step = step.strip()
    elif builder.reads:
        step = 'The benchmarks read it there.'
    else:
        step = builder.writes
    print(step + (f' One step remains: {builder.then}' if builder.then else
                  ' No more steps.' if builder.reads and destination == read_place else ''))
    outcomes = {}
    for entry in files.values():
        outcome = 'no expected record' if entry['check'].startswith('no expected record') else entry['check']
        outcomes[outcome] = outcomes.get(outcome, 0) + 1
    print('Check: ' + ', '.join(f'{count} {outcome}' for outcome, count in outcomes.items()) + '.')


def _build_command(data_identifier: str) -> str:
    """The command that builds ``data_identifier``, with the state of its source and of its local place; or why
    there is none: ``no local build`` (no builder), ``no local build yet`` (``cannot``) or ``nothing to package``."""
    if data_identifier not in data_builder_registry:
        return 'no local build'
    builder = _builder(data_identifier)
    if builder.cannot or not builder.build:
        return 'no local build yet' if builder.cannot else 'nothing to package'
    name = builder.folder or _identifiers_of(data_identifier)[0]
    places = ([] if builder.fetches else [('source', source_folder(name))]) + (
        [('local files', local.REGISTRY[builder.reads].resolved())] if builder.reads not in ('', 'brainio') else [])
    state = '; '.join(f"{what} {'found' if place.exists() else 'missing'}: {place}" for what, place in places)
    return (f'python -m brainscore.data package {data_identifier}' + (' --accept-licence' if '{accept}' in builder.build
                                                                       else '') + (f' ({state})' if state else ''))


def listing() -> str:
    """Each unified data identifier of ``brainscore.list_data()``: its loaders, or ``build only``, and its build
    command (``_build_command``)."""
    from brainscore import list_data
    table = list_data()
    loaders = {}
    for identifier, loader in zip(*(table[table['source'] == 'unified'][column] for column in ('identifier', 'loader'))):
        loaders.setdefault(identifier, []).append(loader)
    width = max(map(len, loaders), default=15)
    lines = [f"{'data identifier'.ljust(width)}  {'loaded by':33s} build", '']
    lines += [f"{identifier.ljust(width)}  {', '.join(loaders[identifier]):33s} {_build_command(identifier)}"
              for identifier in sorted(loaders, key=str.lower)]
    lines += ['', 'Build one:  python -m brainscore.data package <data identifier>',
              'How to get the files of one:  python -m brainscore.data <data identifier>']
    return '\n'.join(lines)

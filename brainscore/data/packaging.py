"""Package a data plugin's files from the original source: ``package_data(name)``.

Each data plugin registers a factory of one :class:`DataBuilder` per packaged dataset
beside its registration (Contract Rules 11.4)::

    data_builder_registry['mystudy2026'] = lambda: DataBuilder(
        source='https://example.org/mystudy2026; licence CC-BY 4.0',
        access='public',
        layout='responses.mat and the stimuli/ folder, as the download unpacks',
        needs='scipy; 2 GB of disk; minutes',
        writes='assy_MyStudy2026.nc, stimulus_MyStudy2026.csv',
        build='python -m brainscore.data.mystudy2026.data_packaging.package --source {source} --out {output}',
        sha1={'assy_MyStudy2026.nc': ASSEMBLY_SHA1},
    )

The source folder is the ``source`` argument, else ``$BRAINSCORE_DATA_HOME/sources/<name>``,
else ``~/brainscore-data/sources/<name>``. The output is ``output``, else the place where the
plugin's benchmarks read the data (``reads``). Nothing is ever uploaded.
"""
import base64
import dataclasses
from dataclasses import dataclass, field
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

from brainscore import data_builder_registry
from brainscore.data import local
from brainscore.data._local_build import (READABLE, build_lock as _build_lock, intact as _intact, take_lock as _lock,
                                          writable_place, write_new)
from brainscore.data.local import HOME_VARIABLE, LocalDataMissing, data_home
from brainscore_core.supported_data_standards import sha1_hash

__all__ = ['source_folder', 'TOLERANCE', 'NO_PARSER', 'brainio_home', 'listing']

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

    def readme(self, name: str) -> str:
        """The ``### <name>`` block of the plugin README's ``## Rebuild`` section."""
        if self.build:
            command = f'`python -m brainscore.data package {name}' + (
                ' --accept-licence`' if '{accept}' in self.build else '`')
            if self.fetches:
                command += f'. Source folder: {self.layout}'
            else:
                command += (f' with the source in `~/brainscore-data/sources/{name}` '
                            f'(or `--source <folder>`): {self.layout}')
            command = command.rstrip('.') + (f'. Output (or `--output <new folder>`): {self._place_text(name)}. A new '
                                             'run on this output keeps each file that its build.json lists and that '
                                             'agrees, and builds the others.')
            if '{part}' in self.build:
                command += (' One part only: add `--part <part>` (a part as Writes states); a part is added to an '
                            'existing output. A stopped run keeps its built files for the next run of the command.')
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
            f'### {name}', '',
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
                    + (', with each other file, which the loader reads first when the build record states '
                       '`same content, bytes differ` or `agrees with the record`' if name in _READS_LOCAL_BUILD else ''))
        if self.reads:
            return f'the folder the benchmarks read, `$BRAINSCORE_DATA_HOME/{self.reads}` (`~/brainscore-data/{self.reads}` by default)'
        return f'`~/brainscore-data/packaged/{name}`'


def source_folder(name: str) -> Path:
    """Where the source of ``name`` is expected when no folder is given (the same rule for
    every plugin)."""
    return data_home() / 'sources' / name


def _builder(name: str) -> DataBuilder:
    try:
        factory = data_builder_registry[name]
    except KeyError:
        raise ValueError(f'no data plugin packages {name!r}; known: {sorted(data_builder_registry)}') from None
    return factory()


def _missing(name: str, builder: DataBuilder, source: Path, problem: str = '') -> str:
    where = ([f'The source of {name} at', f'    {source}', f'is incomplete: {problem}'] if problem
             else [f'The source of {name} is not at', f'    {source}'])
    return '\n'.join([
        *where, '',
        f'Data needed: {builder.source}',
        f'Access: {builder.access}',
        f'Put it in that folder, laid out as: {builder.layout}',
        f'Needs: {builder.needs}', '',
        f'Then run again:  python -m brainscore.data package {name}',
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


def _run(command: str, source: Path, output: Path, work: Path, part: str = '') -> None:
    """Run a ``python -m`` command line in this process, as the plugin's script."""
    words = shlex.split(command.format(**{key: shlex.quote(str(value)) for key, value in
                                          (('source', source), ('output', output), ('work', work),
                                           ('part', part))}))
    if words[:2] != ['python', '-m'] or len(words) < 3:
        raise ValueError(f'a build command is "python -m <module> ...", not {command!r}')
    argv = sys.argv
    sys.argv = words[2:]
    try:
        with warnings.catch_warnings():
            # The script's module may be imported already (by a test or a plugin); that is harmless.
            warnings.filterwarnings('ignore', message='.*found in sys.modules after import', category=RuntimeWarning)
            runpy.run_module(words[2], run_name='__main__', alter_sys=True)
    except SystemExit as stop:
        if stop.code not in (None, 0):
            raise RuntimeError(f'{words[2]} stopped: {stop.code}') from None
    finally:
        sys.argv = argv


TOLERANCE = 1e-6       # a finite float agrees when |built - expected| <= TOLERANCE * max(1, |expected|)
NO_PARSER = object()   # what _read gives for a kind compared by bytes only (JSON null is content)


def _read(path: Path):
    """The parsed content of a file, or ``NO_PARSER`` for a kind compared by bytes only.

    A table is read as the LeBel loader reads it (``keep_default_na=False``: text such as ``NA``
    stays text); a netCDF file as xarray loads it; JSON as its structure.
    """
    if path.suffix == '.csv':
        import pandas as pd
        return pd.read_csv(path, keep_default_na=False)
    if path.suffix == '.json':
        return json.loads(path.read_text())
    if path.suffix == '.nc':
        import xarray as xr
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
    import numpy as np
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
    import numpy as np
    flat = values.reshape(-1) if values.flags.c_contiguous else values.flat
    for start in range(0, values.size, _PIECE):
        yield np.asarray(flat[start:start + _PIECE])


def _sampled(values):
    """The float64 values of an array at its sample positions, which the seed 0 and its size give."""
    import numpy as np
    positions = np.random.default_rng(0).choice(values.size, min(values.size, _SAMPLE), replace=False)
    found = values[np.unravel_index(positions, values.shape)] if values.ndim else values.reshape(1)[positions]
    return found.astype(np.float64)       # by index: no copy of the whole array


def _places(values) -> tuple:
    """``(sha1, count of missing values)`` of each value coded as one byte: 0 (finite), 1 (missing),
    2 (+infinity) or 3 (-infinity)."""
    import numpy as np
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
    import numpy as np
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
    import numpy as np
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
_READABLE = READABLE     # the outcomes that a loader reads: identical, same content, and _AGREES
# The plugins whose loaders read a file of the default output that passed its check before the hosted file.
_READS_LOCAL_BUILD = ('lebel2023', 'lahner2024-timeresolved', 'lahner2024-motion')


def brainio_home() -> Path:
    """Where brainio keeps hosted files: ``$BRAINIO_HOME/<sha1>/<file name>``."""
    return Path(os.environ.get('BRAINIO_HOME') or '~/.brainio').expanduser().absolute()


def _packaging_folder(builder: DataBuilder) -> Path | None:
    """The plugin's ``data_packaging`` folder: the folder of the build script, or ``None`` when the
    script (or its package) does not exist yet. A missing dependency of an existing package is raised."""
    import importlib.util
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


def package_data(name: str, source: str | Path | None = None,
                 output: str | Path | None = None, part: str | None = None, *,
                 accept_licence: bool = False) -> Path | None:
    """Package the files of data plugin ``name`` from its original source.

    ``accept_licence``: the user accepts the licence of the data (``--accept-licence``), for a plugin that
    downloads licensed data only then (its ``build`` has ``{accept}``).

    ``part`` packages a part of a large dataset (for example one participant or one session),
    when the plugin's command can (its ``build`` has ``{part}``); its writes say what a part is.
    The script writes a part under the folder of its name (``subj01``, ``sub-01/ses-01``) or as
    flat files whose names start with the part and ``_`` (``sub-01_test.nc``). A part is added to
    an output of the same data that exists: it is built beside it, then its files are moved in,
    and ``build.json``, which lists the files of each part, is written last (``_merge``). A part
    that is listed already is not built again.

    The default output repairs (each builder): on an output that exists, the command checks each
    file that ``build.json`` lists for the run (bytes and sha1), keeps those that agree, builds the
    ones that are absent or changed, and says what it kept and built; on an intact output it says
    "nothing to do". It changes only files that ``build.json`` lists or that it writes now, and
    names each other file, which it leaves where it is. A folder given as ``output`` that exists is
    refused, except an output of the same data that a part is added to.

    A build that takes parts continues where a stopped run of the same command ended: its files
    are kept in the private folder beside the output until the build passes its check. One run
    builds into an output at a time, and one run that fetches its source at a time (the scripts
    share download folders under ``$BRAINSCORE_DATA_HOME/sources``); a second run is refused.

    Returns the output folder, or ``None`` when there is nothing to package.
    Raises ``LocalDataMissing`` with what to get and where to put it when the source
    is missing, and ``NotImplementedError`` when no builder exists yet.
    """
    data_home()             # a data home that names no absolute folder is refused before any folder is made
    builder = _builder(name)
    if builder.cannot:
        raise NotImplementedError(
            f'{name} cannot be packaged from its source yet. {builder.cannot}\n'
            f'Known source: {builder.source}\nAccess: {builder.access}')
    if not builder.build:
        print(f'{name}: nothing to package. {builder.writes}')
        return None
    if part and '{part}' not in builder.build:
        raise ValueError(f'{name} is packaged whole: its command takes no part. Run it without a part.')
    if part and (part.startswith('/') or any(step in ('', '.', '..') for step in part.split('/'))):
        raise ValueError(f'{part!r}: a part is the relative name of the folder it is written in '
                         '(for example subj01 or sub-01/ses-01), with no empty, "." or ".." step')
    native = Path(source).expanduser() if source is not None else source_folder(name)
    if not builder.fetches:
        if not native.exists():
            raise LocalDataMissing(_missing(name, builder, native))
        lacks = _lacks(native, builder.requires)
        if lacks:
            raise LocalDataMissing(_missing(name, builder, native, lacks))
    read_place = _read_place(name, builder).absolute()
    destination = Path(output).expanduser().absolute() if output is not None else read_place
    home = brainio_home() if builder.reads == 'brainio' else data_home().absolute()
    if destination == read_place and destination.is_relative_to(home):     # real folders from the data home down
        writable_place(home, destination.relative_to(home) / 'build.json')
    # One build into an output at a time; one build that fetches its source at a time (the scripts
    # share download folders under the data home, such as sources/cneuromod).
    locks = []
    try:
        locks.append(_lock(_build_lock(destination), destination))
        if builder.fetches:
            locks.append(_lock(data_home() / 'sources' / '.brainscore-fetch.lock', data_home() / 'sources'))
        if '{accept}' in builder.build:
            builder = dataclasses.replace(builder, build=builder.build.replace(
                '{accept}', 'yes' if accept_licence else 'no'))
        command = ' '.join(['python -m brainscore.data package', name, *(['--part', part] if part else []),
                            *(['--source', str(native)] if source is not None else []),
                            *(['--output', str(destination)] if output is not None else []),
                            *(['--accept-licence'] if accept_licence else [])])     # this run again
        return _package(name, builder, native, destination, read_place, part, command)
    finally:
        for lock in locks:
            lock.unlink(missing_ok=True)


def _package(name: str, builder: DataBuilder, native: Path, destination: Path, read_place: Path,
             part: str | None, command: str) -> Path:
    # No output, or an empty folder (an older refused load left it): a new build, published over the empty folder, so
    # that a failed call leaves it as it was. The default output that exists is repaired; a folder given as output
    # that exists takes only a part of the same data.
    empty = destination == read_place and _empty_folder(destination)
    record = None               # the build.json of the output that exists
    hint = ' or add a part with --part' if '{part}' in builder.build else ''
    if os.path.lexists(destination) and (destination.is_symlink() or not destination.is_dir()):
        raise FileExistsError(f'{destination} already exists and is not a folder; give a new output folder{hint}')
    if os.path.lexists(destination) and destination != read_place and not part:
        raise FileExistsError(f'{destination} already exists; give a new output folder{hint}')
    if os.path.lexists(destination) and not empty:
        record = _packaged_record(name, destination, destination == read_place)
        if part and builder.reads == 'brainio':
            raise ValueError(f'{name}: a part cannot be added to hosted files; give a new output folder')
        lost = [relative for relative in _run_files(record, part)
                if not _intact(_place_of(builder, destination, relative, record['files'][relative]),
                               record['files'][relative])]
        if not lost and (_listed(part, record) if part else 'parts' not in record):
            what = f'the part {part}' if part else 'it'
            print(f'{name}: {what} is packaged already in {destination}, and each file that build.json lists for '
                  f'{"it" if not part else "the part"} agrees; nothing to do.')
            _name_unknown(destination, record['files'], {})
            return destination
        if lost:
            print(f'{name}: {len(lost)} files that {destination / "build.json"} lists are absent or changed (for '
                  f'example {lost[0]}): they are built again.', flush=True)
    if builder.reads == 'brainio' and destination == read_place:
        for file, sha1 in builder.sha1.items():     # the loader would refuse an entry that is not the file
            place = brainio_home() / sha1 / file
            if os.path.lexists(place) and not (place.is_file() and sha1_hash(place) == sha1):
                raise FileExistsError(f'{place} is not the registered file (sha1 {sha1}), and the loader refuses '
                                      'it. It is kept: move it away, then run again.')
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Build beside the destination and rename only after success: an interrupted
    # build must not look like a ready dataset.
    continues = '{part}' in builder.build      # a build in parts continues a stopped run of the same command
    if continues:
        staging = _continued_staging(destination, part)
    else:
        staging = Path(tempfile.mkdtemp(prefix='.brainscore-build-', dir=destination.parent))  # 0700, a new name
    work = Path(tempfile.mkdtemp(prefix='.brainscore-work-', dir=destination.parent))
    placed, keep = {}, continues
    if continues:
        (staging / 'build.json').unlink(missing_ok=True)     # the record of a stopped publish is written again
    try:
        try:
            _run(builder.build, native, staging, work, part or '')
        except FileNotFoundError as missing:
            if builder.fetches:
                raise
            # A required input the script did not find: the source is incomplete.
            raise LocalDataMissing(_missing(name, builder, native, str(missing))) from missing
        staging.chmod(0o700)    # private again, whatever mode the script gave it
        note, unverified = staging / '.not-verified', []
        if os.path.lexists(note):
            unverified = note.read_text().splitlines() if note.is_file() and not note.is_symlink() else []
            note.unlink()
        for line in unverified:
            print(f'Not verified: {line}', flush=True)
        origin = {'not verified': unverified} if unverified else {}     # in the entry of each file of this run
        keep = True             # from here a completed build is kept when the check fails or stops
        kept = (f'The built files are kept in this folder, which this call made; nothing reached {destination}:'
                f'\n    {staging}\n' + ('A new run of the command continues from this folder; delete it to build '
                                       'again.' if continues else 'A new run of the command builds again. The folder '
                                       'can be deleted when it is no longer needed.'))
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
            raise RuntimeError(f'The check of the built {name} files stopped: {failure}\n{kept}') from failure
        if part and not any(_of_part(relative, part) for relative in files):
            problems.append(f'  the script wrote no file of the part {part}: a part is written under the folder of its '
                            'name or as flat files whose names start with it and "_", and --part names it')
        for relative in files if part else ():
            if _of_part(relative, part):
                files[relative]['part'] = part      # build.json lists the files of each part
        problems += [f'  {relative}: a file of an unfinished step (".part"): the script stopped before it was '
                     'complete' for relative in files if '.part' in Path(relative).suffixes]
        if problems:
            raise ValueError('\n'.join([f'The check of the built {name} files failed.', *problems, kept]))
        keep = continues        # the comparisons passed: a later failure keeps only a build in parts
        if record is not None:
            for entry in [staging, *staging.rglob('*')]:    # private, as the whole output below
                entry.chmod(0o700 if entry.is_dir() else 0o600)
            _merge(name, builder, staging, destination, read_place, part, files, record, work, placed, command)
        else:
            write_new(staging / 'build.json', lambda path: path.write_text(json.dumps(
                {'schema_version': 4, 'name': name, 'source': builder.source, 'files': files,
                 **({'parts': [part]} if part else {}), **({'not verified': unverified} if unverified else {})},
                indent=2, allow_nan=False) + '\n'))
            # Keep packaged data private by default: some sources forbid redistribution.
            for entry in [staging, *staging.rglob('*')]:
                entry.chmod(0o700 if entry.is_dir() else 0o600)
            if os.path.lexists(destination) and not (empty and _empty_folder(destination)):
                raise FileExistsError('the output appeared during the build; nothing replaced')
            # Publish last, after the record and the permissions, so that little can fail after it. A hosted
            # file is published only when it is the registered file, so it stays when a later step fails.
            if builder.reads == 'brainio' and destination == read_place:
                _place_hosted(builder, staging, files, placed)
            if os.path.lexists(destination):    # the empty folder: the output takes its mode
                staging.chmod(stat.S_IMODE(destination.lstat().st_mode))
            try:
                os.rename(staging, destination)     # replaces an empty folder only, never one that holds a file
            except BaseException:
                staging.chmod(0o700)
                raise
    except BaseException as failure:
        if continues and staging.exists() and str(staging) not in str(failure):
            failure.add_note(f'The files built so far are kept in {staging}; a new run of the command continues '
                             'from them. Delete the folder to build again.')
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
    _report(name, builder, destination, read_place, files, placed)
    return destination


def _empty_folder(path: Path) -> bool:
    """Whether ``path`` is a folder (not a link to one) that holds nothing."""
    return path.is_dir() and not path.is_symlink() and not any(path.iterdir())


def _staging(destination: Path, part: str | None) -> Path:
    """The fixed private folder of a build in parts, one for the output and the part."""
    if not part:
        return destination.with_name(f'.brainscore-build-{destination.name}')
    return destination.with_name(f".brainscore-build-{destination.name}-{part.replace('/', '-')}-"
                                 + hashlib.sha1(part.encode()).hexdigest()[:8])


def _continued_staging(destination: Path, part: str | None) -> Path:
    """The staging folder of a build in parts, made or found, so that a new run of a stopped
    command continues in it."""
    staging = writable_place(destination.parent, Path(_staging(destination, part).name, 'build.json')).parent
    if staging.exists():
        print(f'Continues the stopped build in {staging}', flush=True)
    else:
        staging.mkdir(mode=0o700)
    return staging


def _run_files(record: dict, part: str | None) -> list:
    """The files that ``record`` lists for a run: each file for a whole run; for a part, the files of the part and the
    shared ones (of no part that the record or the run names)."""
    parts = [*record.get('parts', []), part]
    return [relative for relative in record['files'] if not part or _of_part(relative, part)
            or not any(_of_part(relative, done) for done in parts)]


def _place_of(builder: DataBuilder, destination: Path, relative: str, entry) -> Path:
    """Where the file ``relative`` of an output is: in the output, or for a hosted file that a build placed, at
    ``$BRAINIO_HOME/<sha1>/<file name>``."""
    place = destination / relative
    if (builder.reads == 'brainio' and not os.path.lexists(place) and isinstance(entry, dict)
            and entry.get('check') == 'identical' and Path(relative).name in builder.sha1):
        return brainio_home() / str(entry.get('sha1')) / Path(relative).name
    return place


def _name_unknown(destination: Path, listed: dict, files: dict) -> None:
    """Print, in one line, the files of the output that neither ``build.json`` nor the run names."""
    unknown = sorted(relative for relative in (path.relative_to(destination).as_posix()
                                               for path in destination.rglob('*') if not path.is_dir())
                     if relative not in listed and relative not in files and relative != 'build.json')
    if unknown:
        print(f'Not listed in build.json, left where they are: {", ".join(unknown[:_LISTED_FILES])}'
              + (f' and {len(unknown) - _LISTED_FILES} more' if len(unknown) > _LISTED_FILES else ''))


def _of_part(relative: str, part: str) -> bool:
    """Whether the file ``relative`` of an output is of ``part``: in the folder of the part (``subj01/betas.npy``),
    or a flat file of the part (``sub-01_test.nc`` of the part ``sub-01``)."""
    return relative.startswith(part + '/') or (relative.startswith(part + '_') and '/' not in relative[len(part):])


def _packaged_record(name: str, destination: Path, default: bool = False) -> dict:
    """The ``build.json`` of an existing output; it must be of ``name``. The ``default`` output with no
    ``build.json`` (files of an older version, or of the user) is an output that lists no file."""
    path = destination / 'build.json'
    if default and not os.path.lexists(path):
        return {'schema_version': 4, 'name': name, 'files': {}, 'parts': []}
    try:
        record = json.loads(path.read_text()) if path.is_file() else {}
    except (OSError, ValueError) as error:
        raise FileExistsError(f'{destination} exists and its build.json cannot be read ({error}); give a new '
                              'output folder') from None
    if not isinstance(record, dict) or not isinstance(record.get('files'), dict) or (
            'parts' in record and not isinstance(record['parts'], list)):
        record = {}
    if record.get('name') != name:
        raise FileExistsError(f'{destination} exists and is not a packaged output of {name} (its build.json); '
                              'give a new output folder')
    return record


def _listed(part: str, record: dict) -> bool:
    """Whether ``part`` is packaged in the output of ``record``: an output built whole lists no parts."""
    return 'parts' not in record or any(part == done or part.startswith(done + '/') for done in record['parts'])


def _same_file(built: Path, existing: Path) -> bool:
    """The same bytes, or the same content (a ``.npz`` file holds the time it was written)."""
    if sha1_hash(built) == sha1_hash(existing):
        return True
    if built.suffix == '.npz':
        import numpy as np
        with np.load(built) as one, np.load(existing) as other:
            return set(one) == set(other) and not any(
                _array_differences(one[key], other[key], key, exact=True) for key in one)
    content = _read(built)
    return content is not NO_PARSER and not _differences(content, _read(existing))


def _merge(name: str, builder: DataBuilder, staging: Path, destination: Path, read_place: Path, part: str | None,
           files: dict, record: dict, work: Path, placed: dict, command: str) -> None:
    """Put a build into the output that exists, whose ``build.json`` is ``record``.

    A file of the run (each file of a whole run; each file of the part of a part run) that the record lists and that
    has the bytes and sha1 recorded there is kept; one that is absent, changed or not listed is moved in (a hosted
    file of the default output is placed as a new build places it). A file that no part of the record or the run
    holds (shared by the parts, such as ``stimuli.csv``) must agree with an intact copy that exists, which is kept,
    on a part run and on a whole run. A file of the output that the record does not list and that the run does not
    write is left where it is and named. Each entry keeps the inputs that were not verified when its file was built
    (``not verified``) until the file is built again; ``build.json`` lists those of all its files.
    ``build.json`` is written last: a stop before it leaves moved files that the next run checks again.
    """
    listed, kept, place, differ = record['files'], {}, [], []
    if record.get('not verified') and not any('not verified' in entry for entry in listed.values()
                                              if isinstance(entry, dict)):     # an older record: of each file
        listed = {relative: {**entry, 'not verified': record['not verified']} if isinstance(entry, dict) else entry
                  for relative, entry in listed.items()}
    # A file of a part by its name: the run's part, or a part that the record names; every file of a builder that
    # takes no part. Each other file is shared, and a regenerated copy must agree with the intact one.
    parts = [part] if part else [*record.get('parts', []), *(entry.get('part') for entry in listed.values()
                                                            if isinstance(entry, dict) and entry.get('part'))]
    own = (lambda relative: '{part}' not in builder.build or any(_of_part(relative, done) for done in parts))
    for relative in files:
        entry = listed.get(relative)
        if entry is None or not _intact(_place_of(builder, destination, relative, entry), entry):
            place.append(relative)
        elif own(relative):
            kept[relative] = entry
        elif _same_file(staging / relative, destination / relative):    # a shared file: its origin is this run
            kept[relative] = {**{key: value for key, value in entry.items() if key != 'not verified'},
                              **{key: value for key, value in files[relative].items() if key == 'not verified'}}
        else:
            differ.append(relative)
    if differ:
        raise ValueError(f'{f"the part {part}" if part else "the whole build"} of {name} makes shared files that '
                         f'differ from those in {destination}, which another source built: {", ".join(differ)}. '
                         f'Delete {", ".join(str(destination / relative) for relative in differ)}, then run '
                         f'`{command}`: it builds them again from this source.')
    replaced = [relative for relative in place if relative not in listed and os.path.lexists(destination / relative)]
    for relative in place:          # each place is checked before any file is written
        writable_place(destination, relative)
    if builder.reads == 'brainio' and destination == read_place:
        _place_hosted(builder, staging, {relative: files[relative] for relative in place}, placed)
    for relative in place:
        if relative not in placed:
            (destination / relative).parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            os.replace(staging / relative, destination / relative)
        elif os.path.lexists(destination / relative):  # the loader reads it before the cache: the placed file too
            os.link(placed[relative], work / Path(relative).name)
            os.replace(work / Path(relative).name, destination / relative)
    merged = {**listed, **kept, **{relative: files[relative] for relative in place}} if part else {
        relative: kept.get(relative) or files[relative] for relative in files}
    wrong = [str(_place_of(builder, destination, relative, merged[relative])) for relative in files
             if not _intact(_place_of(builder, destination, relative, merged[relative]), merged[relative])]
    if wrong:                       # the file that the loader reads must be the one that build.json lists
        raise ValueError(f'{", ".join(wrong)} changed during the run: it is not the file that build.json would '
                         f'list, so build.json is not written. Run `{command}` again.')
    new = {**record, 'source': builder.source, 'files': merged, 'not verified': list(dict.fromkeys(
        line for entry in merged.values() if isinstance(entry, dict) for line in entry.get('not verified', [])))}
    if not new['not verified']:
        del new['not verified']
    if not part:
        new.pop('parts', None)
    elif 'parts' in record:     # an output built whole stays whole
        new['parts'] = [done for done in record['parts'] if done != part and not done.startswith(part + '/')] + [part]
    write_new(destination / 'build.json', lambda path: path.write_text(json.dumps(new, indent=2, allow_nan=False) + '\n'))
    shutil.rmtree(staging)
    print(f'{name}: kept {len(kept)} files that agree with build.json; built {len(place)}'
          + (f': {", ".join(place[:_LISTED_FILES])}' if place else '') + '.')
    if replaced:
        print(f'Replaced, as the build writes them (build.json did not list them): {", ".join(replaced[:_LISTED_FILES])}')
    _name_unknown(destination, merged, files)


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
    hosted = {relative: writable_place(brainio_home(), f"{entry['sha1']}/{Path(relative).name}")
              for relative, entry in files.items()
              if entry['check'] == 'identical' and Path(relative).name in builder.sha1}    # each checked first
    for relative, place in hosted.items():
        place.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        try:
            os.link(staging / relative, place)
        except FileExistsError:
            if place.is_file() and sha1_hash(place) == files[relative]['sha1']:
                continue
            raise FileExistsError(f'{place} appeared during the build and is not the registered file; '
                                  'it is kept: move it away, then run again.') from None
        placed[relative] = place                  # recorded at once: the link is done
        os.unlink(staging / relative)


def _report(name: str, builder: DataBuilder, destination: Path, read_place: Path,
            files: dict, placed: dict) -> None:
    print(f'Packaged {name}.')
    for index, (relative, entry) in enumerate(files.items()):
        if index == _LISTED_FILES:
            print(f'  ... and {len(files) - index} more files (all in build.json)')
            break
        counts = entry['counts']
        print(f"  {relative}  {entry['bytes']} bytes  sha1 {entry['sha1']}" + (f'  ({counts})' if counts else ''))
        largest = entry.get('largest sampled difference')
        print(f"    check: {entry['check']}" + ('' if largest is None else f' (the largest sampled difference {largest:.6g})'))
    # (i) where the data is now, (ii) whether the benchmarks read it there, (iii) the check.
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
            built = [relative for relative, entry in files.items()
                     if name in _READS_LOCAL_BUILD and entry['check'] in _READABLE[1:]]
            other = [relative for relative in files if relative not in identical + built]
            step = f'The loader reads a hosted file only at {brainio_home()}/<sha1>/<file name>.'
            if identical:
                step += f' One step remains for {", ".join(identical)}: run again without --output to place it there.'
            if built:
                step += (f' One step remains for {", ".join(built)}: run again without --output; the loader reads '
                         f'it in {read_place} when the build.json there states its check.')
            if other:
                step += (f' The loader accepts only the registered bytes, so no packaging run makes {", ".join(other)} '
                         'readable; the benchmarks read the hosted file.')
        elif builder.reads:
            step = (f'The benchmarks read {read_place}; one step remains: move the folder there, '
                    'or put a link there to it.')
        else:
            step = builder.writes
    elif builder.reads == 'brainio':
        built = [relative for relative, entry in files.items()
                 if name in _READS_LOCAL_BUILD and entry['check'] in _READABLE[1:]]
        kept = [relative for relative in files if Path(relative).name in builder.sha1
                and relative not in placed and relative not in built]
        unread = [relative for relative in files if Path(relative).name not in builder.sha1]
        step = 'The loader reads each placed file there in place of the download.' if placed else ''
        if built:
            step += (f' The loader reads {", ".join(built)} in {destination} before it asks for the hosted file '
                     '(its build.json states the check).')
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


def listing() -> str:
    """Each packaged dataset, where its source is expected and whether it is there."""
    lines = []
    for name in sorted(data_builder_registry):
        builder = _builder(name)
        if builder.cannot:
            where = 'cannot be packaged yet'
        elif not builder.build:
            where = 'nothing to package'
        elif builder.fetches:
            where = 'fetches its public source itself'
        else:
            folder = source_folder(name)
            where = f"{'found' if folder.exists() else 'missing'}: {folder}"
        lines.append(f'{name:28s} {where}')
    lines.append('')
    lines.append('Package one:  python -m brainscore.data package <name>')
    return '\n'.join(lines)

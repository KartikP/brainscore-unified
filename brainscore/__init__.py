"""
Brain-Score Unified: one package that scores models of any modality on brain and behavioral benchmarks.

This file holds the public names: the seven registries, the listings (``list_models`` to ``list_tools``), the
loaders (``load_model`` to ``load_tool``) and ``score``. A loader reads the unified registry first, then the
registries of brainscore_vision and brainscore_language, whose models it wraps in their domain adapter.

Map of the package:

- ``_registry.py``: ``_Registry``, the registry of one kind, which imports a plugin folder on request.
- ``_plugins.py``: how plugin folders are found (their registry lines, read without an import) and imported.
- ``_load_errors.py``: ``LoadError`` and the reason and next step of each known load failure.
- ``_metric_errors.py``: what to change when a metric of brainscore_vision stops on its data.
- ``_declared.py``: ``declares``, a registration that states the channels of its model.
- ``brainscore_model.py``, ``_model/``, ``model_helpers/``: ``BrainScoreModel`` and the parts it is made of.
- ``models/``, ``benchmarks/``, ``metrics/``, ``data/``, ``tools/``: the plugin folders of each kind.
- ``experiments/``, ``harnesses/``, ``visualization/``: experiments, environments and plots on top of a subject.
- ``validation/``: the test and release tools of the repository.
"""

import difflib
import sys
import time
from importlib.metadata import PackageNotFoundError as _PackageNotFoundError, version as _version
from brainscore_core.plugin_management.import_plugin import PluginNotFoundError
from typing import Dict, Any, Callable

from .brainscore_model import BrainScoreModel
from ._declared import _split_registry, check_loaded, declared_refusal, declares
from ._load_errors import LoadError, _explained
from ._model.recording import AbsentReadoutLayer as _AbsentReadoutLayer
from ._metric_errors import explained as _explained_metric
from ._plugins import _check_one_package_each, _outside_identifiers, _plugin_packages, _registered
from ._registry import _Registry
from .selection import (
    CompositeSelector, FunctionalSelection, IndexSelection, LayerSelector,
    RandomSelection, UnitSelection, UnitSelector,
)
from brainscore_core.contract import Subject
from brainscore_core.benchmarks import Benchmark
from brainscore_core.metrics import Metric, Score
from brainscore_core.compatibility import CompatibilityError, check_compatibility, ensure_legacy_benchmark_modalities
from brainscore_core.extraction_cache import weight_fingerprint_scope
from brainscore_core.memory import MemoryError as RunMemoryError
import numpy as np
import pandas as pd

__all__ = [
    'model_registry', 'benchmark_registry', 'metric_registry', 'data_registry', 'stimulus_set_registry',
    'data_builder_registry', 'tool_registry', 'LoadError', 'list_models', 'list_benchmarks', 'list_metrics',
    'list_data', 'list_tools',
    'load_model', 'load_benchmark', 'load_metric', 'load_dataset', 'load_stimulus_set', 'load_tool', 'score',
    'PluginNotFoundError', 'BrainScoreModel', 'declares',
    'CompositeSelector', 'FunctionalSelection', 'IndexSelection', 'LayerSelector', 'RandomSelection',
    'UnitSelection', 'UnitSelector', 'Subject', 'Benchmark', 'Metric', 'Score',
]

try:
    __version__ = _version('brainscore')    # the version of the installed package
except _PackageNotFoundError:               # files on the path that pip did not install
    __version__ = None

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


def _listing(registry: _Registry):
    """The identifiers of the unified registry ``registry`` (those on its registry lines and
    those another package registered), of each package of the entry point group
    ``brainscore.plugins`` (its name is the source) and of the registry of the same name in each of
    its domains (brainscore_vision, brainscore_language), with no plugin import. A package of the
    group that is not found, or an identifier on a registry line of two packages, raises ``LoadError``."""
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
    tables = [_listing(data_registry).assign(loader='load_dataset'),
              _listing(stimulus_set_registry).assign(loader='load_stimulus_set')]
    loaded = set(tables[0]['identifier']) | set(tables[1]['identifier'])
    built = _listing(data_builder_registry)
    tables.append(built[~built['identifier'].isin(loaded)].assign(loader='build only'))
    return pd.concat(tables, ignore_index=True)


def list_tools():
    """Every tool identifier ``load_tool`` can find, as a table of ``identifier`` and ``source`` (unified,
    or the name of an outside package). Nothing is imported to list them."""
    return _listing(tool_registry)


def _not_found(kind: str, identifier: str, sources: str, folder: str, listing: str = '',
               registry: str = '', near=()) -> KeyError:
    """The one message of a loader that finds no identifier. ``registry``: the registry whose
    line registers one of your own, named in the message; ``near``: the known identifiers, of
    which the near names are named."""
    lower = {known.lower(): known for known in near}
    close = [lower[known] for known in sorted(lower) if identifier.lower() in known or known in identifier.lower()]
    close = list(dict.fromkeys(close + [lower[known] for known in difflib.get_close_matches(
        identifier.lower(), list(lower), n=5, cutoff=0.6)]))[:5]
    near_names = f" Near names: {', '.join(close)}." if close else ''
    listed = f' {listing} lists them all.' if listing else ''
    own = f" Register one of your own with one line: {registry}['<identifier>'] = <loader>." if registry else ''
    return KeyError(
        f"{kind} identifier '{identifier}' not found in {sources} registries.{near_names}{listed} A folder "
        f"brainscore/{folder}/<name>/ registers the identifiers on the registry lines of its __init__.py; a plugin "
        f"in another package registers when you import that package.{own}")


def _known(registry: _Registry, unified: bool = True, domains: tuple | None = None) -> set:
    """The identifiers of ``registry`` that a loader can find, read without an import, for the near names of a
    "not found" message: those of the unified registry and of each package of the entry point group
    ``brainscore.plugins`` (``unified``), and those of the registries of ``domains`` (default: the domains of
    ``registry``)."""
    names = set(dict.keys(registry)) if unified else set()
    for package in _plugin_packages() if unified else ():
        names |= set(_registered(package, registry._folder, registry._name))
    for domain in registry._domains if domains is None else domains:
        names |= set(_registered(f'brainscore_{domain}', registry._folder, registry._name))
    return names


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
    registry, name = _split_registry(model_identifier)
    if registry == 'unified':
        if name not in model_registry:
            raise _not_found('Model', name, 'the unified', 'models', 'brainscore.list_models()',
                             near=_known(model_registry, domains=()))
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
    raise _not_found('Model', model_identifier, searched, 'models', 'brainscore.list_models()',
                     near=_known(model_registry, unified=registry != 'legacy'))


def _unified_model(name: str) -> Subject:
    """The model of the unified registration ``name``. Its ``identifier`` must be ``name``, so that the score and
    its provenance name one model; a statement of its channels must fit it."""
    factory = model_registry[name]
    # _explained: a download that does not reach the server
    try:
        with model_registry._explains_missing_package(name), _explained(name, 'unified', 'weights'):
            subject = factory()
    except _AbsentReadoutLayer as error:         # its text is of this package: the layer and the nearest names
        raise LoadError(f"'{name}' can't load: {error}") from error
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
    if benchmark_identifier in benchmark_registry:
        with (benchmark_registry._explains_missing_package(benchmark_identifier),
              _explained(benchmark_identifier, 'unified', 'data')):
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
                     'brainscore.list_benchmarks()', near=_known(benchmark_registry))


def load_metric(metric_identifier: str, *args, **kwargs) -> Metric:
    """Load a metric by its metric identifier.

    Checks the unified registry first, then falls back to the brainscore_vision
    registry. Metric factories may take arguments (e.g. a region or n_components),
    forwarded here. A brainscore_vision metric that stops on its data for a known reason (too few stimuli
    or units, an absent coordinate, a repeated stimulus) raises the same type of error with what to change.
    """
    if metric_identifier in metric_registry:
        with metric_registry._explains_missing_package(metric_identifier):
            return metric_registry[metric_identifier](*args, **kwargs)

    try:
        from brainscore_vision import load_metric as load_vision_metric
        return _explained_metric(load_vision_metric(metric_identifier, *args, **kwargs), metric_identifier)
    except PluginNotFoundError:
        pass

    raise _not_found('Metric', metric_identifier, 'unified or vision', 'metrics',
                     'brainscore.list_metrics()', near=_known(metric_registry))


def load_dataset(data_identifier: str, *args, **kwargs):
    """Load a dataset (DataAssembly) by its data identifier.

    Checks unified data plugins first, then falls back to the domain repos so
    ``brainscore.load_dataset`` remains the single entry point alongside
    load_model/load_benchmark/load_metric.
    """
    if data_identifier in data_registry:
        with (data_registry._explains_missing_package(data_identifier),
              _explained(data_identifier, 'unified', 'neural or behavioral data')):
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
                     'brainscore.list_data()', near=_known(data_registry))


def load_stimulus_set(data_identifier: str, *args, **kwargs):
    """Load a StimulusSet by its data identifier (unified first, then domain repos)."""
    if data_identifier in stimulus_set_registry:
        with (stimulus_set_registry._explains_missing_package(data_identifier),
              _explained(data_identifier, 'unified', 'stimulus set')):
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
                     'brainscore.list_data()', near=_known(stimulus_set_registry))


def load_tool(tool_identifier: str, **configuration: Any) -> Any:
    """Load a fresh tool by its tool identifier, with its configuration. A tool that saves its fitted
    state loads that state with ``artifact=<path>``."""
    if tool_identifier not in tool_registry:
        raise _not_found('Tool', tool_identifier, 'the unified', 'tools', 'brainscore.list_tools()',
                         'tool_registry', near=_known(tool_registry))
    with tool_registry._explains_missing_package(tool_identifier):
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
        identifier = _split_registry(asked)[1] if '/' in asked else asked     # 'legacy' alone is a plain name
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
    torch = sys.modules.get('torch')
    if torch is not None and isinstance(error, getattr(torch.cuda, 'OutOfMemoryError', ())):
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

    _t0 = time.time()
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
    result.attrs['runtime_sec'] = round(time.time() - _t0, 2)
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
    if isinstance(received, LegacyBenchmarkFacade):
        from .benchmarks._legacy_ceilings import state_legacy_ceiling
        state_legacy_ceiling(result, benchmark_id)
    return result


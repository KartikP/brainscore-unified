"""Model provenance: a registration's facts on its responses (``ProvenanceSubject``), and the
note a ``BrainScoreModel`` sends once per session about the parts it used (``session_entry``)."""
import sys
from copy import deepcopy
from dataclasses import replace
from typing import Mapping, Any

from brainscore_core.contract import Subject
from brainscore_core.streaming import Session


def _attach(provenance, event):
    from xarray import DataArray

    payload = event.payload
    if isinstance(payload, DataArray):
        payload = payload.assign_attrs(provenance=deepcopy(provenance))
    return replace(event, payload=payload,
                   meta={**event.meta, 'provenance': deepcopy(provenance)})


class ProvenanceSubject(Subject):
    """A response-metadata decorator; all declarations and lifecycle delegate.

    Delegated: the contract declarations (``identifier``, ``in_channels``,
    ``out_channels``, ``required_channels``, ``output_inputs``, ``traits``),
    ``participate``, ``reset``, and the optional declarations that pre-flight,
    the memory check and the legacy facade read when a subject has them
    (``OPTIONAL_DECLARATIONS``). An optional one the wrapped subject lacks is
    absent here too, so a subject with no visual field still has none.

    This adds no model ability or evaluation path. Assemblies share their data
    with the original response and receive a separate attrs dictionary. Each
    response gets its own metadata copy so consumers cannot rewrite later runs.
    """

    OPTIONAL_DECLARATIONS = ('visual_degrees', 'region_layer_map', 'probe_safe_regions')

    def __init__(self, subject: Subject, provenance: Mapping[str, Any]) -> None:
        self._subject = subject
        self._provenance = deepcopy(dict(provenance))

    @property
    def identifier(self) -> str:
        return self._subject.identifier

    @property
    def in_channels(self) -> set[str]:
        return self._subject.in_channels

    @property
    def out_channels(self) -> set[str]:
        return self._subject.out_channels

    @property
    def required_channels(self) -> set[str]:
        return self._subject.required_channels

    @property
    def output_inputs(self) -> Mapping[str, frozenset[str]]:
        return self._subject.output_inputs

    @property
    def traits(self) -> set[str]:
        return self._subject.traits

    def __getattr__(self, name: str) -> Any:
        if name in ProvenanceSubject.OPTIONAL_DECLARATIONS:
            return getattr(self._subject, name)
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def participate(self, session: Session) -> None:
        from brainscore_core.score_metadata import note_session
        # The registration's facts are their own provenance entry; the model notes its parts.
        # Noted at entry (the store state then); the base passes it on only if the session succeeds.
        note_session(session, provenance={'subject': getattr(self._subject, 'identifier', None),
                                          'registration': self._provenance})
        with session.rewriting_responses(lambda event: _attach(self._provenance, event)):
            self._subject.participate(session)

    def reset(self) -> None:
        self._subject.reset()


# The provenance note of one session of a BrainScoreModel (rule 6.3). The model notes it
# once, at the end of its body, with core's note_session; the Subject base passes it to the
# score only when the session succeeds. No response is changed.

NOT_STATED = 'not stated'


def state_settings_as(source=None, settings=None) -> None:
    """State, in the running session's part log, the settings ``source`` stated (an API part: provider, model,
    generation settings) and ``settings`` (a mapping) for the policy that the model is calling: for a policy
    that answers through another part, so the score's provenance names them. They go to the policy the model
    calls and notes, whatever callable wraps the one that states them. Nothing outside a model's policy call."""
    import json
    from brainscore._model import parts
    log = parts.active()
    if log is None or log.calling is None:
        return
    if source is not None and id(source) in log.settings:
        log.settings.setdefault(log.calling, set()).update(log.settings[id(source)])
    if settings:
        log.settings.setdefault(log.calling, set()).add(json.dumps(settings, sort_keys=True))


def _kind(part) -> str:
    """``<module>.<qualname>`` of a function or method, or of the class of any other part."""
    import inspect
    if part is None:
        return NOT_STATED
    named = part if inspect.isfunction(part) or inspect.ismethod(part) else type(part)
    module, qualname = getattr(named, '__module__', None), getattr(named, '__qualname__', None)
    return f'{module}.{qualname}' if module and qualname else NOT_STATED


def _one(values):
    """One value, a sorted list when the session saw several, or not stated when none."""
    values = sorted({str(value) for value in values})
    return NOT_STATED if not values else values[0] if len(values) == 1 else values


def _parameter_devices(parameters):
    """Where the part's parameters are: one device, or a sorted list.

    ``'not stated'`` when the parameters cannot tell where the part runs: none, a
    parameter on the meta device, or parameters on more than one device type (an
    automatic device map with offload keeps some on the CPU or on meta and moves
    them in for each call). Several devices of one type (two GPUs) are listed.
    """
    devices = {p.device for p in parameters}
    types = {device.type for device in devices}
    if not devices or 'meta' in types or len(types) > 1:
        return NOT_STATED
    return _one(devices)


def _facts(obj, settings) -> dict:
    """What a part states about itself, read once per session.

    A caching wrapper states the settings fingerprints of its calls (``settings``), where
    its network's parameters are, their dtypes, its batch size and, for a text wrapper, the
    token limit it cut each text at (``max_length``, also when the store is off). A network recorded by
    forward hooks states where its parameters are and their dtypes. An answer, reply or policy part
    of a hosted model API states its provider, model and generation settings (``settings``).
    Any other part (a plain function, the legacy ``PytorchWrapper``, another answer, reply,
    likelihood or policy callable, a readout classifier) states none of these. The device the inputs are sent
    to is not a fact of the part and is not recorded.
    """
    from brainscore.model_helpers.extractors import CachingExtractor
    facts = {'settings': NOT_STATED, 'parameter_devices': NOT_STATED, 'parameter_dtypes': NOT_STATED,
             'batch_size': NOT_STATED, 'max_length': NOT_STATED}
    network = getattr(obj, '_model', None) if isinstance(obj, CachingExtractor) else obj
    if isinstance(obj, CachingExtractor) or _is_network(obj):
        parameters = list(network.parameters()) if hasattr(network, 'parameters') else []
        facts.update(parameter_devices=_parameter_devices(parameters),
                     parameter_dtypes=_one(str(p.dtype) for p in parameters))
    if isinstance(obj, CachingExtractor):
        batch_size, max_length = getattr(obj, '_batch_size', None), getattr(obj, '_max_length', None)
        facts.update(settings=_one(settings or ()),
                     batch_size=batch_size if batch_size is not None else NOT_STATED,
                     max_length=max_length if max_length is not None else NOT_STATED)
    elif settings:
        facts.update(settings=_one(settings))    # an API part: provider, model, generation settings
    return facts


def _is_network(obj) -> bool:
    torch = sys.modules.get('torch')
    return torch is not None and isinstance(obj, torch.nn.Module)


def session_entry(model, session, log) -> dict:
    """The provenance entry of ``session``: every part that ran, as each call site noted it.

    One item per part and the requested outputs its calls served (``serves``); an output
    served by several parts is in each. ``layers`` are the layers the part's calls read;
    ``conversion`` maps an output to the conversion applied to that part's answer. A
    part that ran for no requested output (the readout fit) has ``serves: []``. A requested
    output that no noted call served has ``part: 'not stated'``. Nothing is looked up again.
    """
    items = []
    served = set()
    facts = {}      # the facts of each part object, read once in the session
    for record in log.records.values():
        obj = log.objects[record['object']]
        served |= set(record['serves'])
        if record['object'] not in facts:
            facts[record['object']] = _facts(obj, log.settings.get(record['object']))
        items.append({'part': record['part'], 'kind': _kind(obj), 'serves': list(record['serves']),
                      'layers': sorted(record['layers']), 'conversion': dict(record['conversion']),
                      **facts[record['object']]})
    for channel in sorted(set(session.outputs or ()) - served):
        items.append({'part': NOT_STATED, 'kind': NOT_STATED, 'serves': [channel], 'layers': [],
                      'conversion': {}, **_facts(None, None)})
    items.sort(key=lambda item: (item['serves'], item['part'], item['kind'], item['layers']))
    return {'subject': model.identifier, 'parts': items}


# The scoring stack: the packages of every benchmark's and metric's arithmetic, and the base torch. A stated
# environment never changes them, so a score from it measures the model with the coordinated ruler.
_SCORING_STACK = ('numpy', 'scipy', 'scikit-learn', 'pandas', 'xarray', 'torch')
# Builds for one torch build (CPU or one CUDA version): their files differ by package index, so they are stated
# with one exact version in requirements.txt and installed from the index of the installed torch, not locked.
_PLATFORM_BUILDS = ('torchaudio', 'torchvision', 'torchcodec')


def _requirements(path) -> list:
    """``[(Requirement, [sha256 hashes])]`` of a pip file: continuations joined, comments dropped; any other
    pip option is refused (a stated environment names its index in the one command, not in its files)."""
    import re
    from pathlib import Path
    from packaging.requirements import Requirement
    from brainscore import LoadError
    path = Path(path)
    if not path.is_file():
        raise LoadError(f'{path} is missing: a stated model environment has requirements.txt and '
                        'requirements.lock in its plugin folder.')
    found = []
    for line in path.read_text().replace('\\\n', ' ').splitlines():
        line = line.split('#')[0].strip()
        if not line:
            continue
        spec, *hashes = re.split(r'\s+--hash=', line)
        if spec.startswith('-') or ' -' in spec:
            raise LoadError(f'{path}: {line!r} holds a pip option; only requirements and their hashes go here.')
        found.append((Requirement(spec.strip()), [h.strip() for h in hashes]))
    return found


def _exact(requirement) -> str:
    """The one version of an ``==`` requirement, else ``''``."""
    (spec,) = requirement.specifier if len(requirement.specifier) == 1 else (None,)
    return spec.version if spec is not None and spec.operator == '==' and '*' not in spec.version else ''


def _file_faults(needed, locked) -> list:
    """What the two files of a stated environment break: the scoring stack, an unlocked or unhashed package, a
    platform build in the lock or without one exact version."""
    from packaging.utils import canonicalize_name
    lock = {canonicalize_name(r.name): (r, hashes) for r, hashes in locked}
    faults = [f'{r} changes the scoring stack ({", ".join(_SCORING_STACK)}), which a stated environment keeps'
              for r, _ in needed + locked if canonicalize_name(r.name) in _SCORING_STACK]
    for name, (r, hashes) in lock.items():
        if name in _PLATFORM_BUILDS:
            faults.append(f'{r} is a platform build: state it in requirements.txt, not in the lock')
        elif not _exact(r) or '+' in _exact(r) or not hashes or not all(h.startswith('sha256:') for h in hashes):
            faults.append(f'{r}: a lock line is one exact version (no build tag) with the sha256 of its files')
    for r, _ in needed:
        name = canonicalize_name(r.name)
        if not r.specifier:
            faults.append(f'{r}: requirements.txt states a version constraint for each package the model needs')
        elif name in _PLATFORM_BUILDS:
            if not _exact(r):
                faults.append(f'{r}: a platform build is stated with one exact version')
        elif name not in lock or not r.specifier.contains(_exact(lock[name][0]), prereleases=True):
            faults.append(f'{r}: the lock holds no version of it that the line allows')
    return faults


def stated_environment(folder) -> dict:
    """Check the environment a model plugin states, before any download, and return its record.

    A plugin folder states its environment in two pip files. ``requirements.txt`` names what the model code
    needs, each with a version; the load is refused when an installed version does not match. Every package
    it names is in ``requirements.lock`` with one exact version and the sha256 of its files, except a platform
    build (torchaudio, torchvision, torchcodec), which it states with one exact version and which comes from
    the package index of the installed torch. The lock holds the rest of the environment the model ran in; it
    is installed, not checked, so a patch difference of a dependency does not refuse a load: the record states
    it. A plugin whose files would change the scoring stack (numpy, scipy, scikit-learn, pandas, xarray, torch)
    is refused, and so is a platform build of another torch build than the installed torch.

    The one command of the refusal installs the lock with ``--require-hashes`` and then only the platform
    builds, each in its own step from the package index of the installed torch's build, so nothing the lock
    holds is resolved again. A stated environment is used only for the plugin that states it.

    Returns the record a registration states under ``stated_environment``: ``plugin``, ``requirements`` (the
    lines of requirements.txt), ``installed`` (the version of every package of the two files and of the
    scoring stack, ``'not installed'`` when absent) and ``differs_from_lock`` (``{package: {'locked': ...,
    'installed': ...}}``, empty when the installed versions are the locked ones).

    Limit: a score from a stated environment is outside the bit-for-bit reference table, which holds the
    coordinated environment only.
    Limit: a platform build without a build tag (a PyPI build) is not compared with the torch build.
    """
    from importlib.metadata import PackageNotFoundError, version
    from pathlib import Path
    from packaging.utils import canonicalize_name
    from packaging.version import Version
    from brainscore import LoadError
    folder = Path(folder)
    needed, locked = _requirements(folder / 'requirements.txt'), _requirements(folder / 'requirements.lock')
    faults = _file_faults(needed, locked)
    if faults:
        raise LoadError(f'The stated environment of {folder.name} cannot be used: {"; ".join(faults)}.')
    installed = {}
    for name in [canonicalize_name(r.name) for r, _ in needed + locked] + list(_SCORING_STACK):
        try:
            installed.setdefault(name, version(name))
        except PackageNotFoundError:
            installed.setdefault(name, 'not installed')
    torch_build = Version(installed['torch']).local if installed['torch'] != 'not installed' else None
    wrong = []
    for r, _ in needed:
        name = canonicalize_name(r.name)
        have = installed[name]
        if have == 'not installed' or not r.specifier.contains(have, prereleases=True):
            wrong.append(f'{r} (installed: {have})')
        elif name in _PLATFORM_BUILDS and Version(have).local and torch_build and Version(have).local != torch_build:
            wrong.append(f'{r} built for torch +{torch_build} (installed: {have})')
    if wrong:
        place = f'~/.brain-score/environments/{folder.name}'
        # Each platform build in its own step, from the index of the installed torch's build (PyPI when torch
        # has no build tag, as on macOS), so a build that index lacks fails by its own name.
        index = f' --index-url https://download.pytorch.org/whl/{torch_build}' if torch_build else ''
        last = ''.join(f' && {place}/bin/python -m pip install --no-deps {r}{index}'
                       for r, _ in needed if canonicalize_name(r.name) in _PLATFORM_BUILDS)
        raise LoadError(
            f"The model of {folder.name} needs {', '.join(wrong)}. Next step: from the coordinated environment, "
            f"make its environment with one command: python -m venv --system-site-packages {place} && "
            f"{place}/bin/python -m pip install --no-deps --require-hashes -r '{folder / 'requirements.lock'}'"
            f"{last}; then run with {place}/bin/python.")
    differs = {canonicalize_name(r.name): {'locked': _exact(r), 'installed': installed[canonicalize_name(r.name)]}
               for r, _ in locked if installed[canonicalize_name(r.name)] != _exact(r)}
    return {'plugin': folder.name, 'requirements': [str(r) for r, _ in needed], 'installed': installed,
            'differs_from_lock': differs}

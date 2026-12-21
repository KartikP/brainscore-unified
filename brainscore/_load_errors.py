"""The errors of a load that fails for a known reason: ``LoadError`` and the reason and next step of each cause
(a private file, a server that does not answer, a download that no longer exists, a missing package)."""
import re
import urllib.error
from pathlib import Path
from brainscore_core.plugin_management.import_plugin import PluginNotFoundError, PluginDependencyError



class LoadError(RuntimeError):
    """A registered model or benchmark that cannot load here, with the reason and a next step."""

    __module__ = 'brainscore'       # users catch and see it as brainscore.LoadError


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
        if _urllib_no_answer(error):
            return error
        error = error.__cause__ or error.__context__
    return None


def _urllib_no_answer(error) -> bool:
    """Whether ``error`` is the ``URLError`` of a request that got no answer (torch.hub downloads with urllib). An
    ``HTTPError`` is an answer. So is a refused certificate; an absent local file (``file://``) and a wrong address
    (a text as the reason) are no request to a server."""
    return (isinstance(error, urllib.error.URLError) and not isinstance(error, urllib.error.HTTPError)
            and isinstance(error.reason, OSError)
            and not isinstance(error.reason, (FileNotFoundError, IsADirectoryError, PermissionError))
            and type(error.reason).__name__ != 'SSLCertVerificationError')


# transformers raises a plain OSError when the Hub gives no file and the cache has none (no network, or
# HF_HUB_OFFLINE=1); its chain often holds no error of a request library, so the start of its text counts.
_HUB_NO_FILE = re.compile(r"We couldn't connect to '|Can't load [^']{1,60}'[^']*'\. If you were trying to load it from ")


def _hub_file_absent(error) -> bool:
    """Whether an error (or one it was raised from) says that a file of the Hugging Face Hub is not in the cache
    and did not come from the Hub."""
    while error is not None:
        if type(error).__name__ == 'LocalEntryNotFoundError' or (
                type(error) is OSError and _HUB_NO_FILE.match(str(error))):
            return True
        error = error.__cause__ or error.__context__
    return False


def _private(error) -> bool:
    """Whether a request for a file was refused: a 403, with or without credentials. A file that the
    request reaches is public; a refused one is private. A missing credential or network with no
    refusal is not a refusal: that error stays as it is."""
    return any(status == 403 or code in ('403', 'AccessDenied') for name, status, code in _chain(error))


# The stimulus sets of a data identifier whose build does not write them: the hosted image sets of the vision
# benchmarks (the build of ``allen2022-nsd`` writes its responses).
_HOSTED_STIMULI = {'allen2022-nsd', 'allen2022-nsd-1000'}
# The stimulus sets that also read the THINGS images, which the things-images builder puts in place.
_THINGS_IMAGES = {'cneuromod-things', 'hebart2023-things-fmri', 'things-eeg2'}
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
    from brainscore import data_builder_registry     # brainscore imports this module first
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
                f"({type(failure).__name__}; the error above has the "
                f"{'cause' if isinstance(failure, urllib.error.URLError) else 'address'}). Next step: check the network "
                f"connection and any proxy setting (HTTPS_PROXY, HTTP_PROXY), or the server that the plugin connects "
                f"to, then load it again.") from error
        if _hub_file_absent(error) and not _gone(error):
            raise LoadError(   # no text of the cause here too
                f"'{self.identifier}' can't load: a file of its {self.files} is not in the local Hugging Face cache "
                f"and did not come from the Hugging Face Hub (the error above names the repository). Next step: check "
                f"the network connection and any proxy setting (HTTPS_PROXY, HTTP_PROXY), unset HF_HUB_OFFLINE if it "
                f"is set, then load it again.") from error
        if self.domain == 'unified':        # only the texts above; a missing package: _Registry._explains_missing_package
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

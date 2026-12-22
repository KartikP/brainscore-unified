"""Build a data identifier from its original source, or list the data identifiers.

    python -m brainscore.data                         each data identifier: its loaders or build only, its build
    python -m brainscore.data package <data identifier> [--source <folder>] [--output <new folder>] [--part <part>]
                                                        [--accept-licence]
    python -m brainscore.data <data identifier>       how to get its files
"""
import argparse
import sys
from urllib.parse import urlsplit
import os
import re
import subprocess
import urllib.error

from . import local
from .packaging import _builder, _build_command, listing, package_data


def _causes(error):
    """``error``, each error it was raised from, and the errors that a list argument holds (core's fetch raises
    ``Exception([signed, unsigned])``)."""
    seen, queue = set(), [error]
    while queue:
        error = queue.pop(0)
        if error is None or id(error) in seen:
            continue
        seen.add(id(error))
        yield error
        listed = error.args[0] if len(error.args) == 1 and isinstance(error.args[0], list) else []
        queue += [error.__cause__, error.__context__, *(e for e in listed if isinstance(e, BaseException))]


def _address(value) -> str | None:
    """Scheme, host name and port of ``value``, an address from a structured place, with no path, parameters, user
    information, query or fragment (a path can hold a session value); ``None`` when the original value holds a
    white-space or control character, or does not parse as an address with a scheme and a host."""
    value = str(value)
    if any(c.isspace() or not c.isprintable() for c in value):     # urlsplit removes tab and newline characters
        return None
    try:
        parts = urlsplit(value)
        host, port = parts.hostname, parts.port
    except ValueError:
        return None
    if not parts.scheme or not host:
        return None
    host = f'[{host}]' if ':' in host else host
    return f'{parts.scheme}://{host}' + (f':{port}' if port is not None else '')


def _command_failure(error) -> str:
    """The cause of a failed command, as fixed text: its name, its exit status, and whether the last line of its
    error output (used to select the class only, never shown) is an access refusal or a network failure."""
    stderr = error.stderr.decode(errors='replace') if isinstance(error.stderr, bytes) else error.stderr or ''
    cause = next((line.strip() for line in reversed(stderr.splitlines()) if line.strip()), '')
    words = error.cmd if isinstance(error.cmd, (list, tuple)) and error.cmd else ['command']
    stopped = f'the command `{os.path.basename(str(words[0]))}` stopped with exit status {int(error.returncode)}'
    if re.search(r'AccessDenied|Access Denied|Forbidden|Unauthorized|\b40[13]\b|InvalidAccessKeyId|'
                 r'SignatureDoesNotMatch|ExpiredToken|AllAccessDisabled', cause, re.I):
        return (f'{stopped}: the source refused the request, so the files are private or need access. The Access '
                'line of the plugin README (section Rebuild) says how to get access.')
    if re.search(r'Could not connect|EndpointConnection|timed? ?out|Connection (?:refused|reset|aborted)|'
                 r'name resolution|not known|nodename|unreachable|getaddrinfo', cause, re.I):
        return f'{stopped}: no connection to the source. Check the network, then run the command again.'
    return (f'{stopped}. Check the network and the Access line of the plugin README (section Rebuild), then run '
            'the command again.')


def _status_code(cause) -> int | None:
    """The HTTP status of a failed request, from the error or from its S3 answer; ``None`` when it states none."""
    code, response = getattr(cause, 'code', None), getattr(cause, 'response', None)
    if isinstance(response, dict):          # an S3 answer
        code = response.get('ResponseMetadata', {}).get('HTTPStatusCode') or response.get('Error', {}).get('Code')
    try:
        return int(code)
    except (TypeError, ValueError):
        return None


def _refusal_advice(code: int | None) -> str:
    """The cause and the remedy of a request that the source answered with the HTTP status ``code``."""
    return (f'the source refused the request (HTTP {code}): the file is private or needs access. The Access '
            'line of the plugin README (section Rebuild) says how to get access.' if code in (401, 403) else
            f'the file is not at that address (HTTP {code}): the data plugin records an address that no '
            'longer holds it. Please tell a maintainer, with this line.' if code in (404, 410) else
            f'the source answered HTTP {code}. Run the command again later.')


def _no_connection(cause) -> bool:
    """Whether ``cause`` is a request that reached no source (no address, no route, a time-out)."""
    return isinstance(cause, urllib.error.URLError) or type(cause).__name__ in (
        'EndpointConnectionError', 'ConnectTimeoutError', 'ReadTimeoutError') or isinstance(
        cause, (ConnectionError, TimeoutError))


def _download_failure(name: str, error) -> str | None:
    """One line for a refused or failed download of a build: the scheme and host of the address, when the error
    states one, the cause and the remedy; ``None`` for an error that is not a failed download."""
    for cause in _causes(error):
        address = getattr(cause, 'url', None) or getattr(cause, 'filename', None)
        code = _status_code(cause)
        if isinstance(cause, urllib.error.HTTPError) or (isinstance(getattr(cause, 'response', None), dict) and code):
            text = _refusal_advice(code)
        elif _no_connection(cause):
            address = address or getattr(cause, 'kwargs', {}).get('endpoint_url')
            reason = getattr(cause, 'reason', None)
            kind = type(reason if isinstance(reason, BaseException) else cause).__name__
            text = f'no connection to the source ({kind}). Check the network, then run the command again.'
        elif isinstance(cause, subprocess.CalledProcessError) and any('://' in str(word) for word in cause.cmd):
            address = next((word for word in cause.cmd if _address(word)), None)
            text = _command_failure(cause)
        else:
            continue
        shown = _address(address) if address else None
        return f'{name}: the download' + (f' of {shown}' if shown else '') + f' failed: {text}'
    return None


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        print(listing())
        return 0
    if argv[0] not in ('package', '-h', '--help'):
        from brainscore import data_builder_registry, data_registry, stimulus_set_registry
        if argv[0] not in data_builder_registry and (argv[0] in data_registry or argv[0] in stimulus_set_registry):
            print(f'{argv[0]}: no local build; its loader reads the hosted files.')
            return 0
        try:
            builder = _builder(argv[0])
        except ValueError as error:
            print(error)
            return 1
        asset = builder.reads if builder.reads in dict.keys(local.REGISTRY) else argv[0]
        print(local.REGISTRY[asset].instructions() if asset in local.REGISTRY
              else f'{argv[0]}: {_build_command(argv[0])}. Access: {builder.access}')
        return 0
    parser = argparse.ArgumentParser(prog='python -m brainscore.data', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    package = commands.add_parser('package', help='Build a data identifier from its original source')
    package.add_argument('data_identifier')
    package.add_argument('--source', help='the folder of the original source data')
    package.add_argument('--output', help='a new folder in place of the place where the benchmarks read the data')
    package.add_argument('--part', help='a part of a large dataset, when its plugin can package one (its README says how)')
    package.add_argument('--accept-licence', action='store_true',
                         help='accept the licence of the data, when its plugin downloads it only then (its README says so)')
    args = parser.parse_args(argv)
    try:
        package_data(args.data_identifier, source=args.source, output=args.output, part=args.part,
                     accept_licence=args.accept_licence)
    except (ValueError, FileNotFoundError, FileExistsError, PermissionError, ImportError,
            NotImplementedError, RuntimeError) as error:
        parser.exit(2, '\n'.join([str(error), *getattr(error, '__notes__', ())]) + '\n')
    except Exception as error:
        line = _download_failure(args.data_identifier, error)
        if line is None:
            raise
        parser.exit(2, '\n'.join([line, *getattr(error, '__notes__', ())]) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

"""Package a data plugin from its original source, or list the plugins and local assets.

    python -m brainscore.data                       each plugin's source place, and the local assets
    python -m brainscore.data package <name> [--source <folder>] [--output <new folder>] [--part <part>]
    python -m brainscore.data <asset name>          how to obtain one local asset
"""
import argparse
import sys

from . import local
from .packaging import listing, package_data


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


def _safe(text) -> str:
    """``text`` cut to 200 characters: each address with no user information, query or fragment (a proxy address
    holds its password in the first, a signed address its signature in the second), no AWS access key and no value
    of a word that names a secret."""
    import re
    text = re.sub(r'([A-Za-z][\w+.-]*://)(?:[^\s/?#"\'<>]*@)?([^\s?#"\'<>]*)(?:[?#][^\s"\'<>]*)?', r'\1\2', str(text))
    text = re.sub(r'\b(?:AKIA|ASIA)[A-Z0-9]{16}\b', '<key>', text)
    return re.sub(r'(?i)([\w-]*(?:secret|token|signature|credential|password)[\w-]*)\s*=\s*\S+', r'\1=<hidden>',
                  text)[:200]


def _command_failure(error) -> str:
    """The cause of a failed command: the last line of its error output, made safe, and whether it is an access
    refusal or a network failure."""
    import re
    stderr = error.stderr.decode(errors='replace') if isinstance(error.stderr, bytes) else error.stderr or ''
    cause = _safe(next((line.strip() for line in reversed(stderr.splitlines()) if line.strip()), ''))
    stopped = f'the command `{error.cmd[0]}` stopped with exit status {error.returncode}'
    stopped += f' ({cause})' if cause else ''
    if re.search(r'AccessDenied|Access Denied|Forbidden|Unauthorized|\b40[13]\b|InvalidAccessKeyId|'
                 r'SignatureDoesNotMatch|ExpiredToken|AllAccessDisabled', cause, re.I):
        return (f'{stopped}: the source refused the request, so the files are private or need access. The Access '
                'line of the plugin README (section Rebuild) says how to get access.')
    if re.search(r'Could not connect|EndpointConnection|timed? ?out|Connection (?:refused|reset|aborted)|'
                 r'name resolution|not known|nodename|unreachable|getaddrinfo', cause, re.I):
        return f'{stopped}: no connection to the source. Check the network, then run the command again.'
    return (f'{stopped}. Check the network and the Access line of the plugin README (section Rebuild), then run '
            'the command again.')


def _download_failure(name: str, error) -> str | None:
    """One line for a refused or failed download of a build: the address, when the error states one, the cause
    and the remedy; ``None`` for an error that is not a failed download."""
    import subprocess
    import urllib.error
    for cause in _causes(error):
        address, code = getattr(cause, 'url', None) or getattr(cause, 'filename', None), getattr(cause, 'code', None)
        response = getattr(cause, 'response', None)
        if isinstance(response, dict):          # an S3 answer
            code = response.get('ResponseMetadata', {}).get('HTTPStatusCode') or response.get('Error', {}).get('Code')
        try:
            code = int(code)
        except (TypeError, ValueError):
            code = None
        if isinstance(cause, urllib.error.HTTPError) or (isinstance(response, dict) and code):
            text = (f'the source refused the request (HTTP {code}): the file is private or needs access. The Access '
                    'line of the plugin README (section Rebuild) says how to get access.' if code in (401, 403) else
                    f'the file is not at that address (HTTP {code}): the data plugin records an address that no '
                    'longer holds it. Please tell a maintainer, with this line.' if code in (404, 410) else
                    f'the source answered HTTP {code}. Run the command again later.')
        elif isinstance(cause, urllib.error.URLError) or type(cause).__name__ in (
                'EndpointConnectionError', 'ConnectTimeoutError', 'ReadTimeoutError') or isinstance(
                cause, (ConnectionError, TimeoutError)):
            address = address or getattr(cause, 'kwargs', {}).get('endpoint_url')
            text = (f'no connection to the source ({_safe(getattr(cause, "reason", None) or cause)}). Check the '
                    'network, then run the command again.')
        elif isinstance(cause, subprocess.CalledProcessError) and any('://' in str(word) for word in cause.cmd):
            address = next(str(word) for word in cause.cmd if '://' in str(word))
            text = _command_failure(cause)
        else:
            continue
        return f'{name}: the download' + (f' of {_safe(address)}' if address else '') + f' failed: {text}'
    return None


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        print(listing())
        print()
        print(local.format_status())
        return 0
    if argv[0] not in ('package', '-h', '--help'):
        if argv[0] not in local.REGISTRY:
            print(f'unknown asset {argv[0]!r}; known: {sorted(local.REGISTRY)}')
            return 1
        print(local.REGISTRY[argv[0]].instructions())
        return 0
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    package = commands.add_parser('package', help='Package a data plugin from its original source')
    package.add_argument('name')
    package.add_argument('--source', help='the folder of the original source data')
    package.add_argument('--output', help='a new folder in place of the place where the benchmarks read the data')
    package.add_argument('--part', help='a part of a large dataset, when its plugin can package one (its README says how)')
    args = parser.parse_args(argv)
    try:
        package_data(args.name, source=args.source, output=args.output, part=args.part)
    except (ValueError, FileNotFoundError, FileExistsError, PermissionError, ImportError,
            NotImplementedError, RuntimeError) as error:
        parser.exit(2, '\n'.join([str(error), *getattr(error, '__notes__', ())]) + '\n')
    except Exception as error:
        line = _download_failure(args.name, error)
        if line is None:
            raise
        parser.exit(2, '\n'.join([line, *getattr(error, '__notes__', ())]) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

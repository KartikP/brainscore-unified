"""Package a data plugin from its original source, or list the plugins and local assets.

    python -m brainscore.data                       each plugin's source place, and the local assets
    python -m brainscore.data package <name> [--source <folder>] [--output <new folder>] [--part <part>]
                                             [--accept-licence]
    python -m brainscore.data <asset name>          how to obtain one local asset
"""
import argparse
import sys

from . import local, packaging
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
            text = (f'no connection to the source ({getattr(cause, "reason", None) or cause}). Check the network, then '
                    'run the command again.')
        elif isinstance(cause, subprocess.CalledProcessError) and any('://' in str(word) for word in cause.cmd):
            address = next(str(word) for word in cause.cmd if '://' in str(word))
            text = (f'the command `{cause.cmd[0]}` stopped with exit status {cause.returncode}. Check the network, '
                    'then run the command again.')
        else:
            continue
        return f'{name}: the download' + (f' of {address}' if address else '') + f' failed: {text}'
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
    package.add_argument('--accept-licence', action='store_true',
                         help='accept the licence of the data, when its plugin downloads it only then (its README says so)')
    args = parser.parse_args(argv)
    packaging._accept_licence = 'yes' if args.accept_licence else 'no'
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
    finally:
        packaging._accept_licence = 'no'
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

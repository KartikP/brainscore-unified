"""``python -m brainscore.doctor`` — is this environment able to score?

Two things silently produce wrong or missing results: dependency versions
outside the range scoring is verified against, and user-supplied data that is
not where the code expects. Both are reported here, in one command, before a
run rather than during one.

This exists because several environments tend to accumulate on one machine and
the drifted one is not obviously distinguishable from the good one at a glance.
The interpreter path is printed first for that reason: knowing *which* env
answered is usually the whole question.
"""

import argparse
import platform
import re
import sys
from pathlib import Path


__all__ = ['report', 'main']


def _dependency_rows():
    from brainscore_core.environment_check import describe_env
    return describe_env()


# Imported, not just version-checked: a wheel built for another NumPy (pyarrow
# 26 under NumPy 1.26) installs cleanly and passes `pip check`, then fails here.
IMPORT_CHECKS = ('numpy', 'pandas', 'pyarrow', 'scipy', 'sklearn', 'xarray', 'torch', 'transformers')


def _import_rows():
    import importlib
    rows = []
    for name in IMPORT_CHECKS:
        try:
            importlib.import_module(name)
            rows.append((name, None))
        except Exception as error:      # ImportError, or an ABI error raised during import
            rows.append((name, f'{type(error).__name__}: {error}'.splitlines()[0]))
    return rows


# The platforms with a full lock (every package at one version): (sys.platform, machine,
# Python major.minor) -> the lock file in unified/install. Elsewhere only the bounds apply.
# brainscore.validation.integration accepts the Linux Pythons that this table names.
LOCKS = {('linux', 'x86_64', '3.14'): 'lock-linux-py314-cu132.txt'}
# Installed from their checkouts, not from the lock. pip, setuptools and wheel are locked
# like every other distribution: the environment fingerprint counts them.
_NOT_LOCKED = {'brainscore', 'brainscore-core', 'brainscore-vision', 'brainscore-language'}


def _normalized(name):
    return re.sub(r'[-_.]+', '-', name).lower()


def read_lock(path):
    """``{normalized name: version}`` of a lock file; None as the version of a package
    pinned to a git commit (``name @ git+...@<commit>``). Option and comment lines are skipped."""
    lock = {}
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith(('#', '-')):
            continue
        if ' @ ' in line:
            lock[_normalized(line.split(' @ ', 1)[0])] = None
        else:
            name, version = line.split('==', 1)
            lock[_normalized(name)] = version
    return lock


def read_lock_python(path):
    """The Python of a lock file, from its line ``# python==<three numbers>``; None if absent."""
    match = re.search(r'^# python==(\d+\.\d+\.\d+)$', Path(path).read_text(), re.MULTILINE)
    return match.group(1) if match else None


def python_difference(lock_python, installed_python):
    """The report line for a Python other than the lock's, or None."""
    if lock_python is None:
        return f'{"python":<28s} the lock names no Python'
    if installed_python != lock_python:
        return f'{"python":<28s} {installed_python:<20s} lock {lock_python}'
    return None


def lock_differences(lock, installed):
    """One line for each package that differs from the lock: absent, another version, or not
    in the lock. ``installed`` is ``{normalized name: version}``."""
    lines = []
    for name in sorted(set(lock) | set(installed)):
        if name in _NOT_LOCKED:
            continue
        if name not in installed:
            lines.append(f'{name:<28s} not installed        lock {lock[name] or "(git commit)"}')
        elif name not in lock:
            lines.append(f'{name:<28s} {installed[name]:<20s} not in the lock')
        elif lock[name] is not None and installed[name] != lock[name]:
            lines.append(f'{name:<28s} {installed[name]:<20s} lock {lock[name]}')
    return lines


def _lock_file():
    """The lock of this platform in the unified checkout, or None (no lock for the platform,
    or an install without the checkout's install folder)."""
    key = (sys.platform, platform.machine(), f'{sys.version_info[0]}.{sys.version_info[1]}')
    name = LOCKS.get(key)
    if name is None:
        return None
    import brainscore
    path = Path(brainscore.__file__).resolve().parents[1] / 'install' / name
    return path if path.is_file() else None


def _installed_distributions():
    """``{normalized name: version}``: the fingerprint's inventory (startup entries, first one counts)."""
    from brainscore_core.environment_check import environment_distributions
    return {name: version for name, (version, _distribution) in environment_distributions().items()}


# The four Brain-Score packages: (module, distribution).
PACKAGES = (('brainscore', 'brainscore'), ('brainscore_core', 'brainscore-core'),
            ('brainscore_vision', 'brainscore_vision'), ('brainscore_language', 'brainscore_language'))


def _package_rows():
    """``(module, version, commit, found)`` of each Brain-Score package: None for a version or a commit that
    is not known; ``found`` is False when Python finds no files of the package. The commit comes from
    ``code_commit``, which also gives the ``code_commits`` of each score: the commit of the checkout that
    holds the package, or None (an installed wheel, or a checkout whose commit cannot be read)."""
    import importlib.metadata
    import importlib.util
    from brainscore_core.environment_check import code_commit
    rows = []
    for module, distribution in PACKAGES:
        try:
            version = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            version = None
        spec = importlib.util.find_spec(module)     # finds the files without an import of the package
        origin = spec.origin if spec is not None else None
        rows.append((module, version, code_commit(Path(origin).resolve().parent) if origin else None,
                     spec is not None))
    return rows


def _asset_rows():
    from brainscore.data import local
    return local.status()


def report(*, lock=False):
    """Human-readable environment report. Returns (text, n_problems).

    Without ``lock``, a difference from the full lock of this platform is information: only
    the count is printed. With ``lock``, each difference is listed and counted as a problem."""
    lines, problems = [], 0

    lines.append(f'interpreter  {sys.executable}')
    # conda names the env in the path; a venv usually does too.
    parts = sys.executable.split('/')
    if 'envs' in parts:
        lines.append(f'environment  {parts[parts.index("envs") + 1]}')
    lines.append('')

    # What a report of a problem names: the version and the commit that runs.
    lines.append('packages (version, commit of the checkout)')
    for module, version, commit, found in _package_rows():
        if version is None and not found:
            lines.append(f'  {module:<20s} not installed')
        else:
            lines.append(f'  {module:<20s} {version or "version not known":<12s} {commit or "commit not known"}')
    lines.append('')

    lines.append('dependencies (versions scoring is verified against)')
    for package, installed, expected, ok in _dependency_rows():
        if installed is None:
            mark, detail = '--', f'not installed        {expected}'
            problems += 1
        elif ok:
            mark, detail = 'ok', f'{installed:<20s} {expected}'
        else:
            mark, detail = 'XX', f'{installed:<20s} {expected}  <- outside'
            problems += 1
        lines.append(f'  {mark} {package:<14s} {detail}')

    lines.append('')
    lines.append('imports')
    for package, error in _import_rows():
        if error is None:
            lines.append(f'  ok {package}')
        else:
            lines.append(f'  XX {package:<14s} {error}')
            problems += 1

    from brainscore_core.environment_check import math_threads, environment_fingerprint
    lines.append('')
    # The value every score's software carries: scores compare bit for bit only when it is equal.
    lines.append(f'environment fingerprint  {environment_fingerprint()}')
    # Also in every score's software: the threads change the last digits, so they must be equal too.
    lines.append(f'math threads             {math_threads()}')

    lock_file = _lock_file()
    lines.append('')
    if lock_file is None:
        lines.append('full lock    none for this platform; the bounds above apply '
                     f'(locked platforms: {", ".join(" ".join(key) for key in LOCKS)})')
        lines.append('             other package versions are expected here, and a score made here is never compared bit '
                     'for bit with one of a locked platform: the environment fingerprints differ')
    else:
        differences = lock_differences(read_lock(lock_file), _installed_distributions())
        python = python_difference(read_lock_python(lock_file), platform.python_version())
        if python:
            differences.insert(0, python)
        lines.append(f'full lock    {lock_file.name}: {len(differences)} package(s) differ')
        if lock:
            for difference in differences:
                lines.append(f'  XX {difference}')
            problems += len(differences)
        else:
            lines.append('             information, not a problem: a comparison with the scoring platform '
                         'needs an install with `bash setup.sh --lock` and `python -m brainscore.doctor --lock`')

    lines.append('')
    lines.append('user-supplied data (benchmarks needing it will say so)')
    for row in _asset_rows():
        lines.append(f"  {'ok' if row['present'] else '--'} {row['name']:<20s} "
                     f"{row['kind']:<12s} {row['path']}")
    lines.append('')

    dependency_problems = problems
    from brainscore_core.preflight import check_cache_directory
    from ._cache_drives import absent_drive_problems
    absent = absent_drive_problems()
    for text in absent.values():
        lines.append(f'cache folder  XX {text}')
        problems += 1
    if 'RESULTCACHING_HOME' not in absent:      # the check below would make the folder
        try:
            cache = check_cache_directory()
            lines.append(f'result cache  {cache if cache is not None else "disabled"}')
        except OSError as error:
            lines.append(f'result cache  XX {error}')
            problems += 1
    lines.append('')

    if problems:
        lines.append(f'{problems} environment problem(s). Resolve the errors above before scoring.')
        if dependency_problems:
            lines.append('Dependency mismatches can make scoring wrong rather than merely broken: '
                         'install with the pinned versions (unified/install/setup.sh, or pip install '
                         'with -c unified/install/v2-constraints.txt; see the unified README).')
        if lock_file is not None and lock:
            lines.append('On this platform `bash setup.sh --lock` installs every package at the '
                         'version of the full lock (unified/docs/guides/install.md).')
    else:
        lines.append('Dependencies are within bounds. Missing data assets above '
                     'are only needed by the benchmarks that name them; run '
                     '`python -m brainscore.data <data identifier>` for how to obtain one.')
    return '\n'.join(lines), problems


def main(argv=None):
    parser = argparse.ArgumentParser(prog='python -m brainscore.doctor', description='Is this environment able to score?')
    parser.add_argument('--lock', action='store_true',
                        help='list each difference from the full lock of this platform as a problem')
    arguments = parser.parse_args([] if argv is None else argv)
    if arguments.lock and _lock_file() is None:
        print('--lock compares with a full lock, and this install has none: a full lock exists only for '
              f'{", ".join(" ".join(key) for key in LOCKS)}, in an install from the unified checkout. '
              'Run python -m brainscore.doctor without --lock.', file=sys.stderr)
        return 2
    text, problems = report(lock=arguments.lock)
    print(text)
    return 1 if problems else 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))

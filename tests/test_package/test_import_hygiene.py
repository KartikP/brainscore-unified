"""Criterion-2 guard: ``import brainscore`` must not pull heavy ML deps.

``import brainscore`` imports no plugin folder: a folder is imported when one of its identifiers
is asked for, so the check of every registration is a test of its own. Runs in a FRESH subprocess because other tests in the session may already have
imported torch.

Two checks read the source with ``ast`` and import nothing: the library modules (every module that is not in a plugin
folder ``brainscore/<kind>/<name>/``) have no import cycle at the top of their files, and no library module imports a
plugin folder, except those of ``PLUGIN_IMPORTS``.
"""
import ast
import subprocess
import sys

from brainscore.validation.source_checks import HEAVY
from tests.architecture_support import compare, imports, module_name, package_root, python_files

ROOT = package_root('brainscore')
KIND_FOLDERS = ('data', 'metrics', 'benchmarks', 'models', 'tools')    # each holds plugin folders <kind>/<name>/

# Library modules that import a plugin folder (target: empty; the list can only shrink).
PLUGIN_IMPORTS = {
    'tools/algonauts2025_predictions.py',    # the scoring of the Algonauts 2025 benchmark
    'harnesses/mario/__init__.py',           # the CNeuroMod packaging of the recorded game sessions
}


def test_import_brainscore_does_not_load_heavy_deps():
    code = (
        "import sys, brainscore\n"
        f"heavy = {HEAVY!r}\n"
        "loaded = [m for m in heavy if m in sys.modules]\n"
        "assert not loaded, f'import brainscore eagerly loaded {loaded}'\n"
        "print('OK')\n"
    )
    _run_fresh(code)


def test_no_plugin_registration_loads_a_heavy_package():
    # ``import brainscore`` imports no plugin folder, so every folder is imported here by name.
    _run_fresh(
        "import sys, brainscore\n"
        "brainscore._plugins._import_plugins(registries=brainscore._REGISTRIES)\n"
        f"loaded = [m for m in {HEAVY!r} if m in sys.modules]\n"
        "assert not loaded, f'the plugin registrations loaded {loaded}'\n"
        "print('OK')\n")


def test_import_brainscore_and_its_listings_import_no_plugin_folder():
    _run_fresh(
        "import sys, brainscore\n"
        "assert 'unified' in set(brainscore.list_models()['source'])\n"
        "assert 'unified' in set(brainscore.list_benchmarks()['source'])\n"
        "assert 'linear-probe' in set(brainscore.list_tools()['identifier'])\n"
        # A plugin folder is a package one level below a kind folder; a plain module is a helper.
        "plugins = [m for m, module in list(sys.modules.items()) if m.count('.') == 2\n"
        "           and m.split('.')[:2] in (['brainscore', k] for k in ('models', 'benchmarks', 'data', 'metrics', 'tools'))\n"
        "           and hasattr(module, '__path__')]\n"
        "assert not plugins, f'import brainscore imported the plugin folders {plugins}'\n"
        "print('OK')\n")


def test_import_brainscore_loads_neither_the_coggym_harness_nor_the_ewok_preparation():
    """Named regressions: these two modules once loaded at import."""
    _run_fresh(
        "import sys, brainscore\n"
        "assert 'brainscore.harnesses.coggym' not in sys.modules\n"
        "assert 'brainscore.data.ewok.data_packaging.prepare' not in sys.modules\n"
        "print('OK')\n")


def _run_fresh(code: str) -> None:
    r = subprocess.run([sys.executable, '-c', code],
                       capture_output=True, text=True)
    assert r.returncode == 0, f"stdout={r.stdout!r}\nstderr={r.stderr!r}"
    assert 'OK' in r.stdout


def test_loading_a_light_model_still_works():
    """The deferred factory still resolves: chance-baseline has no heavy deps
    and must load through the normal path."""
    import brainscore
    model = brainscore.load_model('chance-baseline')
    assert model is not None


def _plugin_folder(relative_path: str) -> bool:
    parts = relative_path.split('/')
    return len(parts) > 2 and parts[0] in KIND_FOLDERS


def _library():
    """{dotted module name: (relative path, source)} of the library modules, tests not included."""
    found = {}
    for path, source in python_files(ROOT):
        name = path.split('/')[-1]
        if _plugin_folder(path) or name.startswith('test') or name == 'conftest.py' or 'tests' in path.split('/'):
            continue
        found[module_name('brainscore', path).removesuffix('.__init__')] = (path, source)
    return found


def _top_level(source: str) -> ast.Module:
    tree = ast.parse(source)
    return ast.Module(body=[node for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom))],
                      type_ignores=[])


def test_library_modules_import_each_other_without_a_cycle():
    """An edge is the module that a top-level import names (``from a.b import c`` names ``a.b``), as the nearest
    library module; a cycle of such edges makes the order of imports decide what a module finds."""
    library = _library()
    graph = {}
    for name, (path, source) in library.items():
        edges = set()
        for module, _ in imports(_top_level(source), module_name('brainscore', path)):
            while module and module not in library:
                module = module.rpartition('.')[0]
            if module and module != name:
                edges.add(module)
        graph[name] = edges
    cycles, done = [], set()

    def visit(name, trail):
        if name in trail:
            cycles.append(trail[trail.index(name):] + [name])
            return
        if name in done:
            return
        for target in sorted(graph[name]):
            visit(target, trail + [name])
        done.add(name)
    for name in sorted(graph):
        visit(name, [])
    assert not cycles, f'import cycles at the top of library modules: {cycles}'


def test_no_library_module_imports_a_plugin_folder():
    """A plugin folder is imported on request (its identifier is asked for); a library module that imports one makes
    the library depend on that plugin."""
    found = set()
    for name, (path, source) in _library().items():
        for module, names in imports(source, module_name('brainscore', path)):
            for target in [module] + [f'{module}.{alias}' for alias in names]:
                parts = target.split('.')
                if (len(parts) > 2 and parts[0] == 'brainscore' and parts[1] in KIND_FOLDERS
                        and (ROOT / parts[1] / parts[2] / '__init__.py').is_file()):
                    found.add(path)
    compare(found, PLUGIN_IMPORTS, 'library modules that import a plugin folder')

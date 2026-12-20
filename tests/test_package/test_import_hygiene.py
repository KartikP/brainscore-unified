"""Criterion-2 guard: ``import brainscore`` must not pull heavy ML deps.

``import brainscore`` imports no plugin folder: a folder is imported when one of its identifiers
is asked for, so the check of every registration is a test of its own. Runs in a FRESH subprocess because other tests in the session may already have
imported torch.
"""
import subprocess
import sys

from brainscore.validation.source_checks import HEAVY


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
        "assert 'linear-probe' in brainscore.list_tools()\n"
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

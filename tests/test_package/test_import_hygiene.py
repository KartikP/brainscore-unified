"""Criterion-2 guard: ``import brainscore`` must not pull heavy ML deps.

Each plugin __init__ defers ``from .model import get_model`` into its factory,
so importing the package stays light — torch/transformers/cv2/sklearn load
only when a model is actually loaded, not when a vision-only or language-only
user imports the package. Runs in a FRESH subprocess because other tests in
the session may already have imported torch.
"""
import subprocess
import sys

HEAVY = ('torch', 'torchvision', 'timm', 'transformers', 'cv2', 'sklearn')


def test_import_brainscore_does_not_load_heavy_deps():
    code = (
        "import sys, brainscore\n"
        f"heavy = {HEAVY!r}\n"
        "loaded = [m for m in heavy if m in sys.modules]\n"
        "assert not loaded, f'import brainscore eagerly loaded {loaded}'\n"
        # A plugin's __init__.py can import its model.py or benchmark.py at the top, as a brainscore_vision
        # plugin does, when that file loads no heavy package at its own top (they go inside its functions).
        "assert brainscore.model_registry and brainscore.benchmark_registry\n"
        "print('OK')\n"
    )
    _run_fresh(code)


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

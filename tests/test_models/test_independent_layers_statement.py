"""Each model plugin that builds a PytorchWrapper states that its layers can be recorded apart, or is listed
here with the reason it does not: without the statement a region is answered in one event (no parts).

The statement is true for a network that PytorchWrapper runs in eval mode with no gradient on every call and
that keeps no state between calls: each layer then has the same values recorded alone or with others.

The test reads the source (a syntax tree, not text): loading a plugin needs its weights, so a test of the
loaded object cannot run offline."""
import ast
from pathlib import Path

import brainscore

MODELS = Path(brainscore.__file__).parent / 'models'
# Plugins whose layers the code does not show to be independent; they answer a region in one event.
NOT_SHOWN = {'voneresnet_50_non_stochastic': 'VOneNet takes noise_mode from the checkpoint; the code does not show it'}


def _wrapper_names(tree) -> set:
    """The local names of PytorchWrapper in a module (an import may rename it)."""
    return {alias.asname or alias.name for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
            for alias in node.names if alias.name == 'PytorchWrapper'}


def _states(scope) -> bool:
    """Whether ``scope`` sets ``independent_layers = True`` (an attribute of an object, or a class attribute)."""
    for node in ast.walk(scope):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) and node.value.value is True:
            for target in node.targets:
                if (isinstance(target, ast.Attribute) and target.attr == 'independent_layers') or \
                        (isinstance(target, ast.Name) and target.id == 'independent_layers'):
                    return True
    return False


def _unstated(path: Path) -> list:
    """The functions that build a PytorchWrapper and the classes that extend it, with no statement."""
    tree = ast.parse(path.read_text(encoding='utf-8'))
    names = _wrapper_names(tree)
    missing = []
    for scope in ast.walk(tree):
        if isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
            builds = any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in names
                         for node in ast.walk(scope))
        elif isinstance(scope, ast.ClassDef):
            builds = any(isinstance(base, ast.Name) and base.id in names for base in scope.bases)
        else:
            continue
        if builds and not _states(scope):
            missing.append(f'{path.parent.name}/{path.name}:{scope.lineno} {scope.name}')
    return missing


def _plugin_files() -> dict:
    """``{plugin folder: [files that name PytorchWrapper]}``, test files left out."""
    found = {}
    for path in sorted(MODELS.glob('*/**/*.py')):
        if not path.name.startswith('test') and _wrapper_names(ast.parse(path.read_text(encoding='utf-8'))):
            found.setdefault(path.relative_to(MODELS).parts[0], []).append(path)
    return found


def test_every_plugin_that_builds_a_pytorchwrapper_states_independent_layers():
    plugins = _plugin_files()
    assert plugins, 'no plugin imports PytorchWrapper: the scan found nothing'
    missing = [entry for folder, paths in plugins.items() if folder not in NOT_SHOWN
               for path in paths for entry in _unstated(path)]
    assert not missing, (f'{missing} build or extend a PytorchWrapper with no statement. State '
                         '`<wrapper>.independent_layers = True` in the same function (or the class) when a layer '
                         'has the same values recorded alone or with others (module docstring), or list the '
                         'plugin in NOT_SHOWN with the reason.')
    assert set(NOT_SHOWN) <= set(plugins), f'{set(NOT_SHOWN) - set(plugins)} no longer use a PytorchWrapper'


def test_the_reader_finds_a_missing_statement_in_each_form(tmp_path):
    source = ('from x import PytorchWrapper as Wrapper\n'
              'def stated():\n    w = Wrapper()\n    w.independent_layers=True\n    return w\n'
              'def unstated():\n    # independent_layers = True only in a comment\n    return Wrapper()\n'
              'class Extended(Wrapper):\n    pass\n'
              'class StatedClass(Wrapper):\n    independent_layers = True\n')
    path = tmp_path / 'model.py'
    path.write_text(source)
    assert [entry.split(' ')[1] for entry in _unstated(path)] == ['unstated', 'Extended']


def test_blip2_fits_its_pca_one_layer_at_a_time(monkeypatch):
    """A call that records many layers (a shared call) fits them in one layer's memory: each fit sees one layer."""
    from types import SimpleNamespace
    import torch
    from brainscore_vision.model_helpers.activations.pca import LayerPCA
    from brainscore.models.blip2_opt_2_7b.model import picture_extractor
    seen = []
    monkeypatch.setattr(LayerPCA, '_compute_pcas',
                        lambda self, identifier, layers, *args: seen.append(list(layers)) or {l: None for l in layers})
    wrapper = picture_extractor(SimpleNamespace(vision_model=torch.nn.Linear(2, 2)), None, 'made-up-blip2')
    [pca] = [hook for hook in wrapper._extractor._batch_activations_hooks.values() if isinstance(hook, LayerPCA)]
    pca._compute_pcas('made-up-blip2', ['a', 'b', 'c'], 3, 'fingerprint')
    assert wrapper.independent_layers is True and seen == [['a'], ['b'], ['c']]

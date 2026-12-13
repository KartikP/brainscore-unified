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
# A copy of the model template lands in MODELS, so the template states it too.
TEMPLATE = Path(__file__).parents[2] / 'templates' / 'new_model' / 'model.py'
# Plugins whose layers the code does not show to be independent; they answer a region in one event.
NOT_SHOWN = {'voneresnet_50_non_stochastic': 'VOneNet takes noise_mode from the checkpoint; the code does not show it'}


def _wrapper_names(tree) -> set:
    """The local names of PytorchWrapper in a module (an import may rename it)."""
    return {alias.asname or alias.name for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
            for alias in node.names if alias.name == 'PytorchWrapper'}


def _is_wrapper(node, names) -> bool:
    """``node`` names PytorchWrapper: an imported name, or an attribute of a module (``pt.PytorchWrapper``)."""
    return (isinstance(node, ast.Name) and node.id in names) or \
        (isinstance(node, ast.Attribute) and node.attr == 'PytorchWrapper')


def _own(scope):
    """The nodes of ``scope``, not those of the functions and classes it nests."""
    stack = list(ast.iter_child_nodes(scope))
    while stack:
        node = stack.pop()
        yield node
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            stack.extend(ast.iter_child_nodes(node))


def _stated(scope) -> set:
    """What ``scope`` sets ``independent_layers = True`` on: the object (``w`` of ``w.independent_layers``), or
    ``''`` for a class attribute."""
    stated = set()
    for node in _own(scope):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) and node.value.value is True:
            for target in node.targets:
                if isinstance(target, ast.Attribute) and target.attr == 'independent_layers':
                    stated.add(ast.unparse(target.value))
                elif isinstance(target, ast.Name) and target.id == 'independent_layers':
                    stated.add('')
    return stated


def _unstated(path: Path) -> list:
    """Each PytorchWrapper that a function builds with no statement on the object it is assigned to, and each
    class that extends PytorchWrapper with no statement."""
    tree = ast.parse(path.read_text(encoding='utf-8'))
    names = _wrapper_names(tree)
    missing = []
    for scope in ast.walk(tree):
        if isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
            own = list(_own(scope))
            stated = _stated(scope)
            targets = {id(node.value): [ast.unparse(t) for t in node.targets]
                       for node in own if isinstance(node, ast.Assign)}
            missing += [f'{path.parent.name}/{path.name}:{node.lineno} {scope.name}' for node in own
                        if isinstance(node, ast.Call) and _is_wrapper(node.func, names)
                        and not set(targets.get(id(node), ())) & stated]
        elif isinstance(scope, ast.ClassDef):
            if any(_is_wrapper(base, names) for base in scope.bases) and '' not in _stated(scope):
                missing.append(f'{path.parent.name}/{path.name}:{scope.lineno} {scope.name}')
    return missing


def _plugin_files() -> dict:
    """``{plugin folder or shared module: [files that name PytorchWrapper]}``, test files left out. A shared module
    of the plugins (``models/_timm.py``) builds the wrapper of its plugins, so it is read too."""
    found = {}
    for path in sorted(MODELS.glob('*.py')) + sorted(MODELS.glob('*/**/*.py')):
        tree = ast.parse(path.read_text(encoding='utf-8'))
        if not path.name.startswith('test') and (_wrapper_names(tree) or any(
                _is_wrapper(node, ()) for node in ast.walk(tree))):
            found.setdefault(path.relative_to(MODELS).parts[0], []).append(path)
    return found


def test_every_plugin_that_builds_a_pytorchwrapper_states_independent_layers():
    plugins = _plugin_files()
    assert plugins, 'no plugin imports PytorchWrapper: the scan found nothing'
    missing = [entry for folder, paths in plugins.items() if folder not in NOT_SHOWN
               for path in paths for entry in _unstated(path)] + _unstated(TEMPLATE)
    assert not missing, (f'{missing} build or extend a PytorchWrapper with no statement. State '
                         '`<wrapper>.independent_layers = True` in the same function (or the class) when a layer '
                         'has the same values recorded alone or with others (module docstring), or list the '
                         'plugin in NOT_SHOWN with the reason.')
    assert set(NOT_SHOWN) <= set(plugins), f'{set(NOT_SHOWN) - set(plugins)} no longer use a PytorchWrapper'


def test_the_reader_finds_a_missing_statement_in_each_form(tmp_path):
    source = ('from x import PytorchWrapper as Wrapper\n'
              'import x as pt\n'
              'def stated():\n    w = Wrapper()\n    w.independent_layers=True\n    return w\n'
              'def unstated():\n    # independent_layers = True only in a comment\n    return Wrapper()\n'
              'def by_module():\n    return pt.PytorchWrapper()\n'
              'def one_of_two():\n    a = Wrapper()\n    a.independent_layers = True\n    b = Wrapper()\n'
              '    return a, b\n'
              'def outer():\n    w = Wrapper()\n    def inner(v):\n        v.independent_layers = True\n'
              '    return inner\n'
              'class Extended(Wrapper):\n    pass\n'
              'class StatedClass(Wrapper):\n    independent_layers = True\n')
    path = tmp_path / 'model.py'
    path.write_text(source)
    assert sorted(entry.split(' ')[1] for entry in _unstated(path)) == \
        ['Extended', 'by_module', 'one_of_two', 'outer', 'unstated']


def test_blip2_fits_its_pca_one_layer_at_a_time(tmp_path, monkeypatch):
    """A session of two regions records both layers in one call; the PCA fits each layer on its own corpus call."""
    import numpy as np
    import torch
    from PIL import Image
    from brainscore import BrainScoreModel
    from brainscore.models.blip2_opt_2_7b.model import picture_extractor
    from brainscore_core.streaming_helpers import stimulus_session
    from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet
    paths = []
    for i in range(4):
        paths.append(str(tmp_path / f'{i}.png'))
        Image.fromarray(np.full((8, 8, 3), 40 * i, dtype=np.uint8)).save(paths[-1])
    monkeypatch.setattr('brainscore_vision.model_helpers.activations.pca._get_imagenet_val',
                        lambda num_images: paths[2:])                       # the corpus: two local pictures

    def processor(images, return_tensors):
        return {'pixel_values': torch.tensor(np.stack([np.asarray(i, dtype=np.float32).transpose(2, 0, 1)
                                                       for i in images]))}
    network = torch.nn.Sequential(torch.nn.Conv2d(3, 2, 3), torch.nn.ReLU(), torch.nn.Conv2d(2, 2, 3))
    wrapper = picture_extractor(type('Blip', (), {'vision_model': network})(), processor, 'made-up-blip2')
    calls = []
    call = type(wrapper).__call__
    monkeypatch.setattr(type(wrapper), '__call__', lambda self, stimuli, layers, **kwargs: calls.append(
        (isinstance(stimuli, list), list(layers))) or call(self, stimuli, layers, **kwargs))
    stimuli = StimulusSet({'stimulus_id': ['a', 'b'], 'image_path': paths[:2]})
    stimuli.identifier = 'made-up-pictures'
    model = BrainScoreModel('made-up-blip2', extractor={'vision': wrapper}, region_layer_map={'V1': '0', 'IT': '2'})
    model.participate(stimulus_session(stimuli, ['neural:V1', 'neural:IT']))
    assert calls == [(False, ['0', '2']), (True, ['0']), (True, ['2'])]

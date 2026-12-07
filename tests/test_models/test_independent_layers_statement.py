"""Each model plugin that builds a PytorchWrapper states that its layers can be recorded apart, or is listed
here with the reason it does not: without the statement a region is answered in one event (no parts)."""
from pathlib import Path

import brainscore

MODELS = Path(brainscore.__file__).parent / 'models'
# Plugins whose layers the code does not show to be independent; they answer a region in one event.
NOT_SHOWN = {'voneresnet_50_non_stochastic': 'VOneNet takes noise_mode from the checkpoint; the code does not show it'}


def _builders() -> dict:
    """``{plugin folder: [files that build a PytorchWrapper]}``, test files left out."""
    found = {}
    for path in sorted(MODELS.glob('*/**/*.py')):
        if not path.name.startswith('test') and 'PytorchWrapper(' in path.read_text(encoding='utf-8'):
            found.setdefault(path.relative_to(MODELS).parts[0], []).append(path)
    return found


def test_every_plugin_that_builds_a_pytorchwrapper_states_independent_layers():
    builders = _builders()
    assert builders, 'no plugin builds a PytorchWrapper: the scan found nothing'
    missing = [str(path.relative_to(MODELS)) for folder, paths in builders.items() if folder not in NOT_SHOWN
               for path in paths if 'independent_layers = True' not in path.read_text(encoding='utf-8')]
    assert not missing, (f'{missing} build a PytorchWrapper with no statement. State '
                         '`<wrapper>.independent_layers = True` when a layer has the same values recorded alone '
                         'or with others (eval mode, no state between calls), or list the plugin in NOT_SHOWN '
                         'with the reason.')
    assert set(NOT_SHOWN) <= set(builders), f'{set(NOT_SHOWN) - set(builders)} no longer build a PytorchWrapper'

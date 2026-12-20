"""A loader that finds no identifier says how a plugin registers."""
import pytest

import brainscore

pytestmark = pytest.mark.unit


@pytest.mark.parametrize('load,folder', [
    (brainscore.load_model, 'models'),
    (brainscore.load_benchmark, 'benchmarks'),
    (brainscore.load_metric, 'metrics'),
    (brainscore.load_dataset, 'data'),
    (brainscore.load_stimulus_set, 'data'),
    (brainscore.load_tool, 'tools'),
])
def test_says_a_plugin_folder_registers_by_its_presence(load, folder):
    with pytest.raises(KeyError) as raised:
        load('no-such-plugin-x7')
    message = str(raised.value)
    assert "'no-such-plugin-x7' not found" in message
    assert (f'A folder brainscore/{folder}/<name>/ registers the identifiers on the registry lines '
            'of its __init__.py') in message
    assert 'a plugin in another package registers when you import that package' in message


@pytest.mark.parametrize('load,typed,near', [
    (brainscore.load_model, 'unified/hmx', 'hmax'),
    (brainscore.load_tool, 'linear-prob', 'linear-probe'),
])
def test_names_the_near_names_of_a_typing_mistake(load, typed, near):
    with pytest.raises(KeyError) as raised:
        load(typed)
    message = str(raised.value)
    assert f'Near names: {near}' in message
    assert message.index('Near names') < message.index('lists them all')


def test_tool_message_names_the_listing_and_the_registry_line():
    with pytest.raises(KeyError) as raised:
        brainscore.load_tool('no-such-tool-x7')
    message = str(raised.value)
    assert message.startswith("\"Tool identifier 'no-such-tool-x7' not found in the unified registries.")
    assert 'brainscore.list_tools() lists them all' in message
    assert "tool_registry['<identifier>'] = <loader>" in message

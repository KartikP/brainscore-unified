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
    assert (f'a folder brainscore/{folder}/<name>/ is imported when an identifier on a registry line '
            'of its __init__.py is asked for') in message
    assert 'a plugin in another package registers when you import that package' in message


def test_tool_message_names_the_listing_and_the_registry_line():
    with pytest.raises(KeyError) as raised:
        brainscore.load_tool('no-such-tool-x7')
    message = str(raised.value)
    assert message.startswith("\"Tool identifier 'no-such-tool-x7' not found in the unified registries.")
    assert 'brainscore.list_tools() lists them all' in message
    assert "tool_registry['<identifier>'] = <loader>" in message

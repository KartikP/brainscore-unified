"""Tools register as models do: one line in a plugin folder, imported when a tool is asked for."""
import subprocess
import sys

import pytest
import torch

import brainscore
from brainscore import list_tools, load_tool, tool_registry
from brainscore_core import Perturbation, Selection, StateChange
from tests.heavy_import import heavy_import_message

MINIMAL = {
    'ablate': {'targets': ['population']},
    'contrastive-steering': {'target': 'population'},
    'intervene': {'change': StateChange(kind='ablation', target=Selection(layer='population'),
                                        perturbation=Perturbation(kind='zero'))},
    'leace': {'target': 'population'},
    'linear-probe': {'target': 'population'},
    'patch-activity': {'targets': ['population'], 'reference': {}},
    'record-activity': {'targets': ['population']},
    'record-behavior': {},
    'record-io': {},
    'record-neural': {'regions': ['IT']},
    'record-percept': {'target': torch.nn.Identity()},
    'record-reasoning': {},
    'scale-activity': {'targets': ['population'], 'factor': 0.5},
}


def test_the_minimal_configurations_cover_every_registered_tool():
    missing, extra = sorted(set(list_tools()['identifier']) - set(MINIMAL)), sorted(set(MINIMAL) - set(list_tools()['identifier']))
    assert not missing, (f'add a minimal configuration for {missing} to MINIMAL in tests/test_tools/test_tool_registry.py: '
                         'the next test loads every registered tool with it, offline')
    assert not extra, f'MINIMAL names tools that are not registered: {extra}; remove their lines'


@pytest.mark.parametrize('identifier', sorted(MINIMAL))
def test_each_registered_tool_loads_through_the_one_loader(identifier):
    if identifier == 'leace':
        pytest.importorskip('concept_erasure')       # an optional package
    tool = load_tool(identifier, **MINIMAL[identifier])
    assert tool is not load_tool(identifier, **MINIMAL[identifier])      # a fresh tool each time
    assert tool.identifier == identifier          # .identifier is the tool identifier; .name a label


def test_the_tools_are_listed_in_the_table_form_of_the_other_kinds():
    tools, models = list_tools(), brainscore.list_models()
    assert list(tools.columns) == list(models.columns) == ['identifier', 'source']
    assert set(tools['source']) == {'unified'} and list(tools['identifier']) == sorted(tools['identifier'])


def test_an_unknown_tool_raises_and_names_the_listing():
    with pytest.raises(KeyError) as raised:
        load_tool('no-such-tool')
    assert 'brainscore.list_tools() lists them all' in str(raised.value)


class _CountOutputs:
    def __init__(self, start=0):
        self.count = start


def test_a_tool_of_your_own_is_one_registry_line():
    tool_registry['own-tool-check'] = _CountOutputs
    try:
        assert 'own-tool-check' in set(list_tools()['identifier'])
        assert load_tool('own-tool-check', start=2).count == 2
        with pytest.raises(ValueError, match='already registered'):
            tool_registry['own-tool-check'] = lambda: None        # no silent replacement
    finally:
        del tool_registry['own-tool-check']
    assert 'own-tool-check' not in set(list_tools()['identifier'])


def test_importing_the_package_and_listing_the_tools_import_no_tool_module_and_no_model_library():
    code = (
        "import sys, brainscore, brainscore.tools\n"
        "assert 'linear-probe' in set(brainscore.list_tools()['identifier'])\n"
        "loaded = [m for m in ('brainscore.tools.builtin', 'brainscore.tools.linear_probe', 'brainscore.tools.leace',\n"
        "                      'brainscore.tools.contrastive_steering', 'brainscore.experiments',\n"
        "                      'torch', 'transformers', 'sklearn') if m in sys.modules]\n"
        "assert not loaded, loaded\n"
    )
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert result.returncode == 0, heavy_import_message('Importing brainscore.tools', result.stderr)


def test_a_tool_asked_for_imports_its_plugin_folder_and_a_load_imports_its_module():
    code = (
        "import sys, brainscore\n"
        "assert 'linear-probe' in brainscore.tool_registry\n"
        "assert 'brainscore.tools.builtin' in sys.modules\n"
        "assert 'brainscore.tools.linear_probe' not in sys.modules\n"
        "brainscore.load_tool('linear-probe', target='population')\n"
        "assert 'brainscore.tools.linear_probe' in sys.modules\n"
    )
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-2000:]

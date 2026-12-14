"""The tools that ship in Brain-Score: one registry line for each.

Each loader imports the module of its tool when the tool is loaded, so importing this folder
imports no tool module and no model library.
"""
from importlib import import_module

from brainscore import tool_registry


def _lazy(module: str, name: str, fitted: bool = False):
    """A loader of the class ``name`` of ``module``, imported at load time. ``fitted``: the
    class loads a saved, fitted tool with ``artifact=<path>``."""
    def load(**configuration):
        tool = getattr(import_module(module), name)
        if fitted and 'artifact' in configuration:
            return tool.load(configuration.pop('artifact'), **configuration)
        return tool(**configuration)
    return load


tool_registry['ablate'] = _lazy('brainscore.experiments', 'Ablate')
tool_registry['contrastive-steering'] = _lazy('brainscore.tools.contrastive_steering', 'ContrastiveSteering',
                                              fitted=True)
tool_registry['intervene'] = _lazy('brainscore.experiments', 'Intervene')
tool_registry['linear-probe'] = _lazy('brainscore.tools.linear_probe', 'LinearProbe', fitted=True)
tool_registry['leace'] = _lazy('brainscore.tools.leace', 'LEACE', fitted=True)
tool_registry['patch-activity'] = _lazy('brainscore.experiments', 'PatchActivity')
tool_registry['record-activity'] = _lazy('brainscore.experiments', 'RecordActivity')
tool_registry['record-behavior'] = _lazy('brainscore.experiments', 'RecordBehavior')
tool_registry['record-percept'] = _lazy('brainscore.tools.percept_window', 'PerceptWindow')
tool_registry['record-io'] = _lazy('brainscore.experiments', 'RecordInputsOutputs')
tool_registry['record-neural'] = _lazy('brainscore.experiments', 'RecordNeural')
tool_registry['record-reasoning'] = _lazy('brainscore.experiments', 'RecordReasoning')
tool_registry['scale-activity'] = _lazy('brainscore.experiments', 'ScaleActivity')

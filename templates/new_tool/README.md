# Template: a new tool

A tool is equipment attached to an experiment: it observes the run (inputs, outputs,
layer activity) or changes the subject through a declared channel. This template observes
the outputs and returns, for each recorded region, the mean response of its latest output batch
(a later batch replaces it; one batch when the stimuli go in one pass). See
`docs/guides/extend.md` ("A new tool") for the event keys and `docs/guides/experiments.md`
for experiments.

`python -m brainscore.new tool <identifier>` makes a tool folder from this template: `__init__.py` holds the one
registry line, `tool.py` the tool (replace `on_event` with your analysis), and `test.py` its tests.

How a tool registers and loads, also from your own package: [Extend UMI](https://github.com/KartikP/brainscore-unified/blob/unified-model-interface-v2/docs/guides/extend.md#a-new-tool) (`docs/guides/extend.md`).

From the `templates/` folder:

```python
import os
import tempfile

import numpy as np
import pandas as pd
import torch
from PIL import Image
from brainscore import BrainScoreModel, load_tool
from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet
from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper, load_preprocess_images
from new_tool import tool          # the import of the folder runs its registry line
print(type(load_tool('your-tool')).__name__)        # YourTool

# Tiny network as a subject; IT is its layer '1'
torch.manual_seed(0)
net = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3), torch.nn.ReLU()).eval()
subject = BrainScoreModel(identifier='tiny-cnn', model=net, region_layer_map={'IT': '1'},
                          extractor={'vision': PytorchWrapper(
                              identifier='tiny-cnn', model=net,
                              preprocessing=lambda paths: load_preprocess_images(paths, image_size=16))})
# Four random 16 x 16 images
workspace = tempfile.TemporaryDirectory()      # removed when the script ends
folder = workspace.name
paths = {f's{i}': os.path.join(folder, f'{i}.png') for i in range(4)}
for i, path in enumerate(paths.values()):
    Image.fromarray(np.random.RandomState(i).randint(0, 256, (16, 16, 3), dtype=np.uint8)).save(path)
stimuli = StimulusSet(pd.DataFrame({'stimulus_id': list(paths), 'image_path': list(paths.values())}))
stimuli.stimulus_paths = paths
stimuli.identifier = 'tiny-images'
# Run the tool: the mean IT response
print(sorted(tool.region_means(subject, stimuli, ['IT'])))   # ['IT']
```

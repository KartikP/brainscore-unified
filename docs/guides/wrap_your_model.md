# Wrap your model

This page adds a model to Brain-Score. Its examples run offline, on a laptop, in a few minutes; only the CLIP example needs a download.

## The plain path

**1. Make the folder.** From any folder, with the `brainscore-unified` environment active:

```bash
python -m brainscore.new model my-cnn
```

It writes a new folder, `brainscore/models/my_cnn/`, into your unified checkout (the folder name is the identifier with each character that Python does not accept in a name as `_`), and prints:

```text
Made:
  <unified checkout>/brainscore/models/my_cnn/README.md
  <unified checkout>/brainscore/models/my_cnn/__init__.py
  <unified checkout>/brainscore/models/my_cnn/model.py
  <unified checkout>/brainscore/models/my_cnn/test.py

Test it:
  pytest <unified checkout>/brainscore/models/my_cnn/test.py

Fill the TODO places:
  <unified checkout>/brainscore/models/my_cnn/model.py:1
  ...
```

| File | What it holds |
| --- | --- |
| `__init__.py` | The one registry line, `model_registry['my-cnn'] = get_model`. Nothing else registers the model. |
| `model.py` | `get_model()`, which builds the model. As made, it is a small network with random weights, so everything runs at once. |
| `test.py` | The tests of the model: it loads by its identifier, it takes images, and a session returns activity. |
| `README.md` | A short note in the new folder: what each file is, and where this page is. |

**A model of text, sound or clips.** The folder above is for a model of images. For another input, say which:

```bash
python -m brainscore.new model my-lm --input text        # or audio, video
```

The folder has the same files, with the wrapper, a small network and test stimuli of that input. Steps 2, 3 and 5 are the same; step 4 names a benchmark for each input.

The command refuses an identifier that another plugin has, and an identifier with a character other than letters, digits and `. _ - + :` or with no letter first. With `--package <folder>` it writes into a package of your own ([Your own package](your_own_package.md)).

**2. Fill in `model.py`.** Each `TODO` line names one place. Three things make your model:

- the network: replace `backbone` with your network, loaded with its trained weights;
- the wrapper that runs it (`extractor={'vision': ...}`): `PytorchWrapper` for images; `--input` gives the wrapper of another input, and the [class map](../class_map.md#extractor-one-per-input-type) lists them all;
- `region_layer_map`: which layer stands for which brain region, such as `{'IT': 'layer4'}`.

Keep the imports of torch and of the wrappers inside `get_model`: `__init__.py` imports `model.py` when Brain-Score looks for an identifier, and that look must stay fast.

If your model needs a package that the normal install does not have, list it in a file `requirements.txt` in the model's folder. Nothing installs it at the load: a person without the package gets a `LoadError` with the command `pip install -r <that file>`.

**3. Test it.** Run the test command that step 1 printed:

```bash
pytest <unified checkout>/brainscore/models/my_cnn/test.py
```

You see `3 passed, 1 skipped`. The skipped test runs when `region_layer_map` has two regions.

**4. Score it.** A score needs a benchmark. Offline, make the stand-in benchmark of [Write a benchmark](write_a_benchmark.md) (`python -m brainscore.new benchmark my-it-test`), then:

```bash
python -c "import brainscore
print(float(brainscore.score('my-cnn', 'my-it-test')))"
```

You see progress bars, then one number near zero, such as `-0.1`. The weights are random and the data is made up, so the number changes from run to run and means nothing yet. [Score a model](score_a_model.md) says how to read a score. With a registered benchmark the first run downloads its data. The stand-in benchmark shows images and asks for `IT`, so for another input use a registered one:

| Input | A benchmark with public data | Region that it asks for |
| --- | --- | --- |
| `image` | `MajajHong2015public.IT-pls` | `IT` |
| `text` | `Pereira2018.243sentences-ridge` | `language_system` |
| `video` | `Algonauts2025-friends-sub01-video` (a build from a large public release, [Data](data.md#plugins-that-need-access)) | `V1`, `V4` and `IT` |
| `audio` | None for sound alone. `Algonauts2025-friends-sub01-video-audio` sends clips with their sound and asks for `A1` too: it needs a model of both ([Models with several inputs](#models-with-several-inputs)) | `A1`, `V1`, `V4` and `IT` |

**5. Check it before you share it.** The linter reads the folder, loads no model and takes seconds:

```bash
python -m brainscore.lint <unified checkout>/brainscore/models/my_cnn
```

It prints one line for each finding, with the file, the line and what to do: at first the `TODO` places that are left, and `no finding` when nothing is left to do.

## What nothing checks for you

- **The identifier is the same in two places**: the key of the registry line and `IDENTIFIER` in `model.py`. The command writes both. If you change one, change the other: `load_model` raises `LoadError` when they differ.
- **Responses are matched to stimuli by `stimulus_id`** in the registered regression metrics, such as `pls`, not by position (the row number). The response row with `stimulus_id` `cat` goes with the measured row whose `stimulus_id` is `cat`, also when that is measured row 5 and not row 1. A metric that compares arrays by position needs both in the same order. A wrapper copies the `stimulus_id` of each row to its response. Your own code that builds a response must do the same.
- **The column name tells the model what each stimulus is**: `image_path` for pictures, `sentence` for text, `audio_path` for sound, `video_path` for clips. A file path in a column that is not on the list in [Try it on your own images](#try-it-on-your-own-images) does not reach the model.
- **The layer map is a hypothesis.** A layer that does not exist fails when the model is built, with close matches. Whether the layer is a good choice for the region, only a benchmark can tell. To choose layers from data, see [The layer for a region](#the-layer-for-a-region).

## Inside `model.py`: the four steps

The code on this page runs as written. A small network stands in for yours; replace `net`, `preprocess` and the image files with your own:

```python
import os
import tempfile

import numpy as np
import torch
from PIL import Image


# Stand-in network: three named layers
class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        # 3 channels in, 12 out, 3 x 3 kernel
        self.layer1 = torch.nn.Conv2d(3, 12, 3)
        self.layer3 = torch.nn.Conv2d(12, 12, 3)
        self.layer4 = torch.nn.Sequential(
            torch.nn.ReLU(), torch.nn.AdaptiveAvgPool2d(2),
            torch.nn.Flatten(), torch.nn.Linear(48, 8))

    def forward(self, x):
        return self.layer4(self.layer3(self.layer1(x)))


torch.manual_seed(0)
net = Net().eval()


def preprocess(paths):
    """Image files -> the batch the network expects."""
    images = [np.asarray(Image.open(path).convert('RGB').resize((16, 16)),
                         np.float32) / 255
              for path in paths]
    return torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2)


# Two random 16 x 16 images: cat.png, dog.png
workspace = tempfile.TemporaryDirectory()      # removed when the script ends
folder = workspace.name
image_paths = {}
for seed, name in enumerate(['cat', 'dog']):
    image_paths[name] = os.path.join(folder, f'{name}.png')
    pixels = np.random.RandomState(seed).randint(0, 256, (16, 16, 3),
                                                 dtype=np.uint8)
    Image.fromarray(pixels).save(image_paths[name])
```

**1. Find the layer paths.**

```python
print([name for name, _ in net.named_modules() if name])
# ['layer1', 'layer3', 'layer4', 'layer4.0', 'layer4.1', 'layer4.2', 'layer4.3']
```

**2. Build one wrapper for each input type.** Pick the wrapper from the [class map](../class_map.md#extractor-one-per-input-type).

```python
from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper

vision = PytorchWrapper(identifier='my-cnn', model=net,
                        preprocessing=preprocess)
```

`preprocess` takes a list of image paths and returns the batch the network expects. Use the same preprocessing the model was trained with.

**3. Propose a region-to-layer map.** Each region becomes a `neural:<region>` output.

```python
region_layer_map = {'V1': 'layer1', 'V4': 'layer3', 'IT': 'layer4'}
```

**4. Assemble.**

```python
from brainscore import BrainScoreModel

model = BrainScoreModel(
    identifier='my-cnn',
    model=net,                         # the module interventions act on
    extractor={'vision': vision},
    region_layer_map=region_layer_map,
    behavioral_readout_layer='layer4',           # optional: behavior by readout
    # The readout gives probabilities; its choice is the most probable option.
    # State that conversion for a model that must answer a choice task:
    behavior_map={'behavior:choice': ('readout', 'argmax')},
)
print(sorted(model.out_channels))                # the declared outputs
# ['behavior', 'behavior:choice', 'behavior:probabilities',
#  'behavior:rating', 'behavior:rt', 'neural:IT', 'neural:V1', 'neural:V4']

# Without that line, 'behavior:choice' is not in the list.
```

**Which part gives an answer: `behavior_map`.** It answers "which part of my model gives this kind of answer?". You need it only when a part does not give the answer directly, or when two parts could give it. In the example above, the readout gives probabilities, and `('readout', 'argmax')` says that the choice is the most probable option. A wrong statement is refused with what to write. [Answers](../reference/answers.md#how-an-answer-was-given) has every part and conversion.

Pass the same `net` object to the wrapper and to `model=`, so recording and interventions act on the same network. Layer paths are relative to the module the wrapper wraps (`extractor.layer_names()` lists them).

## Try it on your own images

A stimulus set is a table with one row per stimulus: a `stimulus_id` and an `image_path` column holding each file's path.

```python
import pandas as pd
from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet
from brainscore_core.streaming_helpers import neural_response

stimuli = StimulusSet(pd.DataFrame({
    'stimulus_id': ['cat', 'dog'],
    # the paths of your files
    'image_path': [image_paths['cat'], image_paths['dog']],
}))
stimuli.identifier = 'my-images'          # names the activation cache entry

# Show the images, record IT
activations = neural_response(model, stimuli, ['neural:IT'])
print(activations.dims, activations.shape)
# ('presentation', 'neuroid') (2, 8)
```

`neural_response` runs the model as a benchmark does. The columns that a wrapper reads, in order, are the columns of its input in `brainscore_core.io_catalog.stimulus_columns()`, for example `image_path` for images and `video_path` for clips.

## Special cases

### The layer for a region

To choose layers from data, score each layer against measured responses. For a model in the vision registry, the vision layer mapping explorer (`brainscore_vision.tools.layer_mapping_explorer`) scores each layer on standard region benchmarks. For a model of your own, `sweep_model` scores each layer against a response array that you give ([Let a tool propose the wrapper and the layers](#let-a-tool-propose-the-wrapper-and-the-layers)). The layer that a tool picks scores best on the data it was picked on, so report the model's score on other data.

### Wrapper limits

- A plain image network (pictures as batch, channels, height, width) uses `PytorchWrapper`, also a Hugging Face image model such as CLIP's or BLIP-2's vision part: no wrapper of `brainscore.model_helpers` takes this form.
- A wrapper moves the network to the GPU when it finds one: CUDA first, then the Apple GPU (`mps`), else the CPU. An Apple GPU on which a linear layer loses its bias is not selected: a warning says so, and the network runs on the CPU unless you state `device='mps'`. A network with a device map stays where it is. A part of your own that shares the network (a `reply`, a `likelihood`) puts its tensors on the device of the network, `next(net.parameters()).device`; a tensor made on the CPU fails on the GPU with an error such as `Placeholder storage has not been allocated on MPS device`.
- `PytorchWrapper` reads float32 outputs only. For a bfloat16 network, convert it with `net.float()`, or subclass `PytorchWrapper` to export float32, as `_pixel_extractor` in `brainscore/models/umi_dev_models/model.py` does.
- `PytorchWrapper` keeps only the last call of a module that runs more than once for one input (a looped block), without an error, and refuses the `<layer>-t<n>` form. Name a module that runs once, such as a layer inside the block. `TextWrapper`, `AudioWrapper`, `VideoWrapper` and the two VLM wrappers read the form: `'layers.6-t1'` is the second call of `layers.6`, counted from 0.
- `VLMVisionWrapper(model=..., processor=...)` (from `brainscore.model_helpers.vlm_vision_wrapper`) is for the image part of a vision-language model whose encoder takes flattened patches, such as Qwen-VL.
- Load a Hugging Face image processor with `use_fast=False` (`pin_image_processor(processor, model_id)` from `brainscore_core.hf_compat` does this), so the pixels do not change with the transformers version.
- An ImageNet classifier that answers by its own classes uses `answer=build_imagenet_answer(extractor)` (from `brainscore.model_helpers.classifier`) with `behavior_map={'behavior:choice': 'classifier'}` and `output_inputs={'behavior:choice': {'vision:image'}}`. A benchmark whose labels are its own choice is then N/A.
- A wrapper of your own, its activation cache, its recording during a task and the number of model passes for several regions: [Extend UMI](extend.md#your-own-wrapper).

### Models with several inputs

Give each input type its own wrapper. One network that takes several input types in one forward pass goes under a tuple key, `extractor={('vision', 'text'): fused}`: it declares each type and takes a stimulus that brings several of them at once. If two wrappers of different input types have the same layer names, name the input of each region with `LayerSelector`; two wrappers of one input family (an image and a video wrapper of one network) need no name. A wrapper that cannot list its layers (a plain callable) counts as having every layer, so next to another wrapper every region names its input. This example does not run alone: it needs a loaded CLIP as `clip` and one wrapper for each part, `image_wrapper` and `text_wrapper`. The [CLIP registration](../../brainscore/models/clip_vit_b_32/model.py) makes all three:

```python
from brainscore import LayerSelector

model = BrainScoreModel(
    identifier='my-clip',
    model=clip,
    extractor={'vision': image_wrapper, 'text': text_wrapper},
    region_layer_map={
        # Same layer name in both parts: name the part
        'IT': LayerSelector(name='encoder.layers.10', modality='vision'),
        'language_system': LayerSelector(name='encoder.layers.10',
                                         modality='text'),
    },
)
```

In a network where a picture also reaches a text part's layer (the picture tokens of Qwen-VL enter its language model), write `LayerSelector(name='layers.28', modality=('text', 'vision'))`: the region is then recorded from a picture during an answer. Nothing checks this claim before a run; a wrong claim fails at the first pass with `No forward pass reached ...`.

A text part is wrapped with `TextWrapper(model, tokenizer)`. The tokenizer is a Hugging Face tokenizer, or any callable with the same call (a list of texts and `padding`, `truncation`, `max_length`, `return_tensors='pt'`; it returns the network's forward arguments). A text longer than the model's window keeps its newest tokens. A plain callable states no window, so state `max_length` on the wrapper. Here a tiny text network, next to the image network above:

```python
from brainscore import LayerSelector
from brainscore.model_helpers.text_wrapper import TextWrapper


# Stand-in text network
class TextNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Embedding(128, 8)
        self.encoder = torch.nn.Linear(8, 8)

    def forward(self, input_ids, attention_mask=None):
        return self.encoder(self.embed(input_ids))


# Stand-in tokenizer: characters as token ids
def tokenizer(texts, max_length, padding=True, truncation=True,
              return_tensors='pt', **kwargs):
    """Characters as token ids, padded with 0 to the longest text; a longer
    text keeps its newest max_length characters, as the wrapper asks of a
    real tokenizer."""
    ids = [[ord(character) % 128 for character in text][-max_length:]
           for text in texts]
    width = max(len(row) for row in ids)
    pad = [width - len(row) for row in ids]
    return {'input_ids': torch.tensor([row + [0] * n
                                       for row, n in zip(ids, pad)]),
            'attention_mask': torch.tensor([[1] * len(row) + [0] * n
                                            for row, n in zip(ids, pad)])}


# One model, one extractor per input type
text_net = TextNet().eval()
both = BrainScoreModel(
    identifier='my-cnn-and-text',
    extractor={'vision': vision,
               # max_length: the limit, stated once
               'text': TextWrapper(model=text_net, tokenizer=tokenizer,
                                   layer_aggregation='mean', max_length=512)},
    region_layer_map={
        'IT': LayerSelector(name='layer4', modality='vision'),
        'language_system': LayerSelector(name='encoder', modality='text')},
)
regions = sorted(c for c in both.out_channels if c.startswith('neural'))
print(sorted(both.in_channels), regions)
# ['control', 'text', 'vision:image'] ['neural:IT', 'neural:language_system']
```

**Pictures and clips.** A `'vision'` key takes pictures (`vision:image`) and a `'video'` key takes clips (`vision:video`). A model that takes both registers one of each. Never wrap a picture as a one-frame video for a model that takes pictures. The [Qwen3.6 registration](../../brainscore/models/qwen36_27b/model.py) registers both.

### Let a tool propose the wrapper and the layers

Three functions do a part of the four steps for you. Each result is a proposal: check it, then write it in `model.py`.

- `inspect_model(net)` reads the modules of a torch network, with no forward pass, and names the wrapper, the repeated blocks and an evenly spaced region map. It reads names, so an unusual name can mislead it.
- `auto_register(net, identifier=..., preprocessing=...)` (or `tokenizer=...`) builds the model with that map, for a network of images or of text.
- `sweep_model(wrapper, stimuli, target, target_stimulus_ids, layers)` scores each layer against measured responses.

```python
from brainscore.tools.auto_register import auto_register, inspect_model


class Block(torch.nn.Module):
    def __init__(self, channels_in):
        super().__init__()
        self.conv = torch.nn.Conv2d(channels_in, 8, 3, padding=1)

    def forward(self, x):
        return torch.relu(self.conv(x))


# Stand-in network with four blocks
blocks = torch.nn.Sequential(
    *[Block(3 if index == 0 else 8) for index in range(4)])
deep = torch.nn.Sequential()
deep.add_module('blocks', blocks)

profile = inspect_model(deep.eval(), identifier='my-deep-cnn')
print(profile.primary.wrapper, profile.primary.block_layers)
# PytorchWrapper ['blocks.0', 'blocks.1', 'blocks.2', 'blocks.3']
print(profile.provisional_region_layer_map())
# {'V1': 'blocks.0', 'V2': 'blocks.1', 'V4': 'blocks.2', 'IT': 'blocks.3'}

proposed = auto_register(deep, identifier='my-deep-cnn',
                         preprocessing=preprocess)
print(sorted(proposed.out_channels))
# ['neural:IT', 'neural:V1', 'neural:V2', 'neural:V4']
```

`profile.summary()` gives the same as text, with warnings on size and number format. Now score the layers. The responses here are random numbers, so no layer is good; give the recordings of your study:

```python
from brainscore.tools.layer_mapping import sweep_model

# 60 random images and the responses of 5 made-up sites
rng, sweep_paths = np.random.RandomState(0), {}
for index in range(60):
    path = os.path.join(folder, f'sweep{index}.png')
    Image.fromarray(rng.randint(0, 256, (16, 16, 3), np.uint8)).save(path)
    sweep_paths[f'sweep{index}'] = path
sweep_stimuli = StimulusSet(pd.DataFrame({
    'stimulus_id': list(sweep_paths), 'image_path': list(sweep_paths.values())}))
sweep_stimuli.identifier = 'my-sweep-images'
measured = rng.rand(60, 5)                    # images x recorded sites

deep_wrapper = PytorchWrapper(identifier='my-deep-cnn', model=deep,
                              preprocessing=preprocess)
result, approaches, selector = sweep_model(
    deep_wrapper, sweep_stimuli, measured,
    target_stimulus_ids=list(sweep_paths),
    layers=profile.primary.block_layers)
print(len(result.per_layer_r), result.best_layer in result.layer_order)
# 4 True
```

`result.best_layer` is the layer for the region, and `result.per_layer_r` has the correlation of each layer (in the order of `result.layer_order`) on images that took no part in the choice. `selector` is a value for `region_layer_map` that takes the best units of the best layers.

**A causal language model.** `build_causal_lm_subject(identifier, model, tokenizer, region_layer_map=...)` (from `brainscore.model_helpers.causal_lm`) makes the whole model from a Hugging Face causal language model: activity, written answers, log probabilities, interventions and the grid game. The [Qwen2.5 registration](../../brainscore/models/qwen25_05b_instruct/model.py) is an example; its tokenizer needs a chat template for the written answers.

### A model with its own environment

A network that needs other versions of Python, torch or transformers than Brain-Score cannot run in the same process. Do not change the environment of Brain-Score, because the scores depend on its versions. Run the network in a second process, with the Python of its own environment. The extractor sends it the inputs and gets the activity back as arrays.

The first file runs in the environment of the network. It imports nothing of Brain-Score:

```python
import pathlib

server = pathlib.Path(folder) / 'serve_my_network.py'
server.write_text("""
import json, sys
import numpy as np          # and the packages of your network

results = sys.stdout        # answers only: send every other print to stderr
sys.stdout = sys.stderr

def activity(sentence, layer):      # your network: the activity of one layer
    seed = sum(map(ord, sentence + layer))
    return np.random.RandomState(seed).rand(8)

for line in sys.stdin:              # one request on each line
    request = json.loads(line)
    values = np.stack([activity(text, request['layer'])
                       for text in request['sentences']])
    np.save(request['file'], values.astype(np.float32))
    print('done', file=results, flush=True)
""")
```

The second part goes in `model.py`. It starts the process at the first call and keeps it:

```python
import json
import subprocess
import sys

import numpy as np
from brainscore import BrainScoreModel
from brainscore_core.supported_data_standards.brainio.assemblies import (
    NeuroidAssembly)

# The Python of the other environment: here the one of this page,
# for you <the other environment>/bin/python
OTHER_PYTHON = sys.executable


class OtherProcess:
    """extractor(stimuli, layers) that runs in another environment."""

    def __init__(self, python, script):
        self.command, self.process = [str(python), str(script)], None

    def layer_names(self):              # a wrong layer name fails at the build
        return ['encoder.1', 'encoder.2']

    def __call__(self, stimuli, layers):
        if self.process is None:
            self.process = subprocess.Popen(
                self.command, stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, text=True)
        parts = [self.ask(list(stimuli['sentence']), name)
                 for name in layers]
        names = np.repeat(layers, [part.shape[1] for part in parts])
        rows = len(stimuli)
        # Two coordinates on each axis: one alone loses its name
        return NeuroidAssembly(
            np.concatenate(parts, axis=1), dims=['presentation', 'neuroid'],
            coords={
                'stimulus_id': ('presentation', list(stimuli['stimulus_id'])),
                'stimulus_index': ('presentation', np.arange(rows)),
                'neuroid_id': ('neuroid', [f'{name}.{unit}' for unit, name
                                           in enumerate(names)]),
                'layer': ('neuroid', names)})

    def ask(self, sentences, layer):
        with tempfile.TemporaryDirectory() as exchange:
            file = os.path.join(exchange, 'activity.npy')
            self.process.stdin.write(json.dumps(
                {'sentences': sentences, 'layer': layer, 'file': file}) + '\n')
            self.process.stdin.flush()
            if self.process.stdout.readline().strip() != 'done':
                raise RuntimeError('the process of the network stopped; '
                                   'its error is printed above')
            return np.load(file)


extractor = OtherProcess(OTHER_PYTHON, server)
model = BrainScoreModel(identifier='my-other-model',
                        extractor={'text': extractor},
                        region_layer_map={'language_system': 'encoder.2'})
sentences = StimulusSet(pd.DataFrame({
    'stimulus_id': ['s0', 's1'], 'sentence': ['a cat', 'a dog']}))
sentences.identifier = 'my-sentences'
response = neural_response(model, sentences, ['neural:language_system'])
print(response.shape, response['stimulus_id'].values.tolist())
# (2, 8) ['s0', 's1']
extractor.process.stdin.close()         # the process ends
code = extractor.process.wait()
```

- For images, sound or clips, send the paths: the column `image_path`, `audio_path` or `video_path` has the file of each row.
- Commit the first file in the model's folder, with a `requirements.txt` or a `README.md` that says how to make the other environment. Read the path of its Python from an environment variable, and stop with a clear message when it is not set.
- This extractor stores nothing. A wrapper that stores activations also states the versions of the other environment in its settings ([Your own wrapper](extend.md#your-own-wrapper)).
- A tool that changes activity inside the network (`Ablate`, an `intervention`) does not reach a network in another process.
- A model that only answers in words, in another process or on a server, needs no extractor: see the next section.

### A model behind a web service, or without accessible layers

Use `BrainScoreModel(reply=...)`. A hosted model, or any system that only returns answers, has no wrapper. Declare its input and give it the parts that answer: a `reply` for tasks with a response (choices, ratings, written answers) and an `answer` for a plain choice. Both return the text the model generated; Brain-Score reads the choice from it. A function that returns a label also works:

```python
# A real model calls your API in these two functions
def my_reply(prompt):
    return 'real'


def my_answer(*, stimulus_row, instruction, label_set):
    return label_set[0]


# No extractor: inputs declared directly
model = BrainScoreModel(identifier='my-api-model', in_channels={'text'},
                        reply=my_reply, answer=my_answer)
print(sorted(model.out_channels))
# ['behavior', 'behavior:choice', 'behavior:rating', 'behavior:text']
```

For a hosted API, `build_api_reply(provider, model_id)` and `build_api_answer(provider, model_id)` build both ([Hosted models](../reference/answers.md#hosted-models)). The key goes in the environment variable of the provider (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `DEEPSEEK_API_KEY` or `OPENROUTER_API_KEY`; `bedrock` uses your AWS credentials), never in the model file. Such a model takes part in behavioral benchmarks; on neural benchmarks it is N/A. Write a native `Subject` (below) only when the system must run the session itself: it reads several inputs before it answers, or it gives an output that no part of `BrainScoreModel` produces.

### A subject of your own

A system with its own loop subclasses `Subject` ([Lesson 1](../../notebooks/lessons/01_your_first_subject.ipynb)). Declare `identifier`, `in_channels` and `out_channels` as class attributes, or as properties when they depend on a constructor argument. An assignment such as `self.out_channels = ...` in `__init__` does not work. An answer to one trial names the row it answers in its `meta` (`stimulus_id`), and a `behavior:rt` answer also names its `units` (`'ms'` or `'monotone'`). A person is a subject too: `HumanSubject` (`brainscore.harnesses.human`) declares the answer formats of its rig and calls your `respond_fn(task, stimuli)` for each session. It does not drive hardware.

```python
import pandas as pd

from brainscore_core import Subject
from brainscore_core.contract import TaskContext
from brainscore_core.responses import Choice
from brainscore_core.streaming import StreamEvent
from brainscore_core.streaming_helpers import stimulus_session
from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet


# Subject: first option, fixed reaction time
class FirstOption(Subject):
    """Answers each word with the first option; a fixed time when asked."""
    identifier = 'first-option'
    in_channels = {'text'}                           # a class attribute

    def __init__(self, outputs=('behavior:choice',)):
        self._outputs = set(outputs)

    @property
    # a property: it depends on the argument
    def out_channels(self):
        return self._outputs

    def participate(self, session):
        options = session.task.response.labels
        wanted = session.outputs or ()
        while (event := session.next_input()) is not None:
            # the row it answers
            trial = {'stimulus_id': event.meta['stimulus_id']}
            if 'behavior:choice' in wanted:
                session.respond(StreamEvent('behavior:choice', options[0],
                                            t_ms=None, meta=trial))
            if 'behavior:rt' in wanted:
                session.respond(StreamEvent('behavior:rt', 450.0, t_ms=None,
                                            meta={**trial, 'units': 'ms'}))


# Two words, a choice task, one session
words = StimulusSet(pd.DataFrame({'stimulus_id': ['w0', 'w1'],
                                  'text': ['cat', 'blick']}))
words.identifier = 'two-words'
task = TaskContext(instruction='Is this a word?',
                   response=Choice(['real', 'pseudo'],
                                   reaction_time='surprisal'))
session = stimulus_session(words, ['behavior:choice', 'behavior:rt'], task)
FirstOption(outputs=['behavior:choice', 'behavior:rt']).participate(session)
print(session.collect('behavior:choice').values.tolist())
# [[1.0, 0.0], [1.0, 0.0]]
print(session.collect('behavior:rt').values.tolist())
# [450.0, 450.0]
```

### State the channels on the registry line

A registry line can state the channels of its model, so that `score()` gives the N/A answer of a pair that does not fit before the weights load:

```python
from brainscore import declares, model_registry


def load_video_model():
    from my_video_package import build      # the weights load only here
    return build()


model_registry['my-video-model'] = declares(
    load_video_model, inputs={'vision:video', 'control'},
    outputs={'neural:IT'})
```

It answers N/A before the load only for a missing input, or a missing output that no part of the model can derive. `load_model` raises `LoadError` when the loaded model has other channels, or another identifier, than the line states. Write the channels of the loaded model, `control` too when the model takes it.

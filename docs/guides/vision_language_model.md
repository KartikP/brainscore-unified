# Register a vision-language model with the builder

`build_vlm_subject` loads a Hugging Face vision-language model and gives a subject with every
part it can carry (regions from the depth hypothesis `DEPTH_TABLE`, behavior, lesions, a grid
policy). It is a helper that `get_model` calls; a hand-built `BrainScoreModel` registers the same
way. Parts and values: [Wrap your model](wrap_your_model.md#vision-language-models-from-the-builder).

A plugin has three files in `brainscore/models/<name>/`. `__init__.py`, the registry line:

```python
from brainscore import model_registry


def _load():  # defer heavy imports to load time (keep `import brainscore` light)
    from .model import get_model
    return get_model('qwen3-vl-4b')


model_registry['qwen3-vl-4b'] = _load
```

`model.py`, `get_model(identifier)` with the values:

```python
from brainscore.model_helpers.vlm import build_vlm_subject


def get_model(identifier: str):
    assert identifier == 'qwen3-vl-4b'
    return build_vlm_subject(
        identifier, 'Qwen/Qwen3-VL-4B-Instruct', 'Qwen3VLForConditionalGeneration',
        vision=('model.visual', 'blocks'),               # module, then its block list
        language=('model.language_model', 'layers'),
        dtype='bfloat16',                                # every new model
        download_gb=8.9,                                 # the Hub safetensors files
        video=True,                                      # the processor takes clips natively
        probabilities='readout',                         # or ('likelihood', 'softmax')
    )
```

A vision part that takes `(B, C, H, W)` states its whole-image settings instead of `video`,
for example `image_processor_kwargs={'do_image_splitting': False}` (SmolVLM). A large model
adds `device_map='auto'`. `intervention=False` and `policy=False` leave a part out.
A processor that needs a package beyond the reference environment: state it as an extra in
`pyproject.toml` and pass it, for example `requires={'num2words': 'smolvlm'}` (SmolVLM).
A recording during an answer refused for an extra mask input: read what the input does in the
model's code; if it masks no token, state it, for example `position_masks=('visual_pos_masks',)`
(Qwen3-VL), with a comment that says why (no test can check this: the author carries it); if
it can mask tokens, the model cannot record that layer during an answer and must not declare it.

`test.py`, the plugin's own slow test with the real weights: copy `qwen3_vl_2b/test.py`.
Sizes of one family that share their code go in one folder, one registry line each (as
`qwen25_vl_3b`); other code gets its own folder.

Checks: offline on a stand-in (no download), then on a GPU machine (the first run downloads):

```bash
pytest tests/test_vlm_builder.py -m "not slow"
BRAINSCORE_SKIP_MODEL_DOWNLOAD_CHECK=1 pytest brainscore/models/<name>/test.py -m slow
```

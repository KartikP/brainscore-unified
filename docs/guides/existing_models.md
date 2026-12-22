# Existing Brain-Score models

Models and benchmarks written for classic Brain-Score keep working. Nothing needs to be rewritten.

```python
import brainscore

model = brainscore.load_model('legacy/alexnet')                       # a classic vision plugin
score = brainscore.score('legacy/alexnet', 'MajajHong2015public.IT-pls')    # a classic benchmark, public data
```

A name can be registered both here and in the vision or language registry (`alexnet` is one). The plain name and `unified/<name>` then load the unified registration, and `legacy/<name>` loads the classic one. A name that only a classic registry has needs no prefix.

## How this works

- `load_model` looks in the unified registry first, then in the vision and language registries. A classic vision `BrainModel` is wrapped in `VisionModelAdapter`; a classic language `ArtificialSubject` in `LanguageModelAdapter`. Both present the model as a subject with the right channels.
- A classic benchmark calls methods such as `look_at` or `digest_text`. When it is scored, it receives a facade that turns those calls into sessions for the subject's `participate`. Any subject can therefore run a classic benchmark, including a `BrainScoreModel` or a hand-written `Subject`. A classic vision benchmark also needs `visual_degrees()` from the subject; `BrainScoreModel` provides it.

Adapters and the facade are permanent parts of Brain-Score, not a temporary migration path.

## When a model will not load

A listed model may still fail to load in your environment. `load_model` then raises `brainscore.LoadError` with the reason and a next step:

| Reason | What to do |
| --- | --- |
| Its weights (or a benchmark's data) are no longer at their recorded address | Nothing on your side; report it with the message. |
| A request to a server got no answer while its weights (or a benchmark's data) loaded | Check the network connection and the proxy setting (`HTTPS_PROXY`), or the server that the plugin connects to, then load it again. The error above the message has the address, or the cause. |
| A file of its weights is not in the local Hugging Face cache and did not come from the Hub | Check the network connection and the proxy setting, unset `HF_HUB_OFFLINE` if it is set, then load it again. |
| The request for a benchmark's data is refused (403): the file is private | The message names the part (the stimulus set, or the neural or behavioral data) and gives the command that builds it locally from the source, or says that it has no local build. |
| Its requirements conflict with the packages this environment is pinned to (numpy, torch, transformers, ...) | Nothing is installed. Clone the environment and install the plugin's `requirements.txt` there, as the message shows. |
| A package it needs has no release for your platform | Try it on Linux. |
| A package it needs is not installed | For a model of `brainscore`, nothing is installed at the load: run the command in the message, `pip install -r <plugin folder>/requirements.txt`, or install the package that the message names when the folder has no such file. For a Brain-Score 2.0 model, load it with `BS_INSTALL_DEPENDENCIES` unset (or `yes`), so its `requirements.txt` is installed, or install the package yourself. |

Requirements files sometimes list Python's own modules (`imp`, `collections`); those lines are skipped.

## Translating a registration

Translate only if you want features the classic interface lacks (several input types, interventions, closed-loop control). The parts map one to one:

| Classic | `BrainScoreModel` |
| --- | --- |
| `PytorchWrapper(identifier, model, preprocessing)` | `extractor={'vision': PytorchWrapper(identifier=..., model=..., preprocessing=...)}` |
| `ModelCommitment(..., region_layer_map={'IT': 'layer4'})` | `region_layer_map={'IT': 'layer4'}` |
| `behavioral_readout_layer='fc'` | `behavioral_readout_layer='fc'`, and `behavior_map={'behavior:choice': ('readout', 'argmax')}` if the model answers a choice (the readout gives probabilities; its choice is the most probable option) |
| `visual_degrees=8` | nothing: 8 is the default, and a registration states only a value that differs from the default |
| `HuggingfaceSubject(model_id, region_layer_mapping)` | `extractor={'text': TextWrapper(model, tokenizer)}` plus `region_layer_map` |
| `look_at(stimuli)`, `digest_text(text)` | `participate(session)` |

[Lesson 4](../../notebooks/lessons/04_bring_an_existing_model.ipynb) does this translation and checks that both versions record the same activity.

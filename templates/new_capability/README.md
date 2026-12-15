# Template: a new capability

There are two ways to give a model a new ability. Neither edits Brain-Score's core.

## 1. Fill an existing slot

The built-in abilities are `BrainScoreModel` constructor slots. Pass a function, or for `intervention` a mapping of channel to function. The slots, their signatures and the ready-made builders are in the [class map](https://github.com/KartikP/brainscore-unified/blob/unified-model-interface-v2/docs/03_class_map.md#behavior-action-and-intervention-parts) (`docs/03_class_map.md`).

```python
from brainscore import BrainScoreModel


def build_policy():
    def policy(row):
        # TODO: look at row['observation'] and choose an action.
        return {'motor': 0}
    return policy


# A model with only a policy part
model = BrainScoreModel(
    identifier='your-agent',
    policy=build_policy(),
)
```

## 2. Register a new capability

For a new kind of request, with its own input and output channels, run
`python -m brainscore.new capability <identifier> --package <your package>`, which copies `capability.py`. It is a small runnable, clearly synthetic example: typed
dataclass payloads, two catalog entries whose validators reject bad payloads
before any model sees them, and a `Capability` subclass. A capability runs
sessions. Its `supports_session` claims the output channel;
its `participate` answers each request and sends the answer back with
`session.respond`; its constructor checks its settings, and `reset` clears its
state when the model resets. Every method takes the model as its first
argument, named `subject`.

1. Rename the identifier, channels and dataclasses; replace the counting in
   `_count` and the field checks in the two validators.
2. Call `register()` once from your package. A second call raises an error
   rather than replacing a registered name.
3. Give a model its own instance: `BrainScoreModel(...,
   capabilities=[WordCountCapability(min_length=2)])`. Other models do not
   gain the channels.
4. Adapt `test.py` and run it. It runs a `Session` through
   `subject.participate(session)`.

See [Extend UMI](https://github.com/KartikP/brainscore-unified/blob/unified-model-interface-v2/docs/guides/extend.md#a-new-channel) (`docs/guides/extend.md`) for channel
registration details.

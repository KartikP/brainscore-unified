# Template: a new model

`python -m brainscore.new model <identifier>` makes a model folder from this template. The folder holds:

- `__init__.py`: the one registry line, `model_registry['your-model'] = get_model`.
- `model.py`: `get_model()`, a small network with random weights until you put in your own.
- `test.py`: the tests of the model; run it with `pytest`.

The steps, the test, the score and the special cases are on one page:
`docs/guides/wrap_your_model.md` ([on GitHub](https://github.com/KartikP/brainscore-unified/blob/unified-model-interface-v2/docs/guides/wrap_your_model.md)).

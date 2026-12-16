# Template: a new benchmark

`python -m brainscore.new benchmark <identifier>` makes a benchmark folder from this template. The folder holds:

- `__init__.py`: the one registry line, `benchmark_registry['your-benchmark'] = YourBenchmark`.
- `benchmark.py`: the benchmark class: what it requests, its ceiling, its metric and `__call__(subject)`.
- `standin_data.py`: made-up stimuli and measurements; replace it with your data.
- `test.py`: the tests of the benchmark; run it with `pytest`.

The steps, the test, the score and the special cases are on one page:
`docs/guides/write_a_benchmark.md` ([on GitHub](https://github.com/KartikP/brainscore-unified/blob/unified-model-interface-v2/docs/guides/write_a_benchmark.md)).

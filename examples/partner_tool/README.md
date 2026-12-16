# Build an integration outside Brain-Score

This package uses public UMI interfaces. Install the coordinated UMI packages
first, following the [installation guide](../../docs/guides/install.md).
Then, from the Unified repository:

```sh
python -m pip install ./examples/partner_tool
```

Once installed, run the two `python -I -m umi_partner_tool...` commands below from
any directory. Run the reasoning script and the tests from the root of the Unified
checkout: the installed package does not include them. Use a new output folder
for each run. No example downloads a model or calls a paid service.

## Add an input and output

```sh
python -I -m umi_partner_tool --out ./channel-example
```

[The capability](src/umi_partner_tool/__init__.py) accepts a three-value signal
and returns its amplitude. It is a session capability: `supports_session` claims
the output channel and `participate` answers each signal. Each capability method
takes the model as its first argument, named `subject`. The example registers its
channels, attaches an observer, records the response, reads it back, and checks
reset. Copy the package
under your own distribution/module name and replace the calculation and validators.

## Combine tools across five cases

```sh
python -I -m umi_partner_tool.toolbox --out ./toolbox-examples
```

Every case runs baseline, silenced and restored conditions with the same recording
and intervention tools, then reruns saved inputs. `summary.json` checks intervention,
recovery and replay. `examples/experiment_toolbox/run.py` runs the same command from the
checkout. [Set up an experiment](../../docs/guides/experiments.md) explains configuration,
outputs, replay and external evaluators.

| Case | What it demonstrates |
| --- | --- |
| `vision` | Present image arrays and record activity and behavior. |
| `language` | Present text through the same session API. |
| `vlm` | Combine an image and text before producing a response. |
| `robotics` | Use `BrainScoreModel(policy=...)`; actions change the next observation. |
| `brain_behavior` | Carry state between inputs, then reset between conditions. |

Run one case with `--example vision` (or another name from the table).
These are small, synthetic fixtures. They do not establish trained-model
performance, brain similarity, or robot success. `neural:population` names the
toy model's units, not a biological brain region. No physical clock is claimed.

In [toolbox.py](src/umi_partner_tool/toolbox.py), `make_example` sets up the subject
and session; `run_example` shows the shared tool list. The first three cases and
the recurrent case implement the public `Subject` contract directly. The policy
case uses the ready-made `BrainScoreModel`.

Static cases compare complete saved responses exactly. Robotics compares action
arrays on saved observations; inference timing and execution receipts are kept
in the records but excluded from that comparison. Replay does not restart the
environment.

To add a tool with public interfaces only, copy
[partner_tool.py](../experiment_toolbox/partner_tool.py) to your own package.

## Record reasoning

Run this from the root of the Unified checkout:

```sh
python examples/experiment_toolbox/reasoning.py --out ./my-reasoning-demo
```

The [reasoning example](../experiment_toolbox/reasoning.py) records two synthetic reasoning
fragments and a final answer. The subject answers on `behavior:text` and puts its reasoning in
the extra data of each answer event (`meta['reasoning']`), where `RecordReasoning` reads it. It
uses `SessionProtocol` and the same record format; no model download or paid API call is
needed. `RecordReasoning` records only the reasoning text that a subject exposes there, not
hidden model computation ([Answers](../../docs/reference/answers.md#parts)).

## Test your integration

```sh
python -I -m pytest ./examples/partner_tool/tests -q --import-mode=importlib
```

Run this from the Unified repository after installing the package. The tests
check installed imports, the five examples, invalid input, record/replay,
intervention recovery, and cleanup after failure. The environment conformance
tests also show how to check your own observation/action declarations.

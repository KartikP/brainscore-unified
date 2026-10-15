# Mental Jenga on UMI v2

Sixteen benchmarks compare typed model responses with the supplied human means:

```
Zhou2023Mental.exp{1,2}-{selection,prediction,responsibility}-{coggym,original}
Zhou2023Mental.exp3-{prediction,responsibility}-{coggym,original}
```

These are eight condition-specific comparisons for each presentation protocol.
There is no pooled score across conditions or protocols.

## Protocols and fidelity

`coggym` executes the supplied static EML package: instruction text and images,
referenced test trials, and the selected ordered sequence. It preserves the
package's multi-hot selections, integer fall counts, numeric ratings, option
order, and anchors. The CogGym model evaluation runner was unavailable; this
is an EML presentation reproduction, not a claim to reproduce its leaderboard
pipeline. This adapter targets the supplied package, not the newer dynamic EML
2.0 draft. Option randomization and sampling require an explicit realized mapping
and are rejected otherwise.

`original` reconstructs the released experiment code at commit
`dc3bca49fa407d4cecdadcd4bad2694978ab432c`. It uses original instructions,
exactly the first five physics warmups, and original check-question placement.
Experiments 1–2 have a post-task color check. Experiment 3 has a comprehension
gate before practice, with failure feedback and a return to instructions.
Its retry limit is three attempts, an explicit model-evaluation adaptation.
The main trial permutations are matched to the selected EML sequence.

The paper and released code differ: the paper describes practice before
comprehension and different Experiment 3 prediction anchors. This variant
chooses the released code's flow and “not at all” / “very much” anchors;
it is not asserted to be the exact deployed paper version.

Original slider trials use released tower PNGs for experiments 1–2 and rendered
original scenes for experiment 3. Experiment 3 geometry and colored-brick
identity are checked against the supplied mapping during preparation.
Selection trials retain the EML numbered images to map clicks to option indices.
No symbolic scene information, human targets, physical outcomes, or check answers
are sent to the model. An all-zero selection and an explicit None remain distinct
recorded representations of an empty selection.

Warmup trajectories use the original Box2D library, engine, and snapshots.
Pillow replaces IvanK's rasterizer; videos are 800 × 600 H.264 at 60 physics
steps per second. This is not browser pixel equivalence. The original Experiment
3 `remove(-1)` behavior removes brick 0 in practice and is retained. Experiment
2's prediction/responsibility practice has an inconsistent loader path; the
reconstruction resolves it to the released practice snapshots. These choices,
source checksums, output checksums, and preparation-code identity are recorded
in each `provenance.json`.

HTML is serialized into text and ordered media; browser layout, mouse operation,
optional extra warmups, and demographics are omitted. Event timestamps count
logical events and must not be analyzed as human reaction times. Models retain
the complete presented history, including previous answers and feedback.

## Prepare data

Install the repository's UMI v2 environment and the optional dependencies:

```sh
python -m pip install -e '.[mental-jenga]'
```

Preparation also requires Node.js and ffmpeg on `PATH`. It downloads the pinned
experiment sources, not model weights. The supplied EML study is copied into a
new output directory; the source study is left intact. Use a separate source
cache for this pinned revision and a new output directory for each preparation.

```sh
python -m brainscore.benchmarks.zhou2023mental.prepare \
  --study /path/to/Zhou2023Mental \
  --source-cache /path/to/mental-jenga-source-dc3bca4 \
  --output /path/to/mental-jenga-prepared
export BRAINSCORE_MENTAL_JENGA_ROOT=/path/to/mental-jenga-prepared
```

For CogGym-only runs, this variable can point directly to the supplied study.
Without it, the data plugin checks `~/Downloads/Zhou2023Mental`. The original
variant refuses to run without complete, checksum-verified prepared assets.
Study and upstream source assets are not redistributed in the Python package.

## Run and resume

The default runner is a seeded random null. It is a software check, not model
evidence. A random subject can fail the original comprehension gate; failures
are saved and produce a nonzero exit status. Tests use a separate scripted
subject to exercise successful comprehension without claiming model performance.

```sh
python -m brainscore.benchmarks.zhou2023mental.run \
  --model eml-random --protocol coggym --output /path/to/null-run
```

The registered open-weight baseline is `Qwen/Qwen3-VL-8B-Instruct`, revision
`0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`, BF16, greedy decoding with typed JSON
grammar constraints derived from the response schema. LMFE's regex parser is
used because its 0.11.3 JSON Schema parser incorrectly shortens numeric-enum
arrays. The grammar fixes object key order and preserves all response values.
It emits an option's index and its label as one consistent pair and bounds
whitespace runs, so neither a transcription slip nor an unterminated indent can
cost a condition its score; neither constraint says which option is correct.
The vocabulary table the enforcer needs is built once per model, not per trial.
It uses native `Subject.interact(session)` over instruction, text,
and vision inputs and JSON text on the behavior output channel. It does not use
the legacy single-label behavioral readout. Alternative adapters can subclass
`EMLSubject` or supply its `generate(messages, schema)` callable.

Run Qwen on CUDA; the factory rejects CPU execution before downloading weights.
The download preflight requires a cached checkpoint or explicit opt-in:

```sh
export BRAINSCORE_SKIP_MODEL_DOWNLOAD_CHECK=1
python -m brainscore.benchmarks.zhou2023mental.run \
  --model qwen3-vl-8b-instruct-eml --protocol all \
  --output /path/to/qwen-run
```

Use `--experiment 3 --condition prediction` for a complete paired pilot on one
condition. The defaults cap images at 512² pixels, video frames at 256² pixels,
sample videos at 8 fps, allow 512 output tokens, and cap total context at 65,536
tokens. Temporal metadata follows Qwen's documented processor path. Full history
is never truncated: exceeding the context limit produces a recorded failure.
GPU fit and whether the frame resolution suffices require the pilot.

The runner writes `run.json`, `model.json`, per-condition score/diagnostic JSON,
and an fsynced response log after every answer. Undefined scores serialize as
JSON null. It records raw text, validity, request hash, cache hits, latency, token
counts, and both allocated and reserved peak GPU memory. Reserved is the number
to size a GPU from: the measured pilot reserved roughly twice its allocated
bytes, and the driver held more still. A condition failure keeps its responses.

Repeat the same command with `--resume` to replay interrupted conditions from
the deterministic response cache. Identity includes complete history, media
bytes, schema, protocol provenance, checkpoint, preprocessing, software, and GPU.
Changed settings or data reject resume. Replay entries are marked as cache hits;
they are not additional independent samples. Greedy replay is not a guarantee
of identical fresh floating-point inference across hardware. Stochastic
replicates require their own RNG and cache policy.

Library use:

```python
from brainscore import load_benchmark, load_model, score

benchmark = load_benchmark('Zhou2023Mental.exp1-selection-coggym')
subject = load_model('eml-random')
result = score(subject, benchmark, check_mem=False)
```

The legacy activation memory probe does not model native EML interaction;
`check_mem=False` skips that probe. The Qwen runner records actual inference
memory. The adapter explicitly checks typed-response and temporal-vision support.

## Scores and limitations

The primary score is raw Pearson correlation with human means; RMSE is reported
in original response units. Selection weights each physical brick equally,
excludes the redundant None option from correlation, and reports None RMSE
separately. Individual selections in one run are binary, not estimated model
selection frequencies. Exactly 41 towers per condition are scored in experiment
1, and 42 in experiments 2–3. The remaining presented catch is retained separately.
Physical fall-count RMSE is available for experiments 1–2 prediction only.

All human means are recomputed from individuals and checked against the supplied
means. Malformed, absent, out-of-range, and semantically inconsistent responses
are preserved with errors and never replaced with defaults. Full valid coverage
is required for a reported score. Constant predictions yield undefined Pearson
correlation, with valid RMSE still available. There are no format-repair retries.

The ceiling is unavailable: participant identity across supplied trial arrays
has not been verified. No ceiling of one or normalized Brain-Score is fabricated.
Post-task checks and catch responses are diagnostics; no undocumented human
exclusion threshold is applied to model runs.

## AWS pilot

Proposed first instance: one Linux `g6e.xlarge` in `us-east-1`, L40S 48 GB GPU,
32 GB host RAM, 100 GB encrypted gp3 root volume, no inbound public service.
Use the UMI v2 environment with a compatible NVIDIA driver. Transfer this branch
and prepared assets, and store checkpoints and outputs on the volume. No AWS
resources are created by this package.

The AWS Pricing API quote obtained on 2026-09-10 was $1.861/hour on demand:
a two-hour compute allowance is $3.722, plus EBS and network. Recheck pricing
before launch. Loading time is unmeasured. Use an instance-side shutdown timer
independent of the inference process, plus a process timeout; set EC2's
instance-initiated shutdown behavior to **stop** and verify it before starting.
For example, `sudo shutdown -h +115` and a 105-minute `timeout` around the run
leave time for graceful output handling. Copy results off the volume after the
stop; stopped EBS storage remains billable. These are run instructions, not an
automatically enforced account spending limit.

Start with both protocols for Experiment 3 prediction to exercise warmup video,
comprehension, and a full 43-trial history. Review invalids, memory, context size,
late-trial latency, and video sampling. Resume cached history if the pilot ends
before completion. Do not estimate full-suite duration until those measurements
exist. A complete first suite has 16 sessions and 682 main presentations plus
instructions, warmups, and checks. The cheaper `g6.xlarge` ($0.8048/hour in the
same quote) has 24 GB GPU memory; use it only if the unchanged protocol fits.

## Validation

```sh
python -m pytest tests/test_mental_jenga.py tests/test_import_hygiene.py -q
```

Local-data tests skip when the study is absent. Prepared-original tests also
require its manifest. With the prepared study and optional parser dependencies,
144 focused and regression tests pass. Both complete protocol flows are exercised
for every condition. The real pinned Qwen processor has been checked locally with
two tower images and one reconstructed video, including its frame timestamps.
The typed grammar accepts valid outputs for every supplied trial. The validation
environment reports an existing scikit-learn 1.5.2 compatibility warning; this
benchmark uses Pearson correlation, not scikit-learn's behavioral readout.
Real Qwen weights, GPU memory fit, token-level constrained model generation,
and paid AWS inference have not yet been validated.

Sources: [Mental Jenga paper](https://cicl.stanford.edu/papers/zhou2023jenga.pdf),
[released experiment source](https://github.com/cicl-stanford/mental_jenga/tree/dc3bca49fa407d4cecdadcd4bad2694978ab432c),
[CogGym](https://coggym.org/), [EML documentation](https://coggym-docs-8022f.web.app/),
[Qwen3-VL](https://github.com/QwenLM/Qwen3-VL),
[JSON Schema constrained decoding](https://github.com/noamgat/lm-format-enforcer),
[AWS G6e specifications](https://aws.amazon.com/ec2/instance-types/g6e/).

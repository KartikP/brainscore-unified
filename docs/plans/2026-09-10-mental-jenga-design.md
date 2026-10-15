# Mental Jenga: EML and original-procedure benchmarks

Status: implementation authorized and developed on `feat/mental-jenga-benchmarks`,
branched from `unified-model-interface-v2` in the unified repository.
No GPU resources have been started. Nothing has been committed or pushed.

## Agreed scope

- Preserve CogGym query types, tags, options, bounds, and response representations.
- Provide two protocol variants: the supplied CogGym EML adaptation and a
  reconstruction of the original human procedure.
- Cover all three experiments and eight experiment-condition pairs per variant.
- Score human agreement separately by experiment and condition. Retain raw
  responses, invalid-response counts, and physical-outcome diagnostics.
- Reproduce information, sequence, feedback, and response semantics. Mouse
  execution is not a primary measurement.
- Use an open-weight model and cost-conscious AWS inference.
- Do not commit or push without a user request.

## Sources and limits

Local sources:

- `/Users/kartik/Downloads/eml-renderer.html`
- `/Users/kartik/Downloads/Zhou2023Mental/`

Public sources:

- https://coggym.org/
- https://coggym-docs-8022f.web.app/trial_schema.html
- https://coggym-docs-8022f.web.app/instruction_schema.html
- https://coggym-docs-8022f.web.app/human_data_schema.html
- https://cicl.stanford.edu/papers/zhou2023jenga.pdf
- https://github.com/cicl-stanford/mental_jenga/tree/dc3bca49fa407d4cecdadcd4bad2694978ab432c

CogGym's model evaluation runner is unavailable. The EML variant can reproduce
the supplied presentation and response schema, but cannot claim equivalence to
CogGym's unknown model prompts, parser, retries, sampling, or leaderboard scores.
Record our inference contract as an explicit, versioned adaptation.

The renderer was inspected as source. Interactive rendering has not been
verified because no browser was available through computer-use tools.

## Audited local data

| Experiment | Conditions | Presented towers per condition | Scored towers per condition | Omitted human target |
| --- | --- | ---: | ---: | --- |
| 1 | selection, prediction, responsibility | 42 | 41 | tower 05 |
| 2 | selection, prediction, responsibility | 43 | 42 | tower 43 |
| 3 | prediction, responsibility | 43 | 42 | tower 43 |

Experiment 3 also contains a comprehension trial. There are 333 scored
trial-condition records across the package. Every referenced flow item and
media asset exists. Every supplied mean agrees with the recomputed individual
response mean. Each condition has ten predefined EML sequences.

The supplied individual-response files do not explicitly preserve participant
identities across trials. Do not treat response-array positions as participant
IDs. The original SQLite data contain participant-linked trial records, but
completeness, filtering, code versions, and correspondence to published results
remain to be verified. In particular, the inspected Experiment 1 prediction /
responsibility database has only four rows and did not provide a populated
datastring in the initial inspection; it is not sufficient on its own.

## Protocol variants

### EML adaptation

Execute the selected condition and sequence exactly as represented in EML:
instruction pages and example images, referenced test trials, then ordered main
trials including catches. Preserve the supplied question text and slider
anchors. Keep instruction images in their supplied order. Do not automatically
insert warm-ups, quizzes, feedback, or randomized orders absent from the EML.

### Original procedure reconstruction

Prepare a provenance manifest linking each instruction, trial asset, physics
configuration, response control, and transition to the original source.
Reconstruct warm-up animations using the original engine and snapshots; do not
substitute static examples or symbolic scene descriptions. Validate the rendered
motion before model evaluation. Temporal presentation parameters belong in the
manifest and cache identity.

Resolve these discrepancies before labeling a run a verified reconstruction:

- The paper describes at least five warm-up animations followed by a
  comprehension check. Released Experiment 3 code instead uses instructions,
  comprehension, practice, then trials. Failed comprehension returns to
  instructions.
- Released Experiment 1 selection code goes from instructions to practice to
  testing; its comprehension routine is not a pre-task gate on that path.
- Experiment 3's paper describes prediction anchors as definitely not / definitely
  yes. Released prediction code uses not at all / very much, as does local EML.
- Practice controls and completion gating need examination in both task scripts
  and templates. A simulation-launch counter is not by itself evidence that five
  completed animations were watched.
- Original brick clicking and EML numbered options differ. Document the response
  mapping without supplying privileged scene geometry. Any added visual labels
  constitute an adaptation and must be reported.

Use executable code as evidence about implementation, not proof of the exact
deployed study version. Record paper/code discrepancies and the selected
interpretation. Do not silently repair them in the EML variant.

## UMI v2 design

A benchmark-owned session drives a subject via `Subject.interact(session)`.
Keep the protocol controller separate from the model adapter and scoring code.
The session supplies participant-visible instruction, text, and vision events;
the subject emits behavior events. Include presentation identity and response
schema in the documented session metadata contract. Group text and media for a
single screen before requesting a response. Instruction-only screens must not
elicit scored answers.

The session owns condition assignment, sequence choice, preparation transitions,
response collection, comprehension feedback, trial advancement, and completion.
The subject owns model preprocessing and inference. Reset between simulated
participants and conditions; retain the declared history within a participant.
Never silently truncate prior instructions or warm-up content to fit memory.
If context exceeds the limit, stop with a recorded failure or run a separately
identified context policy.

Answers, quiz correctness, human targets, exclusion labels, ground truth, and
symbolic scene geometry remain evaluator-side. Only release feedback the human
procedure supplies, after the corresponding response.

The existing UMI helpers cannot be used unchanged:

- `BrainScoreModel.interact` currently bridges behavioral sessions through
  `start_task` and a StimulusSet rather than consuming arbitrary protocol events.
- Behavioral generation is restricted to one label and one-hot output.
- Invalid labels are replaced with the first label.
- The API helper reads one image and ignores row text when an image is present.
- The generic behavior collector assumes label/probability arrays.

Implement a reusable typed-response path, not a Mental-Jenga-specific branch in
the model. Preserve existing legacy paths and scores. Channel declarations alone
do not prove support for temporal vision or a particular response schema; the
session and adapter need explicit, validated capability requirements. Prefer
generated JSON text on the existing behavior channel, with a typed decoder at
the session boundary, to inventing undocumented payload/channel semantics.

## Responses and scoring

Use trial ID and query tag as identity. Retain raw generated text and decoded
values. Multiple selection is a multi-hot vector in canonical EML option order,
not a probability distribution constrained to sum to one. Slider responses are
numeric values in the declared range; fall counts require integer values.

Distinguish a legitimate empty selection, explicit None, an omitted answer, an
out-of-range number, an incompatible None-plus-bricks selection, and malformed
output. Never replace invalid output with zero, None, or the first option.
Schema constraints can enforce representation without revealing correctness.
Do not give extra cognitive hints during format repair. Keep any retry policy
fixed, visible, and distinct from the original comprehension retry procedure.

Proposed scoring is Pearson correlation with human mean responses, supplemented
by RMSE in original units. For selection, compare per-brick selection frequency;
report the redundant None option separately rather than treating it as an extra
physical brick. State item weighting explicitly. Keep the two protocol variants
on matched human targets and scored item sets when comparing them.

Full scores require complete valid coverage; report incomplete-run diagnostics
without presenting selective omission as a complete benchmark score. Catch
performance is reported separately. Do not discard model runs after inspecting
their human-agreement score.

Derive participant split-half reliability only after participant linkage is
verified. Until then, report raw agreement with ceiling unavailable, rather than
inventing a ceiling of one. Any item-wise resampling ceiling must be separately
labeled and justified. Confirm the normalization convention before registration.

## Model and AWS plan

Initial model: `Qwen/Qwen3-VL-8B-Instruct`, BF16, with checkpoint and processor
revisions pinned. Use the same revision and precision for both protocol variants.
The 32B model is a later comparison, not the first cost baseline.

Source: https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct

Prices queried directly with `aws pricing get-products` on 2026-09-10 for Linux,
shared tenancy, no preinstalled software, used capacity, US East (N. Virginia).
Returned effective date: 2026-09-01. These are instance compute rates only.

| Instance | GPU | GPU memory, marketed | On-demand USD/hour |
| --- | --- | ---: | ---: |
| g6.xlarge | NVIDIA L4 | 24 GB | 0.8048 |
| g6e.xlarge | NVIDIA L40S | 48 GB | 1.8610 |

Specifications:

- https://aws.amazon.com/ec2/instance-types/g6/
- https://aws.amazon.com/ec2/instance-types/g6e/
- https://aws.amazon.com/ec2/pricing/on-demand/

Start with a bounded pilot on g6e.xlarge. An 8B model needs approximately 16 GB
for BF16 weights alone; video preprocessing, inference workspace, and retained
context add memory. The 48 GB GPU provides room to measure the actual protocol.
Do not assert that a full session fits before profiling it. The g6.xlarge host
also has less CPU RAM, which matters for model loading and video decoding.

Pilot budget proposal: two instance hours, USD 3.722 compute, plus storage and
network charges. This is a proposed limit, not an observed runtime or a budget
approval. No instance has been launched. A 10-hour allowance would be USD 18.61
compute, but full-run duration cannot be estimated until the pilot measures
preparation and late-session inference cost.

Measure valid responses per dollar, peak GPU and host memory, maximum context,
video preparation time, and per-trial latency. Test the cheaper g6.xlarge only
if the same precision, frame sampling, and history policy fit. Quantization is
a distinct model variant, not an undocumented response to memory pressure.

Use a short on-demand pilot for predictable progress. Consider Spot after
restart/resume is verified and an availability-zone quote is obtained. Resume
must replay the same history, including prior model responses, and restore RNG
state for stochastic sampling. Cache entries must include protocol, trial,
history, schema, media, checkpoint, preprocessing, seed, and inference settings.
Reuse within a run must not turn intended independent samples into duplicates.

For the first complete pass, use one sequence per condition per protocol:
16 independent sessions, 682 main presentations including catches, plus
instructions and preparation. All ten supplied EML sequences and stochastic
replicates are subsequent evaluation dimensions, not prerequisites for a smoke
test. Report single-run selections as binary predictions; do not claim they
estimate a model response distribution.

Before launching, prepare a concrete instance configuration, storage estimate,
maximum runtime, stop mechanism, result destination, and resume procedure. Stop
compute after the run and record billed runtime; stopped-instance storage still
costs money. Do not allocate resources while implementation is unresolved.

## Validation and remaining work

Local, model-free checks: EML resolution and schema validation; no-answer versus
None handling; query identity; range checks; hidden-target isolation; exact
event order; comprehension branches; reset boundaries; checkpoint history
equivalence; aggregation and scoring against known fixtures; lazy plugin imports;
and compatibility rejection for unsupported responses or temporal vision.

GPU checks: checkpoint loading, image-plus-text presentation, warm-up video
sampling, typed responses for every condition, longest-session memory, invalid
response rate, deterministic replay under the documented configuration, a
random-response floor, and paired protocol scores. No real-model checks have
been run yet.

Implementation follows the released-code interpretation: experiments 1–2 have
post-task checks, while experiment 3 gates practice on comprehension. Prepared
assets contain five original-engine warmup videos per condition, original slider
images, and numbered selection images. Experiment 3 scene geometry and colored
brick identity match all 43 supplied mappings. The preparation manifest records
the inconsistent experiment 2 practice loader path and the selected resolution.
Pillow rendering replaces the original browser rasterizer; representative frames
have been visually inspected, without claiming browser pixel equivalence.

See `brainscore/benchmarks/zhou2023mental/README.md` for the implemented contract,
preparation, runner, scoring, and AWS pilot configuration. Before publishing
normalized scores, verify human participant linkage and ceiling computation.
The pinned processor and video helper have passed local image/video preparation;
an explicit typed grammar avoids an observed LMFE numeric-enum array bug.

## Independent assessment, 2026-09-14

A bounded `g6e.xlarge` pilot ran real Qwen3-VL-8B inference on both protocols of
Experiment 3 prediction, plus Experiment 1 prediction and selection as a
diagnostic. Findings and evidence are in
`mental-jenga-validation/ASSESSMENT-2026-09-14.md`; raw outputs are under
`mental-jenga-validation/pilot-2026-09-14/`. Six defects were fixed: the LMFE
vocabulary table was rebuilt per trial; the choice grammar admitted an
index/label disagreement that `decode_response` then rejected, discarding the
condition; whitespace in the grammar was unbounded; `test_trial` feedback and
delay were read from the reused trial instead of the flow item that referenced
it; `torchvision` was missing from the `mental-jenga` extra although
`qwen-vl-utils` imports it; and the video decoder backend was neither pinned nor
recorded, although different decoders sample different frames under the same
cache key. Reported GPU memory now includes reserved bytes, which the pilot
showed to be about twice the allocated bytes.

Context fits the documented policy with no truncation: the largest session
(Experiment 2 selection, original) ends at 36,259 input tokens against the
65,536 cap. The driver held 41.8 GiB of the 48 GB card at peak, so the cheaper
24 GB `g6.xlarge` is not a drop-in alternative at these settings.

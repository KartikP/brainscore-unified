"""For maintainers: a check of recording and interventions in experiments before a release. The engine (loading and scoring) does not need it.

Qualify CogGym recording and intervention with a cached, small trained model.

This CPU smoke run uses Hu2023Fine/exp1; it is not a leaderboard reproduction.
It needs a ready CogGym folder (made by Brain-Score at a first load) and a model snapshot,
and never downloads.
qualification.json is written on success and on failure (status, error, hashes).
For the shorter registered-benchmark walkthrough, see docs/guides/external_libraries.md.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
from typing import Any

import torch
from transformers import AutoProcessor, Idefics3ForConditionalGeneration

from brainscore.experiments import (
    Ablate,
    Experiment,
    RecordActivity,
    RecordInputsOutputs,
    RecordReasoning,
    TorchInstrumentation,
    compare_outputs,
    replay_sessions,
)
from brainscore.harnesses.coggym import CogGymRunner
from brainscore import BrainScoreModel
from brainscore_core.events import Selection

from example_qualification import (
    SMOLVLM_MANIFEST,
    check_ablation,
    environment,
    qualification_report,
    require,
    snapshot_digest,
    source_revision,
    verify_model_identity,
)


class LocalTextAdapter:
    """Call a cached SmolVLM model with CogGym's request arguments.

    CogGym calls the object that answers its requests a "provider"; this is one."""

    def __init__(self, model_path: Path) -> None:
        self.processor = AutoProcessor.from_pretrained(
            model_path,
            local_files_only=True,
        )
        self.model = Idefics3ForConditionalGeneration.from_pretrained(
            model_path,
            local_files_only=True,
            dtype=torch.float32,
        ).eval()
        self.requests = []

    def reset(self, repetition: int) -> None:
        # Greedy generation has no conversation state or sampling RNG to reset.
        self.requests = []

    def complete_with_metadata(
        self,
        system: str,
        messages: list[dict[str, Any]],
        model: str,
        temperature: float,
        max_tokens: int,
    ) -> dict[str, Any]:
        if temperature != 0:
            raise ValueError('This CPU parity example requires greedy decoding: temperature=0')
        if any(not isinstance(message['content'], str) for message in messages):
            raise ValueError('This example supports text trials only')
        request = {
            'system': system,
            'messages': messages,
            'model': model,
            'temperature': temperature,
            'max_tokens': max_tokens,
        }
        self.requests.append(deepcopy(request))

        # Format CogGym's prompt for this model without adding task instructions.
        chat = [{'role': 'system', 'content': [{'type': 'text', 'text': system}]}]
        for message in messages:
            chat.append({
                'role': message['role'],
                'content': [{'type': 'text', 'text': message['content']}],
            })
        text = self.processor.apply_chat_template(
            chat,
            add_generation_prompt=True,
            tokenize=False,
        )
        inputs = self.processor(text=text, return_tensors='pt')
        with torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=False,
            )
        tokens = output[:, inputs['input_ids'].shape[-1]:]
        return {
            'text': self.processor.batch_decode(tokens, skip_special_tokens=True)[0],
            'reasoning': None,
            'token_usage': {
                'input_tokens': inputs['input_ids'].shape[-1],
                'output_tokens': tokens.shape[-1],
            },
        }


def _read_trials(directory: Path) -> list[dict[str, Any]]:
    return json.loads((directory / 'run-001.json').read_text())['trials']


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path, required=True)   # a ready CogGym folder
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--trials', type=int, default=3)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error('--trials must be positive')

    # Create the output first so any later failure leaves a failed report.
    args.output_dir.mkdir(parents=True, exist_ok=False)
    model_id = SMOLVLM_MANIFEST['repository']
    report = {
        'purpose': 'trained-model CPU tool qualification; not a leaderboard reproduction',
        'leaderboard_reproduction': False,
        'provenance': {
            'model_id': model_id,
            'model_path': str(args.model_path.resolve()),
            'folder': str(args.folder.resolve()),
            'environment': environment(),
        },
    }
    with qualification_report(args.output_dir / 'qualification.json', report):
        qualify(args, model_id, report)
    print(json.dumps(report, indent=2, default=str))


def qualify(args, model_id: str, report: dict[str, Any]) -> None:
    # Require pre-staged assets; nothing here downloads.
    provenance = report['provenance']
    if not args.folder.is_dir():
        raise FileNotFoundError(f'Stage the CogGym folder first (load a CogGym benchmark once to make it): {args.folder}')
    # The model is identified by content before anything loads it.
    provenance['model_identity'] = verify_model_identity(args.model_path, SMOLVLM_MANIFEST)
    provenance['model_sha256'] = snapshot_digest(args.model_path)
    provenance['coggym_source'] = source_revision(args.folder / 'checkout')

    # Prepare a small question subset before loading the model.
    prepared = CogGymRunner(
        args.folder,
        model=model_id,
        temperature=0,
        max_tokens=32,
    )
    if args.trials > len(prepared.trial_ids):
        raise ValueError('--trials exceeds the canonical selection')
    runner = CogGymRunner(
        args.folder,
        model=model_id,
        temperature=0,
        max_tokens=32,
        trial_ids=prepared.trial_ids[:args.trials],
    )
    report['scope'] = runner.describe()

    # Connect the adapter to the same subject interface used by other UMI tools.
    adapter = LocalTextAdapter(args.model_path)
    def reply(prompt):
        # A reply part over the same adapter: the instruction is CogGym's system
        # text and the trial's text is its user message, so the request equals
        # the one CogGym's own client sends, and the task's settings are CogGym's.
        texts = dict(zip(prompt.names, (content for _, content in prompt.parts)))
        response = prompt.response
        return adapter.complete_with_metadata(
            system=texts.get('instruction', ''),
            messages=[{'role': 'user', 'content': texts['text']}],
            model=model_id, temperature=response.temperature or 0,
            max_tokens=response.max_tokens,
        )['text']

    # Provenance: the model path and its SHA-256 are in qualification.json.
    subject = BrainScoreModel(model_id, in_channels={'text'}, reply=reply)

    # Choose half the intermediate MLP units in one layer, not half the model.
    layer = 'model.text_model.layers.0.mlp.up_proj'
    module = dict(adapter.model.named_modules())[layer]
    generator = torch.Generator().manual_seed(7)
    shuffled = torch.randperm(module.out_features, generator=generator)
    indices = sorted(shuffled[:module.out_features // 2].tolist())
    selected = Selection(layer=layer, indices=indices)
    instrumentation = TorchInstrumentation(adapter.model)  # Connect layer hooks.

    def execute(name, ablate=False):
        tools = [RecordInputsOutputs(), RecordReasoning()]
        if ablate:
            tools.extend([
                RecordActivity([layer], when='before', name='before'),
                Ablate([selected]),  # Zero the selected outputs during this run.
            ])
        tools.append(RecordActivity([layer]))  # Record after any intervention.
        result = Experiment(
            subject=subject,
            protocol=runner.protocol(reset=adapter.reset),
            tools=tools,
            instrumentation=instrumentation,
            output_dir=args.output_dir / name,
            metadata={
                'purpose': 'trained-model smoke qualification',
                'ablation_layer': layer,
                'ablation_indices': indices if ablate else [],
                'selection_seed': 7,
                'temperature': 0,
            },
        ).run()
        require(not any(layer._forward_hooks for layer in adapter.model.modules()),
                f'no forward hooks remain after {name}')
        return result

    # Verify that recording preserves requests, answers, parsing, and scoring.
    direct = runner.run(
        adapter,
        output_dir=args.output_dir / 'direct',
        reset=adapter.reset,
    )
    direct_requests = deepcopy(adapter.requests)
    recorded = execute('recorded')
    require(adapter.requests == direct_requests, 'recorded requests match direct requests')
    require(direct == recorded.value, 'recorded score matches direct score')
    original_trials = _read_trials(args.output_dir / 'direct')
    require(original_trials == _read_trials(recorded.directory / 'coggym'),
            'recorded trials match direct trials')
    report['recording_preserves_requests_outputs_parsing_scores'] = True

    # Use separate runs: CogGym question IDs are metadata, not UMI trial filters.
    intervened = execute('ablated', ablate=True)
    check_ablation(intervened.record, indices, module.out_features)
    restored = execute('restored')
    require(original_trials == _read_trials(restored.directory / 'coggym'),
            'restored trials match direct trials')
    report['restored_outputs_match'] = True

    # Replay sends the saved requests again, one session per recorded call; it
    # does not rerun CogGym. Reset the adapter as the recorded run did first.
    adapter.reset(1)
    replay = Experiment(
        subject=subject,
        protocol=replay_sessions(recorded.directory),
        tools=[RecordInputsOutputs()],
        output_dir=args.output_dir / 'replay',
    ).run()
    comparison = compare_outputs(recorded.directory, replay.directory)
    report['replay'] = comparison
    require(comparison['equal'], 'replayed outputs match recorded outputs')

    # Save the verification results separately from the scientific trial records.
    altered_trials = _read_trials(intervened.directory / 'coggym')
    report['ablation'] = {
        'layer': layer,
        'units': len(indices),
        'total_units': module.out_features,
        'selected_outputs_zero': True,
        'unselected_outputs_unchanged': True,
        'changed_responses': sum(
            original['response'] != changed['response']
            for original, changed in zip(original_trials, altered_trials)
        ),
        'changed_parsed_answers': sum(
            original['parsed'] != changed['parsed']
            for original, changed in zip(original_trials, altered_trials)
        ),
    }


if __name__ == '__main__':
    main()

"""Run matched Mental Jenga conditions with durable response records.

The default subject is model-free. Selecting Qwen explicitly requires CUDA and
the model download preflight. This module never provisions cloud resources.
"""

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import time

from brainscore import score
from brainscore.harnesses.eml import ProtocolError
from brainscore.model_helpers.eml_subject import RandomEMLSubject
from .benchmark import MentalJenga


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if hasattr(value, 'item'):
        return json_safe(value.item())
    return value


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(json_safe(value), indent=2, allow_nan=False))
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=['eml-random', 'qwen3-vl-8b-instruct-eml'], default='eml-random')
    parser.add_argument('--protocol', choices=['coggym', 'original', 'all'], default='all')
    parser.add_argument('--experiment', type=int, choices=[1, 2, 3])
    parser.add_argument('--condition', choices=['selection', 'prediction', 'responsibility'])
    parser.add_argument('--sequence', default='seq_1')
    parser.add_argument('--seed', type=int, default=0, help='Random-null seed; Qwen uses greedy decoding')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resume', action='store_true', help='Replay deterministic cached history for interrupted runs')
    parser.add_argument('--max-new-tokens', type=int, default=512)
    parser.add_argument('--max-context-tokens', type=int, default=65536)
    parser.add_argument('--video-fps', type=float, default=8.0)
    args = parser.parse_args()
    protocols = ['coggym', 'original'] if args.protocol == 'all' else [args.protocol]
    experiments = [args.experiment] if args.experiment else [1, 2, 3]
    # Validate all assets and flows before loading any expensive model weights.
    benchmarks = [MentalJenga(e, c, p, sequence=args.sequence) for p in protocols for e in experiments
                  for c in (('selection', 'prediction', 'responsibility') if e < 3
                            else ('prediction', 'responsibility'))
                  if args.condition is None or c == args.condition]
    if not benchmarks:
        parser.error('No matching experiment/condition')
    output = args.output.resolve()
    if output.exists() and not args.resume:
        parser.error('Output exists; choose another directory or use --resume')
    output.mkdir(parents=True, exist_ok=True)
    parameters = {k: v for k, v in vars(args).items() if k not in {'output', 'resume'}}
    identity = {'parameters': parameters,
                'benchmarks': {b.identifier: b.provenance for b in benchmarks}}
    identity_path = output / 'run.json'
    if args.resume and identity_path.exists():
        if json.loads(identity_path.read_text()) != identity:
            raise ProtocolError('Cannot resume with different data, protocol, or run settings')
    else:
        write_json(identity_path, identity)
    if args.model == 'eml-random':
        subject = RandomEMLSubject(seed=args.seed)
    else:
        from brainscore.models.qwen3_vl_eml.model import InferenceConfig, get_model
        subject = get_model(config=InferenceConfig(max_new_tokens=args.max_new_tokens,
                            max_context_tokens=args.max_context_tokens, video_fps=args.video_fps),
                            cache_dir=output / 'cache')
    configuration_path = output / 'model.json'
    if args.resume and configuration_path.exists() and json.loads(
            configuration_path.read_text()) != subject.configuration:
        raise ProtocolError('Cannot resume with different model/preprocessing/software configuration')
    write_json(configuration_path, subject.configuration)
    failures = 0
    for benchmark in benchmarks:
        destination = output / f'{benchmark.identifier}.json'
        if args.resume and destination.exists():
            previous = json.loads(destination.read_text())
            if previous.get('status') == 'completed':
                print(f'{benchmark.identifier}: already complete', flush=True)
                continue
        started = time.monotonic()
        with (output / f'{benchmark.identifier}.responses.jsonl').open('a') as log:
            def record(value):
                value = {**value, 'recorded_at': datetime.now(timezone.utc).isoformat()}
                log.write(json.dumps(json_safe(value), allow_nan=False) + '\n')
                log.flush()
                os.fsync(log.fileno())
            subject.on_response = record
            try:
                result = score(subject, benchmark, check_mem=False)
                status = 'completed' if result.attrs['complete'] else 'invalid_responses'
                report = {'status': status, 'score': float(result), 'attributes': result.attrs}
                if status != 'completed':
                    failures += 1
            except (ProtocolError, RuntimeError) as error:
                failures += 1
                report = {'status': 'failed', 'error': str(error),
                          'responses': benchmark.last_session.responses if benchmark.last_session else []}
            report.update({'benchmark': benchmark.identifier,
                           'elapsed_seconds': time.monotonic() - started})
            write_json(destination, report)
            print(f'{benchmark.identifier}: {report["status"]}; score={report.get("score")}', flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()

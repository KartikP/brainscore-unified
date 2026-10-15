"""Read EML and align human responses by trial, tag, and option position."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path

from brainscore.data import local
from brainscore.harnesses.eml import ProtocolError, resolve_media, response_schema


def study_root() -> Path:
    return local.path('zhou2023mental')


def read_jsonl(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    ids = [row['id'] for row in rows]
    if len(ids) != len(set(ids)):
        raise ProtocolError(f'Duplicate IDs in {path.name}')
    return rows


def load_bundle(experiment: int, root: Path | None = None) -> dict:
    if experiment not in (1, 2, 3):
        raise ProtocolError('Mental Jenga has experiments 1, 2, and 3')
    root = (root or study_root()) / f'exp{experiment}'
    config = json.loads((root / 'config.json').read_text())
    trials = read_jsonl(root / 'trial.jsonl')
    instructions = read_jsonl(root / 'instruction.jsonl')
    ids = {t['id'] for t in trials}
    if ids & {i['id'] for i in instructions}:
        raise ProtocolError('Trial and instruction IDs collide')
    for t in trials:
        response_schema(t['queries'])
        resolve_media(root, t['stimuli'])
    all_ids = ids | {i['id'] for i in instructions}
    for flow in config['experimentFlow']:
        for sequence in flow['sequences']:
            for block in sequence['blocks']:
                if set(block) - all_ids:
                    raise ProtocolError('Unresolved experimentFlow reference')
    digest = hashlib.sha256()
    names = ['config.json', 'trial.jsonl', 'instruction.jsonl',
             'human_data_ind.json', 'human_data_mean.json']
    names += [n for n in ('ground_truth_ind.json', 'ground_truth_mean.json') if (root / n).exists()]
    for name in names:
        digest.update(name.encode())
        digest.update((root / name).read_bytes())
    return {'root': root, 'config': config, 'trials': trials,
            'instructions': instructions, 'fingerprint': digest.hexdigest()}


def load_stimuli(experiment: int):
    from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet
    bundle = load_bundle(experiment)
    records = []
    for trial in bundle['trials']:
        media = resolve_media(bundle['root'], trial['stimuli'])
        first = next((s['media_url'][0] for s in media if s['input_type'] == 'img'), '')
        records.append({'stimulus_id': trial['id'], 'image_file_name': first})
    stimuli = StimulusSet(records)
    stimuli.identifier = f'Zhou2023Mental.exp{experiment}'
    stimuli.stimulus_paths = {r['stimulus_id']: Path(r['image_file_name'])
                             for r in records if r['image_file_name']}
    return stimuli


def load_targets(experiment: int):
    import numpy as np
    from brainscore_core.supported_data_standards.brainio.assemblies import BehavioralAssembly
    bundle = load_bundle(experiment)
    root = bundle['root']
    individual = json.loads((root / 'human_data_ind.json').read_text())
    supplied = json.loads((root / 'human_data_mean.json').read_text())
    metadata_keys = {'participants_info', 'judgment_count'}
    unknown = individual.keys() - {t['id'] for t in bundle['trials']} - metadata_keys
    if individual.keys() != supplied.keys() or unknown:
        raise ProtocolError('Human response trial IDs do not match the supplied trial definitions')
    rows = []
    for trial in bundle['trials']:
        if trial['id'] not in individual:
            continue
        for query in trial['queries']:
            tag = query.get('tag')
            if tag is None:
                continue
            values = np.asarray(individual[trial['id']][tag], dtype=float)
            if not values.size or not np.isfinite(values).all():
                raise ProtocolError(f'Invalid human responses: {trial["id"]}/{tag}')
            options = query.get('option', [])
            if query['type'] == 'multi-select':
                if values.ndim != 2 or values.shape[1] != len(options):
                    raise ProtocolError('Human selection length differs from options')
                means = values.mean(axis=0)
                expected = [supplied[trial['id']][tag][f'{tag}_{i + 1}']
                            for i in range(len(options))]
                indices = range(len(options))
            else:
                means = [values.mean()]
                expected = [supplied[trial['id']][tag]]
                indices = [-1]
            if not np.allclose(means, expected, rtol=0, atol=1e-10):
                raise ProtocolError('Supplied human means do not match individuals')
            for mean, index in zip(means, indices):
                rows.append((trial['id'], tag, index,
                             options[index] if index >= 0 else '', float(mean), len(values)))
    result = BehavioralAssembly(
        [r[4] for r in rows], dims=['presentation'], coords={
            'stimulus_id': ('presentation', [r[0] for r in rows]),
            'query_tag': ('presentation', [r[1] for r in rows]),
            'option_index': ('presentation', [r[2] for r in rows]),
            'option_text': ('presentation', [r[3] for r in rows]),
            'n_responses': ('presentation', [r[5] for r in rows]),
        })
    result.attrs['bundle'] = bundle
    result.attrs['individual_responses'] = deepcopy(individual)
    result.attrs['ceiling_status'] = 'unavailable: participant linkage unverified'
    return result

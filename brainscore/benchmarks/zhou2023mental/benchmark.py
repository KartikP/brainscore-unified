"""Human agreement for eight conditions under two EML protocol variants."""

from copy import deepcopy
import json

import numpy as np

from brainscore import load_dataset, load_stimulus_set
from brainscore_core.benchmarks import BenchmarkBase
from brainscore_core.metrics import Score, per_unit_pearson
from brainscore.harnesses.eml import EMLSession, ProtocolError
from .protocol import build_screens


class MentalJenga(BenchmarkBase):
    required_modalities = {'vision', 'text'}
    required_input_channels = {'vision', 'text', 'instruction'}
    requested_output_channels = {'behavior'}

    def __init__(self, experiment: int, condition: str, protocol: str = 'coggym',
                 *, sequence: str = 'seq_1', max_quiz_attempts: int = 3):
        key = f'Zhou2023Mental.exp{experiment}'
        self.targets = load_dataset(key)
        self.stimulus_set = load_stimulus_set(key)
        self.screens, self.provenance = build_screens(
            self.targets.attrs['bundle'], condition, sequence, protocol)
        self.experiment, self.condition, self.protocol = experiment, condition, protocol
        self.sequence, self.max_quiz_attempts = sequence, max_quiz_attempts
        self.last_session = None
        physical_path = self.targets.attrs['bundle']['root'] / 'ground_truth_mean.json'
        self.physical_outcomes = json.loads(physical_path.read_text()) if physical_path.is_file() else {}
        super().__init__(f'{key}-{condition}-{protocol}', Score(float('nan')),
                         version=1, parent='behavioral', bibtex='''@article{zhou2023mental,
 title={Mental jenga: A counterfactual simulation model of causal judgments about physical support},
 author={Zhou, Liang and Smith, Kevin A. and Tenenbaum, Joshua B. and Gerstenberg, Tobias},
 journal={Journal of Experimental Psychology: General}, year={2023},
 doi={10.1037/xge0001392}}''')

    def __call__(self, candidate) -> Score:
        if 'eml-response-v1' not in getattr(candidate, 'session_contracts', ()):
            raise ProtocolError('This benchmark requires native eml-response-v1 interaction')
        if any(s['input_type'] == 'video' for screen in self.screens for s in screen.stimuli
               ) and not getattr(candidate, 'temporal_vision', False):
            raise ProtocolError('Original warm-ups require temporal vision support')
        needed = {q['type'] for s in self.screens for q in s.queries
                  if q['type'] != 'text-instruction'}
        if needed - set(getattr(candidate, 'response_types', ())):
            raise ProtocolError('Subject cannot express the required response types')
        session = self.last_session = EMLSession(
            self.screens, max_quiz_attempts=self.max_quiz_attempts,
            identity={'benchmark': self.identifier, 'version': 1, 'provenance': self.provenance,
                      'max_quiz_attempts': self.max_quiz_attempts})
        candidate.reset()
        try:
            candidate.interact(session)
            session.assert_complete()
            result = self._score(session)
            result.attrs['model_configuration'] = deepcopy(getattr(candidate, 'configuration', {}))
            result.attrs['requests'] = deepcopy(getattr(candidate, 'request_log', []))
            return result
        finally:
            candidate.reset()

    def _score(self, session: EMLSession) -> Score:
        trial_ids = [s.identifier for s in self.screens if s.role == 'trial']
        if len(trial_ids) != len(set(trial_ids)):
            raise ProtocolError('Repeated main trials need an explicit repetition design')
        records = {r['screen_id']: r for r in session.responses if r['role'] == 'trial'}
        predictions, targets, none_predictions, none_targets = [], [], [], []
        missing = []
        target_ids = set()
        for i in range(self.targets.sizes['presentation']):
            sid = str(self.targets['stimulus_id'].values[i])
            if sid not in trial_ids:
                continue
            target_ids.add(sid)
            tag = str(self.targets['query_tag'].values[i])
            option = int(self.targets['option_index'].values[i])
            record = records.get(sid)
            value = record['values'].get(tag) if record and record['values'] is not None else None
            if value is None:
                missing.append(f'{sid}/{tag}')
                continue
            value = value[option] if option >= 0 else value
            if str(self.targets['option_text'].values[i]) == 'None':
                none_predictions.append(value)
                none_targets.append(float(self.targets.values[i]))
            else:
                predictions.append(value)
                targets.append(float(self.targets.values[i]))
        if not target_ids:
            raise ProtocolError('No human targets match this condition')
        x, y = np.asarray(predictions, dtype=float), np.asarray(targets, dtype=float)
        complete = not missing and len(records) == len(trial_ids) and all(
            r['error'] is None for r in records.values())
        defined = complete and len(x) > 1 and np.ptp(x) > 0 and np.ptp(y) > 0
        raw = float(per_unit_pearson(x[:, None], y[:, None])[0]) if defined else float('nan')
        score = Score(raw)
        physical = []
        physical_expected = sum(isinstance(value, (int, float)) for sid in trial_ids
                                for value in self.physical_outcomes.get(sid, {}).values())
        for sid, record in records.items():
            for tag, target in self.physical_outcomes.get(sid, {}).items():
                value = record['values'].get(tag) if record['values'] is not None else None
                if isinstance(target, (int, float)) and isinstance(value, (int, float)):
                    physical.append({'stimulus_id': sid, 'query_tag': tag,
                                     'model': value, 'physical_outcome': target})
        score.attrs.update({
            'raw': raw, 'normalization': 'raw Pearson r; ceiling unavailable',
            'ceiling_status': self.targets.attrs['ceiling_status'],
            'rmse': float(np.sqrt(np.mean((x - y) ** 2))) if complete else float('nan'),
            'complete': complete, 'correlation_defined': defined,
            'n_scored_values': len(x), 'n_target_trials': len(target_ids),
            'n_presented_trials': len(trial_ids),
            'invalid_responses': sum(r['error'] is not None for r in session.responses),
            'missing_targets': sorted(set(missing)),
            'none_rmse': float(np.sqrt(np.mean((np.asarray(none_predictions) -
                                              np.asarray(none_targets)) ** 2)))
            if complete and none_targets else float('nan'),
            'catch_responses': [r for sid, r in records.items() if sid not in target_ids],
            'responses': session.responses,
            'experiment_protocol': self.protocol, 'sequence': self.sequence,
            'provenance': self.provenance, 'weighting': 'equal weight per scored brick or slider',
            'pipeline': 'umi-v2-eml', 'modality_mode': 'vision-text',
            'sampling': 'one response per trial; selection values are binary',
            'postcheck_responses': [r for r in session.responses if r['role'] == 'check'],
            'physical_outcomes': physical,
            'physical_n_values': len(physical),
            'physical_rmse': float(np.sqrt(np.mean([(p['model'] - p['physical_outcome']) ** 2
                                                    for p in physical])))
            if complete and physical and len(physical) == physical_expected else float('nan'),
        })
        return score

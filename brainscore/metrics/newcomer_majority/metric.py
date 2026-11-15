"""Agreement of the model's answer with the most frequent participant choice (exercise)."""
import numpy as np

from brainscore_core.metrics import Metric, Score


class MajorityAgreement(Metric):
    """Mean over trials of the credit the model gave to the participants' most frequent label.

    assembly1: the model's answer, (presentation, choice), values one-hot (a choice) or
    probabilities, with `stimulus_id` and `response_state`.
    assembly2: participant answers, one row per (participant, trial), value = the label,
    with `stimulus_id`.
    Policy: a trial with no valid answer (invalid or missing) gets credit 0 and is counted
    in n_trials. A tie in the participants' answers goes to the label that comes first in
    the model's choice axis.
    """

    def __call__(self, assembly1, assembly2) -> Score:
        labels = list(assembly1['choice'].values)
        answers = pd_series(assembly2)
        credit = []
        for stimulus_id, state, row in zip(assembly1['stimulus_id'].values,
                                           assembly1['response_state'].values, assembly1.values):
            people = answers.get(stimulus_id)
            if people is None:
                raise ValueError(f'no participant answers for {stimulus_id}')
            counts = [people.count(label) for label in labels]
            majority = int(np.argmax(counts))
            credit.append(float(row[majority]) if state == 'valid' else 0.0)
        score = Score(float(np.mean(credit)))
        score.attrs['metric'] = 'majority-agreement'
        score.attrs['n_trials'] = len(credit)
        score.attrs['n_valid'] = int(sum(s == 'valid' for s in assembly1['response_state'].values))
        return score


def pd_series(participant_answers):
    """{stimulus_id: [labels given by participants]}."""
    out = {}
    for stimulus_id, label in zip(participant_answers['stimulus_id'].values, participant_answers.values):
        out.setdefault(stimulus_id, []).append(str(label))
    return out

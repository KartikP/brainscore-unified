"""Stand-ins for a closed loop with acts: an environment that sends given rows, a run of a policy through
``participate`` in an environment session, and an API model as its plugin builds it with a stand-in reply."""
from brainscore import BrainScoreModel

SCREEN_ROW_INPUTS = ('vision:image', 'vision:video', 'instruction', 'observation')


class Rows:
    """An environment that sends ``rows``, one a step, then ends; ``outputs`` keeps what each step got."""

    def __init__(self, rows):
        self.rows, self.outputs = list(rows), []

    def reset(self, **_):
        self._left = iter(self.rows)
        return next(self._left)

    def step(self, outputs):
        self.outputs.append(outputs)
        row = next(self._left, None)
        return ({}, 'terminal') if row is None else (row, None)


def in_session(policy, rows, form='motor:key', inputs=SCREEN_ROW_INPUTS):
    """Each answer of ``policy`` (a mapping of channel to event) to ``rows``, sent through ``participate`` in an
    environment session that requests ``form``."""
    from brainscore_core.streaming_helpers import environment_session
    answers = []
    subject = BrainScoreModel('rows', policy=lambda row: answers.append(policy(row)) or answers[-1],
                              policy_in_channels=inputs, policy_out_channels=(form,))
    subject.participate(environment_session(Rows(rows), [form], action_channel=form))
    return answers


def api_subject(monkeypatch, replies, identifier='claude-sonnet-5-5-bedrock'):
    """An API model as its plugin builds it, with a stand-in reply that answers ``replies`` in order; and the
    prompts it got."""
    import brainscore.models.api_closed.model as api_closed
    prompts, replies = [], iter(replies)
    monkeypatch.setattr(api_closed, 'build_api_reply',
                        lambda *a, **k: lambda prompt: prompts.append(prompt) or next(replies))
    return api_closed.get_model(identifier), prompts

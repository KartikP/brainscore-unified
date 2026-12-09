"""The channels of a task on a screen, the frames since the last turn that a policy shows its model, and the policy
parts of a model that also plays the grid game.

A model plugin and a harness both read these, so they live here: a model plugin imports no harness
(Contract Rules 3.8).
"""
from typing import Callable

import numpy as np

# A task on a screen: the inputs each row sends (the screen, the frames since the last turn in the participant view,
# the briefing, the facts of the turn) and the act forms a subject can act on (Contract Rules 5.15).
SCREEN_INPUTS = ('vision:image', 'vision:video', 'instruction', 'observation')
SCREEN_FORMS = ('motor:key', 'motor:pointer')


def changed_frames(video, times, last, most: int):
    """The frames of ``video`` that differ from the frame before them (the first from ``last``), at most
    ``most`` of them, spread evenly: ``[(time ms, frame)]``."""
    if video is None:
        return []
    changed, before = [], last
    for frame, at in zip(video, times):
        if before is None or frame.shape != before.shape or not np.array_equal(frame, before):
            changed.append((at, frame))
        before = frame
    if len(changed) <= most:
        return changed
    return [changed[round(i * (len(changed) - 1) / (most - 1))] for i in range(most)] if most > 1 else changed[-1:]


def requested_act_form() -> str:
    """The act form (``SCREEN_FORMS``) that the running session requests, read from its requested outputs
    (Contract Rules 5.15), for a policy that writes its acts in one form. Outside a session (``process(row)``) no
    output is requested: the policy refuses with this reason."""
    from brainscore._model import parts
    forms = [channel for channel in parts.serving_now() if channel in SCREEN_FORMS]
    if len(forms) != 1:
        raise ValueError(f'this policy acts on the act form its session requests ({" or ".join(SCREEN_FORMS)}), '
                         f'and the call serves {list(parts.serving_now())}: run it in an environment session '
                         '(environment_session), not by process(row).')
    return forms[0]


def screen_and_grid_parts(screen: Callable, grid: Callable, *, clips: bool = True) -> dict:
    """The policy parts of a model that acts on a screen and plays the grid game, as ``BrainScoreModel`` takes
    them (``policy``, ``policy_in_channels``, ``policy_out_channels``). The one policy is chosen by the session's
    requested output: bare ``motor`` (the grid game: the board is on ``vision:image`` or ``text``) goes to ``grid``
    (``build_api_policy``); ``motor:key`` or ``motor:pointer`` (a task on a screen) goes to ``screen``, which
    reads its form with ``requested_act_form``. ``reset()`` reaches both; ``close()`` is the screen policy's.
    ``clips`` False: the model takes the screen task's last screen only (no ``vision:video``)."""
    from brainscore._model import parts

    def policy(row):
        return (grid if 'motor' in parts.serving_now() else screen)(row)

    def reset():
        screen.reset()
        grid.reset()
    policy.reset, policy.close = reset, screen.close
    return {'policy': policy,
            'policy_in_channels': ('reward', 'text', *(c for c in SCREEN_INPUTS if clips or c != 'vision:video')),
            'policy_out_channels': ('motor', *SCREEN_FORMS)}

"""The channels of a task on a screen, and the frames since the last turn that a policy shows its model.

A model plugin and a harness both read these, so they live here: a model plugin imports no harness
(Contract Rules 3.8).
"""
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

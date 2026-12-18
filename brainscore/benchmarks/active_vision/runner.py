"""Run a policy through the environments without Brain-Score (the core harness).

A *policy* is any object with ``reset()`` (called at the start of every trial; a stateful
model clears its history there) and ``__call__(row) -> outputs`` where ``outputs`` maps output
channels to payloads: ``{'motor': act, 'behavior:probabilities': (100,) array, 'neural:VPA': ...}``.
This is the same row -> outputs shape as a UMI ``BrainScoreModel(policy=...)``, so a policy runs
unchanged here and under ``brainscore.score``.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, List, Optional

from brainscore.benchmarks.active_vision.protocol import TrialRun


def run_episode(policy, environment, recorder: Optional[Callable[[int, Dict[str, Any]], None]] = None) -> TrialRun:
    """One trial. ``recorder(step, outputs)`` sees every output dict (for neural recordings)."""
    if hasattr(policy, "reset"):
        policy.reset()
    result = environment.reset()
    row, reason = result if isinstance(result, tuple) else (result, None)
    step = 0
    while reason is None:
        outputs = policy(row) or {}
        if recorder is not None:
            recorder(step, outputs)
        row, reason = environment.step(outputs)
        step += 1
    return environment.run


def run_trials(policy, environments: Iterable, progress: bool = False) -> List[TrialRun]:
    runs = []
    envs = list(environments)
    for i, env in enumerate(envs):
        runs.append(run_episode(policy, env))
        if progress and (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(envs)} trials")
    return runs

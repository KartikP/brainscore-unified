# ruff: noqa: F401, F601, F841
# Copied unchanged from the analysis code of the paper (README.md)
# (select_one_human_trial_per_trial only).
from __future__ import annotations

from typing import List

from brainscore.benchmarks.active_vision._vendor.vlm.human_scanpath_loaders import HumanTrial


def select_one_human_trial_per_trial(
    human_trials: List[HumanTrial],
    seed: int,
    trial_id: str,
) -> List[HumanTrial]:
    """Draw exactly one (subject, repeat) record for this trial, deterministically.

    Motivation: running every (subject, trial) pair is ~41.6k pairs across the five
    datasets. Because each conditioned run is scored against *its own* conditioning
    human's next fixation, one randomly drawn subject per trial is the same
    estimator with fewer draws — the generalization unit is the image/trial, not
    the observer.

    The draw is seeded from ``(seed, trial_id)`` rather than from a single run-level
    RNG, which buys two properties the experiment needs:

    1. **Different subject per trial.** A run-level RNG advanced once per trial would
       still be reproducible, but seeding per-trial means the draw does not depend on
       trial *ordering* — so `--n_trials`, shard splits and dataset filtering cannot
       change which human a given trial gets.
    2. **Identical draw across experiments.** Behavioral exp 1, exp 2 and exp 3 are
       separate processes, but at the same ``--seed`` they select the same record for
       the same trial, so the three experiments stay paired per trial and can be
       compared trial-by-trial.

    Records are sorted by ``(subject_id, repeat_idx)`` before drawing so the result
    does not depend on the loader's iteration order.

    Contrast with ``--HSP_n_subjects N``, which is a deterministic head-of-list slice
    over alphabetically sorted subject ids and keeps ALL repeat records of each
    selected subject — so ``N=1`` yields the *same* subject on every trial, twice on
    natural_design. This function is what "one random subject per trial" means.
    """
    if not human_trials:
        return []

    ordered = sorted(
        human_trials,
        key=lambda ht: (str(ht.subject_id), int(getattr(ht, "repeat_idx", 0) or 0)),
    )
    # Hash the trial id into the seed. `hash()` is salted per-process for str in
    # Python 3, so it must NOT be used here; zlib.crc32 over the utf-8 bytes is
    # stable across processes and runs, which is what reproducibility requires.
    import random as _random
    import zlib as _zlib

    key = _zlib.crc32(str(trial_id).encode("utf-8")) & 0xFFFFFFFF
    rnd = _random.Random((int(seed) << 32) ^ key)
    return [rnd.choice(ordered)]


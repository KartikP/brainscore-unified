#!/usr/bin/env python
"""Step 3: check the prepared macaque dataset against the paper's.

    python brainscore/benchmarks/active_vision/prepare_neural_data/step3_check_dataset.py --output-root <prepared dataset>

Reads the dataset with the benchmark's own loader (``neural.monkey``) and compares sessions,
trials and units with the ones used in the paper.
"""
import argparse
from pathlib import Path

from brainscore.benchmarks.active_vision.neural.monkey import load_records, neural_rates, trial_and_fixations

PAPER_SESSIONS = ["m06cat246", "m06cat249", "m06cat252", "m06cat255", "m06cat261", "m06cat267", "m06cat270",
                  "m08cat198", "m08cat201", "m08cat213", "m08cat219", "m08cat222", "m08cat228", "m08cat234", "m08cat240"]
PAPER = {"sessions": 15, "trials": 10638, "OFC units": 336, "VPA units": 881}


def summary(root: Path):
    records = load_records(root)
    first = {}
    for r in records:
        first.setdefault(str(r["session"]), r)
    n = {"sessions": len(first), "trials": len(records)}
    for region in ("OFC", "VPA"):
        n[f"{region} units"] = sum(neural_rates(r, region, root)[0].shape[1] for r in first.values())
    for r in first.values():           # one trial per session: scene, cue and fixations load
        trial, fixations = trial_and_fixations(r, root)
        assert Path(trial.cue_image_path).exists() and len(fixations) >= 2
    return n, sorted(first)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output-root", type=Path, required=True)
    a = ap.parse_args(argv)
    n, sessions = summary(a.output_root)
    ok = sessions == PAPER_SESSIONS
    print(f"sessions: {'same as the paper' if ok else 'DIFFERENT from the paper: ' + ', '.join(sessions)}")
    for k, expected in PAPER.items():
        ok &= n[k] == expected
        print(f"{k:10s} {n[k]:6d}   paper {expected:6d}   {'ok' if n[k] == expected else 'DIFFERENT'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
# Written by Aziz Ktari. Edits are marked `# avbench:`.
"""Create a model-independent macaque session/trial selection manifest."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # avbench: the package sits next to this script
from macaque_preprocessing.fixations import clean_fixations  # noqa: E402
from macaque_preprocessing.inventory import build_inventory  # noqa: E402
from macaque_preprocessing.raw import (  # noqa: E402
    load_raw_session,
    selected_trial_indices,
    trial_metadata,
)


def harmonic_mean(left: int, right: int) -> float:
    return 0.0 if left <= 0 or right <= 0 else 2.0 * left * right / (left + right)


def allocate_stratified(
    rows: list[dict], cap: int, *, seed: int, session: str
) -> list[dict]:
    """Deterministically subsample across cue category and recording time."""
    rows = sorted(rows, key=lambda row: (row["source_trial_index"], row["trial_id"]))
    if len(rows) <= cap:
        return rows
    strata: dict[tuple[int, int], list[dict]] = defaultdict(list)
    for chronological_rank, row in enumerate(rows):
        time_bin = min(9, 10 * chronological_rank // len(rows))
        strata[(row["cue_category"], time_bin)].append(row)
    exact = {key: cap * len(values) / len(rows) for key, values in strata.items()}
    quota = {key: int(np.floor(value)) for key, value in exact.items()}
    missing = cap - sum(quota.values())
    for key in sorted(strata, key=lambda k: (-(exact[k] - quota[k]), k))[:missing]:
        quota[key] += 1
    selected = []
    for key in sorted(strata):
        values = strata[key]
        local_seed = seed + sum((index + 1) * ord(char) for index, char in enumerate(f"{session}:{key}"))
        rng = np.random.default_rng(local_seed)
        indices = sorted(int(index) for index in rng.permutation(len(values))[: quota[key]])
        selected.extend(values[index] for index in indices)
    selected.sort(key=lambda row: (row["source_trial_index"], row["trial_id"]))
    if len(selected) != cap:
        raise AssertionError(f"{session}: selected {len(selected)} trials, expected {cap}")
    return selected


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--neurons-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--sessions-per-monkey", nargs=2, type=int, default=(7, 8))
    parser.add_argument("--minimum-trials", type=int, default=500)
    parser.add_argument("--maximum-trials", type=int, default=1000)
    parser.add_argument("--minimum-fixations", type=int, default=2)
    parser.add_argument("--minimum-fixation-seconds", type=float, default=0.080)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.output_root.exists():
        raise FileExistsError(f"Refusing existing output root: {args.output_root}")
    if args.minimum_trials > args.maximum_trials:
        parser.error("--minimum-trials cannot exceed --maximum-trials")

    inventory = build_inventory(
        args.raw_root, ("m06", "m08"), neurons_root=args.neurons_root,
        strict=False,
    )
    candidates = []
    for monkey in ("m06", "m08"):
        for session, regions in sorted(inventory[monkey].items()):
            ofc_units = regions.get("ofc", [])
            vpa_units = regions.get("vpa", [])
            if not ofc_units or not vpa_units:
                continue
            raw = load_raw_session(Path(ofc_units[0].mat_path))
            eligible = []
            for raw_index in selected_trial_indices(raw):
                index = int(raw_index)
                fixations = clean_fixations(
                    raw.search_eye[index],
                    minimum_duration=args.minimum_fixation_seconds,
                    grid_size=10,
                )
                if len(fixations) < args.minimum_fixations:
                    continue
                metadata = trial_metadata(raw, index)
                trial_number = int(metadata["trial_number"])
                eligible.append(
                    {
                        "trial_id": f"{session}_trial{trial_number:04d}",
                        "monkey": monkey,
                        "session": session,
                        "source_trial_index": index,
                        "trial_number": trial_number,
                        "cue_object_id": int(metadata["cue_object_id"]),
                        "cue_category": int(metadata["cue_object_id"]) // 1000,
                        "n_retained_fixations": len(fixations),
                        "fixations": [fixation.to_dict() for fixation in fixations],
                    }
                )
            if len(eligible) < args.minimum_trials:
                continue
            candidates.append(
                {
                    "monkey": monkey,
                    "session": session,
                    "n_ofc_neurons": len(ofc_units),
                    "n_vpa_neurons": len(vpa_units),
                    "neuron_balance_score": harmonic_mean(len(ofc_units), len(vpa_units)),
                    "eligible_trials": eligible,
                }
            )

    chosen = []
    for monkey, count in zip(("m06", "m08"), args.sessions_per_monkey):
        available = [record for record in candidates if record["monkey"] == monkey]
        available.sort(
            key=lambda record: (
                -record["neuron_balance_score"],
                -(record["n_ofc_neurons"] + record["n_vpa_neurons"]),
                record["session"],
            )
        )
        if len(available) < count:
            raise ValueError(f"Only {len(available)} eligible {monkey} sessions; need {count}")
        chosen.extend(available[:count])

    selected_rows = []
    session_rows = []
    for record in sorted(chosen, key=lambda item: (item["monkey"], item["session"])):
        selected = allocate_stratified(
            record["eligible_trials"], args.maximum_trials,
            seed=args.seed, session=record["session"],
        )
        selected_rows.extend(selected)
        session_rows.append(
            {
                "monkey": record["monkey"],
                "session": record["session"],
                "n_ofc_neurons": record["n_ofc_neurons"],
                "n_vpa_neurons": record["n_vpa_neurons"],
                "neuron_balance_score": record["neuron_balance_score"],
                "n_eligible_trials": len(record["eligible_trials"]),
                "n_selected_trials": len(selected),
            }
        )

    args.output_root.mkdir(parents=True)
    with (args.output_root / "selected_trials.jsonl").open("w", encoding="utf-8") as stream:
        for row in selected_rows:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
    with (args.output_root / "selected_sessions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(session_rows[0]))
        writer.writeheader()
        writer.writerows(session_rows)
    manifest = {
        "version": "clean_no_noise_ceiling_selection_v1",
        "selection_uses_neural_responses": False,
        "selection_uses_noise_ceiling": False,
        "session_rule": "7 m06 and 8 m08 sessions ranked by harmonic mean of OFC/VPA neuron counts",
        "trial_rule": "correct visual-search trials with >=2 cleaned fixations; retain all up to 1000, otherwise stratify by cue category and chronological decile",
        "fixation_cleaning": {
            "minimum_duration_seconds": args.minimum_fixation_seconds,
            "drop_initial_center": True,
            "merge_consecutive_same_grid_cell": True,
            "grid_size": 10,
        },
        "seed": args.seed,
        "minimum_trials_per_session": args.minimum_trials,
        "maximum_trials_per_session": args.maximum_trials,
        "sessions": [row["session"] for row in session_rows],
        "n_sessions": len(session_rows),
        "n_trials": len(selected_rows),
        "total_ofc_neurons_across_sessions": sum(row["n_ofc_neurons"] for row in session_rows),
        "total_vpa_neurons_across_sessions": sum(row["n_vpa_neurons"] for row in session_rows),
        "session_summary": session_rows,
    }
    (args.output_root / "selection_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
# Written by Aziz Ktari. Edits are marked `# avbench:`; an unused import was removed.
"""Materialize the frozen no-NC selection into one benchmark/neural dataset."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # avbench: the package sits next to this script
from macaque_preprocessing.fixations import clean_fixations  # noqa: E402
from macaque_preprocessing.inventory import build_inventory  # noqa: E402
from macaque_preprocessing.neural import load_spike_times  # noqa: E402
from macaque_preprocessing.raw import load_raw_session, trial_metadata  # noqa: E402
from macaque_preprocessing.render import (  # noqa: E402
    render_search_scene, render_target_mask, save_cue_assets,
)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def count_intervals(spikes: np.ndarray, onsets: np.ndarray) -> np.ndarray:
    left = np.searchsorted(spikes, onsets[:-1], side="left")
    right = np.searchsorted(spikes, onsets[1:], side="left")
    return (right - left).astype(np.int32)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--selection-root", type=Path, required=True)
    p.add_argument("--raw-root", type=Path, required=True)
    p.add_argument("--neurons-root", type=Path, required=True)
    p.add_argument("--source-config", type=Path, default=None)  # avbench: optional (source code config, not used here)
    p.add_argument("--output-root", type=Path, required=True)
    a = p.parse_args()
    if a.output_root.exists():
        raise FileExistsError(f"Refusing existing output root: {a.output_root}")
    selected = read_jsonl(a.selection_root / "selected_trials.jsonl")
    selection_doc = json.loads((a.selection_root / "selection_manifest.json").read_text())
    sessions = list(selection_doc["sessions"])
    wanted = {str(row["trial_id"]): row for row in selected}
    if len(wanted) != len(selected):
        raise ValueError("Duplicate selected trial IDs")
    if set(sessions) != {str(row["session"]) for row in selected}:
        raise ValueError("Selected session/trial manifests disagree")

    for rel in ("images/scenes", "images/target_masks", "images/cues", "neural_intervals"):
        (a.output_root / rel).mkdir(parents=True, exist_ok=True)
    inventory = build_inventory(a.raw_root, ("m06", "m08"), neurons_root=a.neurons_root, strict=False)
    imageset = a.raw_root / "imageset"
    output_rows = []
    for session in sessions:
        session_rows = sorted(
            (row for row in selected if str(row["session"]) == session),
            key=lambda row: int(row["source_trial_index"]),
        )
        monkey = str(session_rows[0]["monkey"])
        regions = inventory[monkey][session]
        if not regions.get("ofc") or not regions.get("vpa"):
            raise ValueError(f"{session}: both OFC and VPA are required")
        raw = load_raw_session(Path(regions["ofc"][0].mat_path))
        spikes = {
            unit.unit_id: load_spike_times(unit)
            for region in ("ofc", "vpa") for unit in regions[region]
        }
        for frozen in session_rows:
            index = int(frozen["source_trial_index"])
            metadata = trial_metadata(raw, index)
            trial_id = str(frozen["trial_id"])
            expected = f"{session}_trial{int(metadata['trial_number']):04d}"
            if trial_id != expected:
                raise ValueError(f"Trial identity mismatch: {trial_id} != {expected}")
            fixations = clean_fixations(raw.search_eye[index], minimum_duration=.080, grid_size=10)
            current = [fixation.to_dict() for fixation in fixations]
            if len(current) < 2 or current != frozen["fixations"]:
                raise ValueError(f"{trial_id}: frozen fixation cleaning is not reproducible")
            scene, stimuli = render_search_scene(raw.search_stimuli[index], imageset, size=(800, 600))
            scene_path = a.output_root / "images/scenes" / f"{trial_id}.png"
            mask_path = a.output_root / "images/target_masks" / f"{trial_id}.png"
            scene.save(scene_path)
            render_target_mask(float(metadata["chosen_target_x"]), float(metadata["chosen_target_y"]), size=(800, 600)).save(mask_path)
            cue = save_cue_assets(imageset, int(metadata["cue_object_id"]), a.output_root / "images/cues")

            onsets = np.asarray([float(item["onset"]) for item in current], dtype=np.float64)
            if np.any(np.diff(onsets) <= 0):
                raise ValueError(f"{trial_id}: fixation onsets are not strictly increasing")
            durations = np.zeros(len(onsets), dtype=np.float32)
            durations[1:] = np.diff(onsets)
            arrays = {"transition_duration_seconds": durations}
            for region in ("ofc", "vpa"):
                units = regions[region]
                counts = np.zeros((len(onsets), len(units)), dtype=np.int32)
                for col, unit in enumerate(units):
                    counts[1:, col] = count_intervals(spikes[unit.unit_id], onsets)
                rates = np.zeros_like(counts, dtype=np.float32)
                rates[1:] = counts[1:] / durations[1:, None]
                arrays[f"{region}_unit_ids"] = np.asarray([unit.unit_id for unit in units], str)
                arrays[f"{region}_fixation_to_next_count"] = counts
                arrays[f"{region}_fixation_to_next_rate"] = rates
            neural_rel = Path("neural_intervals") / session / f"{trial_id}.npz"
            (a.output_root / neural_rel).parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(a.output_root / neural_rel, **arrays)
            output_rows.append({
                "trial_id": trial_id, "monkey": monkey, "session": session,
                "source_trial_index": index, "trial": metadata,
                "scene_path": f"images/scenes/{trial_id}.png",
                "target_mask_path": f"images/target_masks/{trial_id}.png",
                "cue_patch_path": str(Path(cue["cue_patch"]).relative_to(a.output_root)),
                "cue_display_path": str(Path(cue["cue_display"]).relative_to(a.output_root)),
                "neural_path": neural_rel.as_posix(), "stimuli": stimuli,
                "fixations": current,
                "neural_windows": {"fixation_to_next_rate": {
                    "start": "SearchEye onset of retained fixation i",
                    "end": "SearchEye onset of retained fixation i+1",
                    "interval": "half-open [onset_i,onset_i+1)", "units": "spikes/second",
                    "stored_row": "i+1", "boundary_source": "SearchEye fixation onsets"
                }},
            })

    output_rows.sort(key=lambda row: (sessions.index(str(row["session"])), int(row["source_trial_index"])))
    with (a.output_root / "trials.jsonl").open("w") as stream:
        for row in output_rows:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
    manifests = a.output_root / "manifests"
    manifests.mkdir()
    (manifests / "selected_sessions.json").write_text(json.dumps({
        "version": "clean_no_nc_materialized_v1", "sessions": sessions,
        "selection_uses_noise_ceiling": False, "n_trials": len(output_rows),
        "source_selection_manifest": str((a.selection_root / "selection_manifest.json").resolve()),
    }, indent=2) + "\n")
    if a.source_config is not None:  # avbench: was unconditional
        config = json.loads(a.source_config.read_text())
        config["images_root"] = str(a.output_root.resolve())
        config["splits"]["val"].update({
            "processed_root": str(a.output_root.resolve()),
            "stimuli_root": str((a.output_root / "images/scenes").resolve()),
            "target_reference_root": str((a.output_root / "images/cues/patches").resolve()),
            "target_masks_root": str((a.output_root / "images/target_masks").resolve()),
            "sessions": sessions,
        })
        config["pipeline_manifest"] = str((manifests / "selected_sessions.json").resolve())
        (a.output_root / "benchmark_config.json").write_text(json.dumps(config, indent=2) + "\n")
    counts = Counter(str(row["session"]) for row in output_rows)
    (a.output_root / "dataset.json").write_text(json.dumps({
        "purpose": "clean no-NC matched neural predictivity",
        "trials": len(output_rows), "sessions": sessions,
        "trials_by_session": dict(counts), "neuron_selection": "all recorded neurons",
    }, indent=2) + "\n")
    print(json.dumps({"trials": len(output_rows), "trials_by_session": dict(counts)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

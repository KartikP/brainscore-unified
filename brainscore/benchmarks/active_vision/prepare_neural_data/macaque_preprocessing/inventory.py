# Written by Aziz Ktari. Edits are marked `# avbench:`.
"""Discover neural units from the authoritative OSF cell lists."""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

from .contracts import Unit

MONKEY_DIRS = {"m06": "RM006", "m08": "RM008"}
SESSION_RE = re.compile(r"^(m(?:06|08)cat\d{3})spk")


def _field(parts: list[str], name: str) -> str:
    try:
        return parts[parts.index(name) + 1]
    except (ValueError, IndexError) as exc:
        raise ValueError(f"Malformed cell-list row: missing {name!r}") from exc


def _recording_path(
    dataset_root: Path,
    monkey_root: Path,
    monkey: str,
    unit_id: str,
    neurons_root: Path | None,
) -> Path:
    """Resolve a recording in the OSF tree or separately downloaded Box data."""
    filename = f"{unit_id}.mat"
    candidates: list[Path] = []
    if neurons_root is not None:
        region_dir = MONKEY_DIRS[monkey]
        candidates.extend(
            [
                neurons_root / region_dir / filename,
                neurons_root / region_dir / "neurons" / filename,
                neurons_root / region_dir / "neurons sorted" / filename,
            ]
        )
    candidates.append(monkey_root / "neurons" / filename)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    # Return the preferred expected path to make diagnostics actionable.
    return candidates[0]


def read_region_units(
    dataset_root: Path,
    monkey: str,
    region: str,
    *,
    neurons_root: Path | None = None,
    strict: bool = True,
    missing: list[str] | None = None,
) -> list[Unit]:
    """Read and validate one monkey/region cell list."""
    monkey = monkey.lower()
    region = region.lower()
    if monkey not in MONKEY_DIRS:
        raise ValueError(f"Unknown monkey {monkey!r}; expected one of {sorted(MONKEY_DIRS)}")
    if region not in {"ofc", "vpa"}:
        raise ValueError("Only the requested OFC and VPA regions are supported")

    monkey_root = dataset_root / MONKEY_DIRS[monkey]
    list_path = monkey_root / "cell list" / f"cell list {region}.txt"
    if not list_path.is_file():
        raise FileNotFoundError(list_path)

    units: dict[str, Unit] = {}
    for line_number, raw_line in enumerate(list_path.read_text().splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(":")
        try:
            unit_id = _field(parts, "search")
        except ValueError as exc:
            raise ValueError(f"{list_path}:{line_number}: {exc}") from exc
        match = SESSION_RE.match(unit_id)
        if not match:
            raise ValueError(f"{list_path}:{line_number}: invalid search unit {unit_id!r}")
        mat_path = _recording_path(
            dataset_root, monkey_root, monkey, unit_id, neurons_root
        )
        if not mat_path.is_file():
            if missing is not None:
                missing.append(str(mat_path))
            if strict:
                raise FileNotFoundError(f"Cell list references missing recording: {mat_path}")
            continue
        units[unit_id] = Unit(
            unit_id=unit_id,
            monkey=monkey,
            session=match.group(1),
            region=region,
            mat_path=str(mat_path),
        )
    return sorted(units.values(), key=lambda unit: (unit.session, unit.unit_id))


def build_inventory(
    dataset_root: Path,
    monkeys: tuple[str, ...] = ("m06", "m08"),
    *,
    neurons_root: Path | None = None,
    strict: bool = False,
    missing: list[str] | None = None,
) -> dict[str, dict[str, dict[str, list[Unit]]]]:
    """Return inventory indexed as monkey -> session -> region -> units."""
    grouped: dict[str, dict[str, dict[str, list[Unit]]]] = {}
    for monkey in monkeys:
        by_session: defaultdict[str, defaultdict[str, list[Unit]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for region in ("ofc", "vpa"):
            for unit in read_region_units(
                dataset_root,
                monkey,
                region,
                neurons_root=neurons_root,
                strict=strict,
                missing=missing,
            ):
                by_session[unit.session][region].append(unit)
        grouped[monkey] = {
            session: {region: units for region, units in regions.items()}
            for session, regions in sorted(by_session.items())
        }
    return grouped


def inventory_summary(
    inventory: dict[str, dict[str, dict[str, list[Unit]]]]
) -> dict[str, dict[str, int]]:
    result: dict[str, dict[str, int]] = {}
    for monkey, sessions in inventory.items():
        result[monkey] = {
            "sessions": len(sessions),
            "ofc_units": sum(len(regions.get("ofc", [])) for regions in sessions.values()),
            "vpa_units": sum(len(regions.get("vpa", [])) for regions in sessions.values()),
            "sessions_with_ofc": sum(bool(regions.get("ofc")) for regions in sessions.values()),
            "sessions_with_vpa": sum(bool(regions.get("vpa")) for regions in sessions.values()),
        }
    return result

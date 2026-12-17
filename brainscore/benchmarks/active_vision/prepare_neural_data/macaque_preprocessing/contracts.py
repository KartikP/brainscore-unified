# Written by Aziz Ktari. Edits are marked `# avbench:`.
"""Shared output records used by preprocessing and downstream adapters."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class Unit:
    unit_id: str
    monkey: str
    session: str
    region: str
    mat_path: str


@dataclass(frozen=True)
class Fixation:
    source_indices: tuple[int, ...]
    onset: float
    offset: float
    duration: float
    location_index: int | None
    x_deg: float
    y_deg: float
    object_id: int | None
    role: int | None
    grid_row: int
    grid_col: int

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["source_indices"] = list(self.source_indices)
        return value

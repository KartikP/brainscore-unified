# ruff: noqa: F401, F601, F841
# Copied unchanged from the analysis code of the paper (README.md)
# Local edits (if any) are marked with "# avbench:" comments.
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class TrialRecord:
    task: str
    dataset: str
    trial_id: str
    image_path: str
    trial_query_text: str
    cue_category: Optional[str] = None
    gt_answers: Optional[List[str]] = None
    target_mask_path: Optional[str] = None
    target_reference_image_path: Optional[str] = None
    target_locs_lenient: Optional[List[float]] = None
    fixation_path: Optional[str] = None
    human_image_size_xy: Optional[Tuple[int, int]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RuntimeTrialPayload:
    trial: TrialRecord
    preprocessed_image_size: Tuple[int, int]
    resolved_query_text: str
    aligned_fixations: Optional[List[Tuple[int, int]]] = None
    evaluation_labels: Optional[Dict[str, Any]] = None

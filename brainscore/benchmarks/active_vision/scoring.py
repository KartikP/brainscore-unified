"""Trial correctness, exactly as the source projects score it.

* Visual search, answer protocol (source ``evaluate_visual_search_prediction``): correct iff the
  model answered with a coordinate and the square box of half-side ``ANSWER_RADIUS_DEG`` (2 deg,
  in pixels with the longer-side convention) centred on it contains >= 1 target-mask pixel
  (mask >= 0.5, mask aspect-fit-padded into the served frame). For COCO-Search18 the masks are
  the target bounding boxes.
* Visual search, fixate protocol (source ``reward_calc``): a fixation finds the target when the
  nearest 10x10 cell of the 640x640 frame is a lenient target cell
  (``metrics.grid_alignment``).
* VQA (source ``evaluate_vqa_prediction``): official-style answer normalisation; correct iff the
  normalised answer equals one of the normalised ground-truth answers (AiR-D has a single one).
"""
from __future__ import annotations

import functools
from typing import Optional, Sequence, Tuple

import numpy as np

from brainscore.benchmarks.active_vision._vendor.vlm.targets import load_mask_for_continuous_eval
from brainscore.benchmarks.active_vision._vendor.vlm.vs_eval import _fovea_box_overlap_metrics, evaluate_vqa_prediction
from brainscore.benchmarks.active_vision.geometry import StimulusFrame
from brainscore.benchmarks.active_vision.protocol import ANSWER_RADIUS_DEG

# source dataset names expected by evaluate_vqa_prediction's AiR-D branch
_VLM_DATASET_NAME = {"AiR-D": "AiR_D", "VQA-MHUG": "VQA_MHUG"}


@functools.lru_cache(maxsize=256)
def load_target_mask(mask_path: str, width: int, height: int) -> np.ndarray:
    mask = load_mask_for_continuous_eval(mask_path, (int(width), int(height)))
    if mask is None:
        raise FileNotFoundError(f"target mask not found: {mask_path}")
    return mask


def vs_answer_correct(answer_px: Optional[Tuple[float, float]], mask: np.ndarray,
                      frame: StimulusFrame, radius_deg: float = ANSWER_RADIUS_DEG) -> bool:
    if answer_px is None:
        return False
    x, y = int(answer_px[0]), int(answer_px[1])
    if x < 0 or y < 0 or x >= frame.width or y >= frame.height:
        return False
    ov = _fovea_box_overlap_metrics(mask=mask, center_xy=(x, y),
                                    fovea_radius_px=frame.fovea_radius_px(radius_deg), threshold=0.5)
    return bool(ov["target_hit"])


def vqa_answer_correct(text: Optional[str], gt_answers: Optional[Sequence[str]], dataset: str) -> bool:
    ev = evaluate_vqa_prediction(model_answer=text, gt_answers=list(gt_answers or []),
                                 dataset=_VLM_DATASET_NAME.get(dataset, dataset))
    return bool(ev.get("is_correct")) if ev.get("evaluated") else False

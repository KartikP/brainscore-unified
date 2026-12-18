# ruff: noqa: F401, F601, F841
# The VQA answer normalization is from the VQA evaluation code (https://github.com/GT-Vision-Lab/VQA, BSD 2-Clause,
# Copyright (c) 2014, Aishwarya Agrawal).
# Licence texts: _vendor/THIRD_PARTY_LICENSES.md.
# Copied unchanged from the analysis code of the paper (README.md)
#   run_interactive_vlm_benchmark.py (VQA normalization, VS fovea-box evaluation helpers)
#   analysis/performance_curve_analysis.py (_target_bbox_from_mask, _fovea_box_target_overlap, _grid_cell_hits_bbox)
# Only the function bodies are copied; the TrialLog-based evaluate_visual_search_prediction is
# re-expressed in scoring on top of these helpers.
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

def _compute_fovea_radius_px(
    primate_fovea_radius_dva: float,
    img_w_dva: float,
    img_w_pxl: int,
) -> float:
    if primate_fovea_radius_dva <= 0:
        raise ValueError("primate_fovea_radius_dva must be > 0")
    if img_w_dva <= 0:
        raise ValueError("img_w_dva must be > 0")
    if img_w_pxl <= 0:
        raise ValueError("img_w_pxl must be > 0")
    return (float(primate_fovea_radius_dva) / float(img_w_dva)) * float(img_w_pxl)


_VQA_NUMBER_MAP = {
    "none": "0",
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
}


_VQA_ARTICLES = {"a", "an", "the"}


_VQA_CONTRACTIONS = {
    "aren't": "aren't",
    "can't": "can't",
    "couldn't": "couldn't",
    "couldn't've": "couldn't've",
    "couldnt've": "couldn't've",
    "didn't": "didn't",
    "doesn't": "doesn't",
    "don't": "don't",
    "hadn't": "hadn't",
    "hadnt've": "hadn't've",
    "hadn't've": "hadn't've",
    "hasn't": "hasn't",
    "haven't": "haven't",
    "he'd": "he'd",
    "he'd've": "he'd've",
    "he'dve": "he'd've",
    "he'll": "he'll",
    "he's": "he's",
    "aint": "ain't",
    "arent": "aren't",
    "cant": "can't",
    "couldn'tve": "couldn't've",
    "couldve": "could've",
    "couldnt": "couldn't",
    "didnt": "didn't",
    "doesnt": "doesn't",
    "dont": "don't",
    "hadntve": "hadn't've",
    "hadnt": "hadn't",
    "hasnt": "hasn't",
    "havent": "haven't",
    "hed": "he'd",
    "hed've": "he'd've",
    "hedve": "he'd've",
    "hes": "he's",
    "how'd": "how'd",
    "how'll": "how'll",
    "how's": "how's",
    "i'd": "i'd",
    "i'd've": "i'd've",
    "i'dve": "i'd've",
    "i'll": "i'll",
    "i'm": "i'm",
    "i've": "i've",
    "isn't": "isn't",
    "it'd": "it'd",
    "it'd've": "it'd've",
    "it'dve": "it'd've",
    "it'll": "it'll",
    "it's": "it's",
    "let's": "let's",
    "ma'am": "ma'am",
    "mightn't": "mightn't",
    "mightn't've": "mightn't've",
    "mightnt've": "mightn't've",
    "mightn'tve": "mightn't've",
    "might've": "might've",
    "mustn't": "mustn't",
    "must've": "must've",
    "needn't": "needn't",
    "not've": "not've",
    "o'clock": "o'clock",
    "oughtn't": "oughtn't",
    "ow's'at": "'ow's'at",
    "'ows'at": "'ow's'at",
    "'ow'sat": "'ow's'at",
    "shan't": "shan't",
    "she'd": "she'd",
    "she'd've": "she'd've",
    "she'dve": "she'd've",
    "she'll": "she'll",
    "she's": "she's",
    "should've": "should've",
    "shouldn't": "shouldn't",
    "shouldn't've": "shouldn't've",
    "shouldnt've": "shouldn't've",
    "shouldn'tve": "shouldn't've",
    "somebody'd": "somebody'd",
    "somebodyd've": "somebody'd've",
    "somebody'dve": "somebody'd've",
    "somebody'll": "somebody'll",
    "somebody's": "somebody's",
    "someone'd": "someone'd",
    "someoned've": "someone'd've",
    "someone'dve": "someone'd've",
    "someone'll": "someone'll",
    "someone's": "someone's",
    "something'd": "something'd",
    "somethingd've": "something'd've",
    "something'dve": "something'd've",
    "something'll": "something'll",
    "that's": "that's",
    "there'd": "there'd",
    "there'd've": "there'd've",
    "there'dve": "there'd've",
    "there're": "there're",
    "there's": "there's",
    "they'd": "they'd",
    "they'd've": "they'd've",
    "they'dve": "they'd've",
    "they'll": "they'll",
    "they're": "they're",
    "they've": "they've",
    "to've": "to've",
    "wasn't": "wasn't",
    "we'd": "we'd",
    "we'd've": "we'd've",
    "we'dve": "we'd've",
    "we'll": "we'll",
    "we're": "we're",
    "we've": "we've",
    "weren't": "weren't",
    "what'll": "what'll",
    "what're": "what're",
    "what's": "what's",
    "what've": "what've",
    "when's": "when's",
    "where'd": "where'd",
    "where's": "where's",
    "where've": "where've",
    "who'd": "who'd",
    "who'd've": "who'd've",
    "who'dve": "who'd've",
    "who'll": "who'll",
    "who're": "who're",
    "who's": "who's",
    "who've": "who've",
    "why'll": "why'll",
    "why're": "why're",
    "why's": "why's",
    "won't": "won't",
    "would've": "would've",
    "wouldn't": "wouldn't",
    "wouldn't've": "wouldn't've",
    "wouldnt've": "wouldn't've",
    "wouldn'tve": "wouldn't've",
    "y'all": "y'all",
    "y'all'd": "y'all'd",
    "yall'd've": "y'all'd've",
    "y'alld've": "y'all'd've",
    "y'all'dve": "y'all'd've",
    "y'all'll": "y'all'll",
    "y'all'll've": "y'all'll've",
    "yallll've": "y'all'll've",
    "y'allll've": "y'all'll've",
    "you'd": "you'd",
    "you'd've": "you'd've",
    "youd've": "you'd've",
    "you'll": "you'll",
    "you're": "you're",
    "you've": "you've",
    "hes": "he's",
    "im": "i'm",
    "isnt": "isn't",
    "itd": "it'd",
    "itll": "it'll",
    "lets": "let's",
    "mightnt": "mightn't",
    "mustnt": "mustn't",
    "shant": "shan't",
    "shed": "she'd",
    "shell": "she'll",
    "shes": "she's",
    "shouldve": "should've",
    "shouldnt": "shouldn't",
    "somebodyd": "somebody'd",
    "somebodyd've": "somebody'd've",
    "somebodyll": "somebody'll",
    "somebodys": "somebody's",
    "someone'd": "someone'd",
    "someone'd've": "someone'd've",
    "someonell": "someone'll",
    "someones": "someone's",
    "somethingd": "something'd",
    "somethingd've": "something'd've",
    "somethingll": "something'll",
    "thats": "that's",
    "thered": "there'd",
    "therere": "there're",
    "theres": "there's",
    "theyd": "they'd",
    "theyll": "they'll",
    "theyre": "they're",
    "theyve": "they've",
    "wasnt": "wasn't",
    "we'd": "we'd",
    "wed've": "we'd've",
    "weve": "we've",
    "werent": "weren't",
    "whatll": "what'll",
    "whatre": "what're",
    "whats": "what's",
    "whatve": "what've",
    "whens": "when's",
    "whered": "where'd",
    "wheres": "where's",
    "whereve": "where've",
    "whod": "who'd",
    "whod've": "who'd've",
    "wholl": "who'll",
    "whos": "who's",
    "whove": "who've",
    "whyll": "why'll",
    "whyre": "why're",
    "whys": "why's",
    "wont": "won't",
    "wouldve": "would've",
    "wouldnt": "wouldn't",
    "yall": "y'all",
    "yall'll": "y'all'll",
    "yall'd've": "y'all'd've",
    "you'd": "you'd",
    "youd've": "you'd've",
    "youll": "you'll",
    "youre": "you're",
    "youve": "you've",
}


_VQA_PERIOD_STRIP = re.compile(r"(?!<=\d)(\.)(?!\d)")


_VQA_COMMA_STRIP = re.compile(r"(\d)(,)(\d)")


_VQA_PUNCT = [
    ";",
    r"/",
    "[",
    "]",
    '"',
    "{",
    "}",
    "(",
    ")",
    "=",
    "+",
    "\\",
    "_",
    "-",
    ">",
    "<",
    "@",
    "`",
    ",",
    "?",
    "!",
]


def _vqa_process_punctuation(in_text: str) -> str:
    out_text = in_text
    for p in _VQA_PUNCT:
        if (p + " " in in_text) or (" " + p in in_text) or (_VQA_COMMA_STRIP.search(in_text) is not None):
            out_text = out_text.replace(p, "")
        else:
            out_text = out_text.replace(p, " ")
    out_text = _VQA_PERIOD_STRIP.sub("", out_text)
    return out_text


def _vqa_process_digit_article(in_text: str) -> str:
    out_words: List[str] = []
    for word in in_text.lower().split():
        word = _VQA_NUMBER_MAP.get(word, word)
        if word in _VQA_ARTICLES:
            continue
        out_words.append(_VQA_CONTRACTIONS.get(word, word))
    return " ".join(out_words)


def _normalize_answer_text(text: str) -> str:
    # Official-style VQA normalization: punctuation processing first, then
    # number/article/contraction normalization.
    t = str(text).replace("\n", " ").replace("\t", " ").strip()
    t = _vqa_process_punctuation(t)
    t = _vqa_process_digit_article(t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def evaluate_vqa_prediction(
    model_answer: Optional[str],
    gt_answers: Optional[List[str]],
    dataset: Optional[str] = None,
) -> Dict[str, Any]:
    if not gt_answers:
        return {
            "task": "VQA",
            "evaluated": False,
            "is_correct": None,
            "reason": "missing_gt_answers",
        }

    pred_raw = "" if model_answer is None else str(model_answer)
    pred_norm = _normalize_answer_text(pred_raw)
    gt_norm = [_normalize_answer_text(a) for a in gt_answers if str(a).strip()]

    if not gt_norm:
        return {
            "task": "VQA",
            "evaluated": False,
            "is_correct": None,
            "reason": "empty_gt_answers_after_normalization",
        }

    exact_match = pred_norm in set(gt_norm)
    agreement = sum(1 for a in gt_norm if a == pred_norm)
    if str(dataset) == "AiR_D":
        # AiR_D (GQA-style) provides a single canonical answer per item.
        primary_score = 1.0 if exact_match else 0.0
        vqa2_score = None
        scoring_mode = "exact_match_single_gt"
    else:
        primary_score = min(1.0, agreement / 3.0)
        vqa2_score = float(primary_score)
        scoring_mode = "vqa2_consensus"

    return {
        "task": "VQA",
        "dataset": dataset,
        "scoring_mode": scoring_mode,
        "evaluated": True,
        "is_correct": bool(exact_match),
        "exact_match": bool(exact_match),
        "vqa2_correct_count": int(agreement),
        "vqa2_score": vqa2_score,
        # Backward-compatible key; in AiR_D this equals exact-match score.
        "vqa_soft_score": float(primary_score),
        "primary_score": float(primary_score),
        "model_answer": pred_raw,
        "model_answer_normalized": pred_norm,
        "gt_answers": gt_answers,
        "gt_answers_normalized": gt_norm,
    }


def _clamped_center_radius_box_xyxy(
    center_xy: Tuple[int, int],
    radius_px: float,
    image_size: Tuple[int, int],
) -> List[int]:
    w, h = int(image_size[0]), int(image_size[1])
    cx, cy = int(center_xy[0]), int(center_xy[1])
    r = float(radius_px)

    x0 = int(np.floor(float(cx) - r))
    y0 = int(np.floor(float(cy) - r))
    x1 = int(np.ceil(float(cx) + r))
    y1 = int(np.ceil(float(cy) + r))

    x0c = max(0, min(w, x0))
    y0c = max(0, min(h, y0))
    x1c = max(0, min(w, x1))
    y1c = max(0, min(h, y1))
    return [int(x0c), int(y0c), int(x1c), int(y1c)]


def _mask_extent_bbox_xyxy(mask: np.ndarray, threshold: float = 0.5) -> Optional[List[int]]:
    ys, xs = np.where(mask >= float(threshold))
    if ys.size == 0 or xs.size == 0:
        return None

    # Return half-open bbox [x0, y0, x1, y1] aligned with PIL rectangle conventions.
    x0 = int(xs.min())
    y0 = int(ys.min())
    x1 = int(xs.max()) + 1
    y1 = int(ys.max()) + 1
    return [x0, y0, x1, y1]


def _fovea_box_overlap_metrics(
    mask: np.ndarray,
    center_xy: Tuple[int, int],
    fovea_radius_px: float,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    h, w = int(mask.shape[0]), int(mask.shape[1])
    x0c, y0c, x1c, y1c = _clamped_center_radius_box_xyxy(
        center_xy=(int(center_xy[0]), int(center_xy[1])),
        radius_px=float(fovea_radius_px),
        image_size=(int(w), int(h)),
    )

    box_w = max(0, int(x1c - x0c))
    box_h = max(0, int(y1c - y0c))
    box_area = int(box_w * box_h)
    if box_area <= 0:
        return {
            "fovea_box_xyxy": [int(x0c), int(y0c), int(x1c), int(y1c)],
            "fovea_box_area_pixels": int(box_area),
            "overlap_target_pixels": 0,
            "target_hit": False,
        }

    box_region = mask[y0c:y1c, x0c:x1c]
    overlap_target_pixels = int(np.sum(box_region >= float(threshold)))
    return {
        "fovea_box_xyxy": [int(x0c), int(y0c), int(x1c), int(y1c)],
        "fovea_box_area_pixels": int(box_area),
        "overlap_target_pixels": int(overlap_target_pixels),
        "target_hit": bool(overlap_target_pixels > 0),
    }



HIT_CRITERION_BBOX = "bounding_box"
HIT_CRITERION_MASK = "mask"
DEFAULT_HIT_CRITERION = HIT_CRITERION_BBOX


def _target_bbox_from_mask(mask, threshold: float = 0.5):
    """Tight axis-aligned bbox [x0, y0, x1, y1] (half-open) of `mask >= threshold`.

    Returns None if no foreground pixels. Delegates to
    `_mask_extent_bbox_xyxy` so the bbox conventions match the rest of the
    codebase exactly.
    """
    bb = _mask_extent_bbox_xyxy(np.asarray(mask), threshold=float(threshold))
    if bb is None:
        return None
    return int(bb[0]), int(bb[1]), int(bb[2]), int(bb[3])


def _fovea_box_target_overlap(
    mask,
    target_bbox,
    center_xy: Tuple[int, int],
    fovea_radius_px: float,
    criterion: str = DEFAULT_HIT_CRITERION,
) -> bool:
    """Whether the fovea-box around `center_xy` hits the target.

    `criterion`:
      - "bounding_box": fovea-box vs target bbox (≥1 pixel intersection).
      - "mask": ≥1 mask pixel (>=0.5) inside the fovea box.

    Both branches build the fovea-box via the shared
    `_clamped_center_radius_box_xyxy` so the two criteria differ only in the
    target representation, never in the fovea-box geometry.
    """
    if criterion == HIT_CRITERION_MASK:
        ov = _fovea_box_overlap_metrics(
            mask=mask,
            center_xy=(int(center_xy[0]), int(center_xy[1])),
            fovea_radius_px=float(fovea_radius_px),
            threshold=0.5,
        )
        return bool(ov.get("target_hit", False))
    if target_bbox is None:
        return False
    h, w = int(mask.shape[0]), int(mask.shape[1])
    fx0, fy0, fx1, fy1 = _clamped_center_radius_box_xyxy(
        center_xy=(int(center_xy[0]), int(center_xy[1])),
        radius_px=float(fovea_radius_px),
        image_size=(int(w), int(h)),
    )
    if fx1 <= fx0 or fy1 <= fy0:
        return False
    tx0, ty0, tx1, ty1 = target_bbox
    ix0 = max(fx0, tx0)
    iy0 = max(fy0, ty0)
    ix1 = min(fx1, tx1)
    iy1 = min(fy1, ty1)
    return (ix1 > ix0) and (iy1 > iy0)


def _grid_cell_hits_bbox(
    cx: float,
    cy: float,
    img_size: Tuple[int, int],
    grid_size: Tuple[int, int],
    target_bbox: Optional[Tuple[int, int, int, int]],
) -> bool:
    """Return True if the grid cell containing snapped centre (cx, cy) overlaps
    (>=1 pixel) with *target_bbox*.

    When grid snapping is active the model/human 'saw' the entire grid cell,
    not just a fovea-box centred on the cell centre.  Any cell-vs-bbox overlap
    therefore counts as a hit, independent of fovea radius.
    """
    if target_bbox is None:
        return False
    rows, cols = grid_size
    img_w, img_h = img_size
    cell_w = img_w / cols
    cell_h = img_h / rows
    col_idx = min(max(int(cx / cell_w), 0), cols - 1)
    row_idx = min(max(int(cy / cell_h), 0), rows - 1)
    x0 = col_idx * cell_w
    x1 = (col_idx + 1) * cell_w
    y0 = row_idx * cell_h
    y1 = (row_idx + 1) * cell_h
    bx0, by0, bx1, by1 = target_bbox
    return x0 < bx1 and x1 > bx0 and y0 < by1 and y1 > by0


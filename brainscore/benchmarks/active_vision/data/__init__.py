"""The five behavioral datasets as ``protocol.Trial`` lists.

Trials come from the source code's loaders (vendored, ``_vendor/vlm/datasets``) with the
project's configs (``data/configs``; data roots from ``paths``). Each trial gets
its served frame (VS: the dataset size; VQA: the per-trial square of side max(w, h)) and the
display's visual angle (source ``IMG_SIZE_DVA_DEFAULTS_BY_DATASET``).

| dataset        | task | trials | served frame | display (deg) | humans saw          |
|----------------|------|--------|--------------|---------------|---------------------|
| COCO-Search18  | VS   | 612    | 1680 x 1050  | 54 x 35       | category name       |
| NaturalDesign  | VS   | 240    | 1280 x 1024  | 40 x 32       | target image        |
| Waldo          | VS   | 67     | 1280 x 1028  | 40 x 32       | image of Waldo      |
| AiR-D          | VQA  | 1422   | per trial    | 30 x 30       | question            |
| VQA-MHUG       | VQA  | 3986   | per trial    | 26.2 x 11.5   | question            |
"""
from __future__ import annotations

import functools
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from brainscore.benchmarks.active_vision import paths
from brainscore.benchmarks.active_vision.geometry import StimulusFrame
from brainscore.benchmarks.active_vision.protocol import TASK_VQA, TASK_VS, Trial

DATASETS = ("COCO-Search18", "NaturalDesign", "Waldo", "AiR-D", "VQA-MHUG")
VS_DATASETS = ("COCO-Search18", "NaturalDesign", "Waldo")
# COCO ids of the 18 target categories of COCO-Search18.
COCO_SEARCH18_CATEGORY_ID = {
    "bottle": 44, "bowl": 51, "car": 3, "chair": 62, "clock": 85, "cup": 47, "fork": 48, "keyboard": 76,
    "knife": 49, "laptop": 73, "microwave": 78, "mouse": 74, "oven": 79, "potted plant": 64, "sink": 81,
    "stop sign": 13, "toilet": 70, "tv": 72,
}

VQA_DATASETS = ("AiR-D", "VQA-MHUG")

# Degrees of visual angle of each display
DISPLAY_DEG = {"COCO-Search18": (54.0, 35.0), "NaturalDesign": (40.0, 32.0), "Waldo": (40.0, 32.0),
               "VQA-MHUG": (26.2, 11.5), "AiR-D": (30.0, 30.0)}
_VLM = {"COCO-Search18": ("Visual_Search", "coco_search18"), "NaturalDesign": ("Visual_Search", "natural_design"),
        "Waldo": ("Visual_Search", "waldo"), "AiR-D": ("VQA", "AiR_D"), "VQA-MHUG": ("VQA", "VQA_MHUG")}
_HERE = Path(__file__).resolve().parent
_REF = re.compile(r"\$\{([^}]+)\}")


def dataset_config(dataset: str) -> Dict[str, Any]:
    raw = (_HERE / "configs" / f"{dataset}.json").read_text()

    def sub(m):
        key = m.group(1)
        return str(_HERE / "sidecars") if key == "sidecars" else str(paths.get(key))
    return json.loads(_REF.sub(sub, raw))


def trial_canonical_key(task: str, trial: Dict[str, Any]) -> Optional[str]:
    """Verbatim logic of source ``performance_curve_analysis._trial_canonical_key``."""
    from brainscore.benchmarks.active_vision._vendor.vlm import human_scanpath_loaders as hsl
    dataset = str(trial.get("dataset") or "")
    trial_id = str(trial.get("trial_id") or "")
    image_path = str(trial.get("image_path") or "")
    if task == "VQA":
        return trial_id
    if dataset == "coco_search18":
        if image_path:
            return hsl._canonical_coco_image_name(Path(image_path).name)
        return None
    if dataset == "waldo":
        if image_path:
            return Path(image_path).stem
        if ":" in trial_id:
            return trial_id.split(":", 1)[1]
        return trial_id
    if dataset == "natural_design":
        if ":" in trial_id:
            tail = trial_id.split(":", 1)[1]
            try:
                return f"{int(tail):03d}"
            except ValueError:
                return tail
        if image_path:
            stem = Path(image_path).stem
            m = re.search(r"(\d+)$", stem)
            if m:
                return f"{int(m.group(1)):03d}"
        return None
    return None


@functools.lru_cache(maxsize=None)
def _vlm_records(dataset: str):
    from brainscore.benchmarks.active_vision._vendor.vlm.datasets.factory import create_dataset_loader
    task, name = _VLM[dataset]
    loader = create_dataset_loader(task, name, "val", dataset_config(dataset))
    return tuple(loader.load_trials())


def load_trials(dataset: str, n: Optional[int] = None) -> List[Trial]:
    """All trials of ``dataset`` (first ``n`` if given, in the loader's order)."""
    if dataset not in DATASETS:
        raise KeyError(f"unknown dataset {dataset!r}; one of {DATASETS}")
    task_vlm, name = _VLM[dataset]
    cfg = dataset_config(dataset)
    split = cfg["splits"]["val"]
    out: List[Trial] = []
    for rec in _vlm_records(dataset)[: n if n is not None else None]:
        if task_vlm == "VQA":
            size = rec.human_image_size_xy
            if size is None:
                continue
            s = int(max(size))
            served = (s, s)
        else:
            served = tuple(int(v) for v in split["img_size"])
        key = trial_canonical_key(task_vlm, {"dataset": name, "trial_id": rec.trial_id,
                                             "image_path": rec.image_path})
        out.append(Trial(
            dataset=dataset, trial_id=str(rec.trial_id), trial_key=str(key),
            task=TASK_VQA if task_vlm == "VQA" else TASK_VS, image_path=str(rec.image_path),
            frame=StimulusFrame(served[0], served[1], DISPLAY_DEG[dataset]),
            instruction=str(rec.trial_query_text), cue_category=rec.cue_category,
            cue_image_path=rec.target_reference_image_path, target_mask_path=rec.target_mask_path,
            gt_answers=list(rec.gt_answers) if rec.gt_answers is not None else None,
            metadata={**dict(rec.metadata), "original_image_path": str(rec.image_path)}))
    return out


def served_image_path(trial: Trial) -> str:
    """Path of the stimulus exactly as served (aspect-fit + zero-pad, source ``preprocess_full_image``).

    Images already at the served size are used in place; others are written once to
    ``roots.packaged/served/<dataset>/`` (PNG, lossless).
    """
    from PIL import Image
    src = trial.metadata.get("original_image_path", trial.image_path)
    with Image.open(src) as im:
        if im.size == tuple(trial.frame.size) and im.mode == "RGB":
            return src
    digest = hashlib.sha1(f"{src}|{trial.frame.size}".encode()).hexdigest()[:16]
    out = paths.packaged_root() / "served" / trial.dataset / f"{digest}.png"
    if not out.exists():
        from brainscore.benchmarks.active_vision._vendor.vlm.targets import preprocess_pil_image_exact
        out.parent.mkdir(parents=True, exist_ok=True)
        img = preprocess_pil_image_exact(Image.open(src).convert("RGB"), trial.frame.size)
        tmp = out.with_suffix(".tmp.png")
        img.save(tmp)
        tmp.replace(out)
    return str(out)

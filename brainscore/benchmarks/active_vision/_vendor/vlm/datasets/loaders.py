# ruff: noqa: F401, F601, F841
# Copied unchanged from the analysis code of the paper (README.md)
# Local edits (if any) are marked with "# avbench:" comments.
from __future__ import annotations

import csv
import json
import pickle
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from brainscore.benchmarks.active_vision._vendor.vlm.targets import load_mask_and_compute_lenient_target_locs  # avbench:
from .contracts import TrialRecord


COCO_CATEGORY_IDS = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
    23, 24, 25, 27, 28, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44,
    46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64,
    65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84, 85, 86, 87, 88,
    89, 90,
]

COCO_CATEGORY_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag",
    "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana",
    "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza",
    "donut", "cake", "chair", "couch", "potted plant", "bed", "dining table",
    "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock",
    "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
]

COCO_CATEGORY_ID_TO_NAME = {k: v for k, v in zip(COCO_CATEGORY_IDS, COCO_CATEGORY_NAMES)}


# Asymmetry uses reference-target search prompting (same pattern as natural design):
# a target reference image is shown, and the query asks to find that shown object.


@dataclass
class BaseUnifiedDatasetLoader:
    task: str
    dataset: str
    split: str
    config: Dict[str, Any]

    def __post_init__(self) -> None:
        self._trials: List[TrialRecord] = []

    def load_trials(self) -> List[TrialRecord]:
        raise NotImplementedError

    def subsample(self, n_trials: int, seed: int) -> int:
        n_available = len(self._trials)
        n_effective = max(0, min(int(n_trials), n_available))
        rnd = random.Random(seed)
        rnd.shuffle(self._trials)
        self._trials = self._trials[:n_effective]
        return n_effective

    def get_trial(self, i: int) -> TrialRecord:
        return self._trials[i]

    def get_fixations(self, i: int) -> Optional[List[Dict[str, Any]]]:
        trial = self._trials[i]
        if not trial.fixation_path:
            return None
        return _load_fixation_file(self.dataset, trial.fixation_path, trial.trial_id)

    def get_eval_targets(self, i: int) -> Optional[Dict[str, Any]]:
        trial = self._trials[i]
        out: Dict[str, Any] = {}
        if trial.gt_answers is not None:
            out["gt_answers"] = trial.gt_answers
        if trial.target_mask_path is not None:
            out["target_mask_path"] = trial.target_mask_path
        if trial.target_locs_lenient is not None:
            out["target_locs_lenient"] = trial.target_locs_lenient
        return out or None


class VQABaseLoader(BaseUnifiedDatasetLoader):
    def load_trials(self) -> List[TrialRecord]:
        split_cfg = self.config["splits"][self.split]
        questions = json.loads(Path(split_cfg["question_source"]).read_text(encoding="utf-8")).get("questions", [])

        anns_by_qid: Dict[str, List[str]] = {}
        ann_path = split_cfg.get("gt_answers_source")
        if ann_path and Path(ann_path).exists():
            ann_json = json.loads(Path(ann_path).read_text(encoding="utf-8"))
            for ann in ann_json.get("annotations", []):
                qid = str(ann["question_id"])
                anns_by_qid[qid] = [a["answer"] for a in ann.get("answers", [])]

        image_root = Path(self.config["images_root"])
        template = split_cfg.get("image_filename_template", "COCO_{coco_split}_000000{image_id:06d}.jpg")
        coco_split = split_cfg.get("coco_split", "val2014")
        allowed_qids = _load_subset_qids(split_cfg)

        trials: List[TrialRecord] = []
        for item in questions:
            qid = str(item["question_id"])
            if allowed_qids is not None and qid not in allowed_qids:
                continue
            image_id = int(item["image_id"])
            rel_name = template.format(coco_split=coco_split, image_id=image_id)
            image_path = str(image_root / rel_name)
            trials.append(
                TrialRecord(
                    task="VQA",
                    dataset=self.dataset,
                    trial_id=qid,
                    image_path=image_path,
                    trial_query_text=str(item["question"]),
                    gt_answers=anns_by_qid.get(qid),
                    fixation_path=_trial_fixation_path(split_cfg, qid),
                    metadata={"image_id": image_id},
                )
            )

        _attach_per_trial_image_sizes(trials, split_cfg, dataset_label=self.dataset)
        self._trials = trials
        return self._trials


class GQABaseLoader(BaseUnifiedDatasetLoader):
    def load_trials(self) -> List[TrialRecord]:
        split_cfg = self.config["splits"][self.split]
        loaded = json.loads(Path(split_cfg["question_source"]).read_text(encoding="utf-8"))

        # GQA question files are dicts keyed by question id.
        if isinstance(loaded, dict) and "questions" in loaded and isinstance(loaded["questions"], list):
            rows: List[Tuple[str, Dict[str, Any]]] = [
                (str(q.get("question_id")), q) for q in loaded["questions"] if isinstance(q, dict)
            ]
        elif isinstance(loaded, dict):
            rows = [(str(k), v) for k, v in loaded.items() if isinstance(v, dict)]
        else:
            raise ValueError("GQA loader expected a dict-like JSON question source.")

        image_root = Path(self.config["images_root"])
        image_ext = str(split_cfg.get("image_ext", ".jpg"))
        if image_ext and not image_ext.startswith("."):
            image_ext = "." + image_ext

        allowed_qids = _load_subset_qids(split_cfg)

        trials: List[TrialRecord] = []
        for qid, item in rows:
            if not qid or qid == "None":
                continue
            if allowed_qids is not None and qid not in allowed_qids:
                continue

            question_text = str(item.get("question") or "").strip()
            image_id_raw = item.get("imageId", item.get("image_id"))
            if image_id_raw is None:
                continue

            image_id = str(image_id_raw)
            rel_image = image_id if Path(image_id).suffix else f"{image_id}{image_ext}"
            image_path = str((image_root / rel_image).resolve())

            gt_answers = None
            answer = item.get("answer")
            if answer is not None:
                gt_answers = [str(answer)]

            trials.append(
                TrialRecord(
                    task="VQA",
                    dataset=self.dataset,
                    trial_id=qid,
                    image_path=image_path,
                    trial_query_text=question_text,
                    gt_answers=gt_answers,
                    fixation_path=_trial_fixation_path(split_cfg, qid),
                    metadata={"image_id": image_id},
                )
            )

        _attach_per_trial_image_sizes(trials, split_cfg, dataset_label=self.dataset)
        self._trials = trials
        return self._trials


class VisualSearchFileLoader(BaseUnifiedDatasetLoader):
    def load_trials(self) -> List[TrialRecord]:
        split_cfg = self.config["splits"][self.split]
        cue_source = Path(split_cfg["cue_source"])
        rows = _load_table(cue_source)
        image_root = Path(self.config["images_root"])
        mask_root = Path(split_cfg["target_masks_root"]) if split_cfg.get("target_masks_root") else None

        trials: List[TrialRecord] = []
        for i, row in enumerate(rows):
            trial_id = str(row.get("trial_id") or row.get("qid") or row.get("id") or i)
            cue = str(row.get("cue_category") or row.get("category") or row.get("cue") or "object").strip()
            image_rel = row.get("image") or row.get("image_path") or row.get("filename")
            if not image_rel:
                continue
            image_path = str((image_root / str(image_rel)).resolve())

            target_mask_path = None
            if row.get("target_mask"):
                target_mask_path = str((Path(str(row["target_mask"])) if Path(str(row["target_mask"])).is_absolute() else (mask_root or image_root) / str(row["target_mask"])).resolve())
            elif mask_root is not None:
                stem = Path(str(image_rel)).stem
                for ext in [".png", ".jpg", ".jpeg", ".npy"]:
                    candidate = (mask_root / f"{stem}{ext}").resolve()
                    if candidate.exists():
                        target_mask_path = str(candidate)
                        break

            target_locs = _compute_lenient_targets_from_mask(split_cfg, target_mask_path)

            trials.append(
                TrialRecord(
                    task="Visual_Search",
                    dataset=self.dataset,
                    trial_id=trial_id,
                    image_path=image_path,
                    trial_query_text=cue,
                    cue_category=cue,
                    target_mask_path=target_mask_path,
                    target_locs_lenient=target_locs,
                    fixation_path=_trial_fixation_path(split_cfg, trial_id),
                    metadata={"raw_row": row},
                )
            )

        self._trials = trials
        return self._trials


class AsymmetryLoader(BaseUnifiedDatasetLoader):
    def subsample(self, n_trials: int, seed: int) -> int:
        split_cfg = self.config["splits"][self.split]
        n_trials_per_task = split_cfg.get("n_trials_per_task")
        if n_trials_per_task is None:
            return super().subsample(n_trials=n_trials, seed=seed)

        per_task = max(0, int(n_trials_per_task))
        if per_task == 0:
            self._trials = []
            return 0

        rnd = random.Random(seed)
        grouped: Dict[Tuple[str, str], List[TrialRecord]] = {}
        for trial in self._trials:
            category = str(trial.metadata.get("category") or trial.cue_category or "")
            task_name = str(
                trial.metadata.get("asymmetry_task_path")
                or trial.metadata.get("asymmetry_task")
                or trial.metadata.get("unit")
                or ""
            )
            key = (category, task_name)
            grouped.setdefault(key, []).append(trial)

        selected: List[TrialRecord] = []
        for key in sorted(grouped.keys()):
            bucket = grouped[key]
            rnd.shuffle(bucket)
            selected.extend(bucket[: min(per_task, len(bucket))])

        rnd.shuffle(selected)
        self._trials = selected
        return len(self._trials)

    def load_trials(self) -> List[TrialRecord]:
        root = Path(self.config["images_root"])
        split_cfg = self.config["splits"][self.split]
        categories = split_cfg.get("categories") or [p.name for p in root.iterdir() if p.is_dir()]
        task_descriptions = _load_asymmetry_task_descriptions(split_cfg)

        trials: List[TrialRecord] = []
        for category in categories:
            cat_dir = root / category
            if not cat_dir.exists():
                continue

            for stimuli_dir in cat_dir.rglob("stimuli"):
                gt_dir = stimuli_dir.parent / "gt"
                target_dir = stimuli_dir.parent / "target"
                for img_path in sorted(stimuli_dir.glob("*.jpg")):
                    idx = img_path.stem
                    target_mask = None
                    for ext in [".png", ".jpg", ".jpeg", ".JPG", ".npy"]:
                        candidate = gt_dir / f"{idx}{ext}"
                        if candidate.exists():
                            target_mask = str(candidate.resolve())
                            break

                    target_ref = None
                    for ext in [".png", ".jpg", ".jpeg", ".JPG"]:
                        candidate = target_dir / f"{idx}{ext}"
                        if candidate.exists():
                            target_ref = str(candidate.resolve())
                            break

                    rel_parent = str(stimuli_dir.parent.relative_to(root))
                    task_path = rel_parent
                    task_parts = [p for p in Path(task_path).parts if p and p != "."]
                    parent_task = task_parts[0] if task_parts else str(category)
                    subtask = "_".join(task_parts[1:]) if len(task_parts) > 1 else "task"
                    safe_img_id = str(idx).replace(" ", "_")
                    trial_id = f"asymmetry_{parent_task}_{subtask}_{safe_img_id}"
                    query_text = task_descriptions.get(task_path)
                    if query_text is None:
                        desc_path = split_cfg.get("asymmetry_task_descriptions_path")
                        raise ValueError(
                            "Missing asymmetry task description for "
                            f"'{task_path}' in descriptions JSON: {desc_path}"
                        )
                    target_locs = _compute_lenient_targets_from_mask(split_cfg, target_mask)

                    trials.append(
                        TrialRecord(
                            task="Visual_Search",
                            dataset=self.dataset,
                            trial_id=trial_id,
                            image_path=str(img_path.resolve()),
                            trial_query_text=query_text,
                            cue_category=category,
                            target_mask_path=target_mask,
                            target_reference_image_path=target_ref,
                            target_locs_lenient=target_locs,
                            fixation_path=_trial_fixation_path(split_cfg, trial_id),
                            metadata={
                                "category": category,
                                "asymmetry_task": str(stimuli_dir.parent.name),
                                "asymmetry_task_path": task_path,
                                "unit": rel_parent,
                                "gt_category_mask": _optional_category_gt_mask(cat_dir),
                            },
                        )
                    )

        self._trials = trials
        return self._trials


class CocoSearch18Loader(BaseUnifiedDatasetLoader):
    def load_trials(self) -> List[TrialRecord]:
        split_cfg = self.config["splits"][self.split]
        image_root = Path(self.config["images_root"])
        target_masks_root = Path(split_cfg["target_masks_root"])

        cue_categories = _read_h5_vector(split_cfg["cue_categories_h5"])
        image_filenames = _read_h5_vector(split_cfg["search_img_filenames_h5"])
        image_ids = _read_h5_vector(split_cfg["search_img_ids_h5"])

        file_index = _build_image_basename_index(image_root)

        trials: List[TrialRecord] = []
        for idx, raw_name in enumerate(image_filenames):
            image_rel_or_name = _decode_h5_item(raw_name)
            image_path = _resolve_coco_image_path(image_root, image_rel_or_name, file_index)

            raw_cue = cue_categories[idx] if idx < len(cue_categories) else None
            cue_text = _decode_coco_cue(raw_cue)

            mask_path = str((target_masks_root / f"target_mask_idx_{idx}.jpg").resolve())
            target_locs = _compute_lenient_targets_from_mask(split_cfg, mask_path)

            # Use the full relative path as trial_id (e.g. "bottle/000000037367.jpg")
            # to ensure uniqueness across categories. The sequential entry from
            # image_ids.h5 is preserved in metadata. trial_id_to_human_key will
            # strip the category prefix when looking up HSP data.
            trial_id = image_rel_or_name
            trials.append(
                TrialRecord(
                    task="Visual_Search",
                    dataset=self.dataset,
                    trial_id=trial_id,
                    image_path=image_path,
                    trial_query_text=cue_text,
                    cue_category=cue_text,
                    target_mask_path=mask_path,
                    target_locs_lenient=target_locs,
                    fixation_path=_trial_fixation_path(split_cfg, trial_id),
                    metadata={"trial_index": idx, "image_filename": image_rel_or_name},
                )
            )

        self._trials = trials
        return self._trials


class NaturalDesignLoader(BaseUnifiedDatasetLoader):
    def load_trials(self) -> List[TrialRecord]:
        split_cfg = self.config["splits"][self.split]
        stimuli_root = Path(split_cfg["stimuli_root"])
        target_root = Path(split_cfg["target_reference_root"])
        gt_root = Path(split_cfg["target_masks_root"])

        trials: List[TrialRecord] = []
        for stim in sorted(stimuli_root.glob("img*.jpg")):
            num = int(stim.stem.replace("img", ""))
            target_ref = target_root / f"t{num:03d}.jpg"
            target_mask = gt_root / f"gt{num}.jpg"
            if not target_mask.exists():
                continue

            trial_id = f"natural_design:{num:03d}"
            target_locs = _compute_lenient_targets_from_mask(split_cfg, str(target_mask.resolve()))
            trials.append(
                TrialRecord(
                    task="Visual_Search",
                    dataset=self.dataset,
                    trial_id=trial_id,
                    image_path=str(stim.resolve()),
                    trial_query_text="Find the object shown in the reference target image.",
                    target_mask_path=str(target_mask.resolve()),
                    target_reference_image_path=str(target_ref.resolve()) if target_ref.exists() else None,
                    target_locs_lenient=target_locs,
                    fixation_path=_trial_fixation_path(split_cfg, trial_id),
                    metadata={"index": num},
                )
            )

        self._trials = trials
        return self._trials


class WaldoLoader(BaseUnifiedDatasetLoader):
    def load_trials(self) -> List[TrialRecord]:
        split_cfg = self.config["splits"][self.split]
        stimuli_root = Path(split_cfg["stimuli_root"])
        masks_root = Path(split_cfg["target_masks_root"])
        target_ref = Path(split_cfg["target_reference_image"])

        trials: List[TrialRecord] = []
        for stim in sorted(stimuli_root.glob("cropped_*.jpg")):
            # Waldo naming convention: cropped_A_B.jpg -> gt_A_B.(jpg|JPG|jpeg|png)
            suffix = stim.stem.replace("cropped_", "", 1)
            mask = None
            for ext in [".jpg", ".JPG", ".jpeg", ".png"]:
                candidate = masks_root / f"gt_{suffix}{ext}"
                if candidate.exists():
                    mask = candidate
                    break
            if mask is None:
                continue

            trial_id = f"waldo:{stim.stem}"
            target_locs = _compute_lenient_targets_from_mask(split_cfg, str(mask.resolve()))
            trials.append(
                TrialRecord(
                    task="Visual_Search",
                    dataset=self.dataset,
                    trial_id=trial_id,
                    image_path=str(stim.resolve()),
                    trial_query_text="Find Waldo. You see an image of Waldo first.",
                    target_mask_path=str(mask.resolve()),
                    target_reference_image_path=str(target_ref.resolve()) if target_ref.exists() else None,
                    target_locs_lenient=target_locs,
                    fixation_path=_trial_fixation_path(split_cfg, trial_id),
                    metadata={"filename": stim.name},
                )
            )

        self._trials = trials
        return self._trials


def _attach_per_trial_image_sizes(
    trials: List[TrialRecord],
    split_cfg: Dict[str, Any],
    *,
    dataset_label: str,
) -> None:
    """Populate `trial.human_image_size_xy` for every trial from the
    `per_trial_image_sizes_source` JSON sidecar declared in the split config.

    The sidecar must contain an entry for every benchmarked qid; a missing
    entry is a hard error (the sidecar is built from the benchmarked subset).
    """
    src = split_cfg.get("per_trial_image_sizes_source")
    if not src:
        raise ValueError(
            f"{dataset_label}: split config is missing required "
            "'per_trial_image_sizes_source' (per-trial image-size sidecar JSON)."
        )

    p = Path(str(src))
    if not p.exists():
        raise FileNotFoundError(
            f"{dataset_label}: per_trial_image_sizes_source not found: {p}"
        )

    sizes = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(sizes, dict):
        raise ValueError(
            f"{dataset_label}: per-trial image sizes JSON must be an object {{qid: [w, h]}}; got {type(sizes).__name__}."
        )

    missing: List[str] = []
    for trial in trials:
        entry = sizes.get(str(trial.trial_id))
        if entry is None:
            missing.append(str(trial.trial_id))
            continue
        if not (isinstance(entry, (list, tuple)) and len(entry) == 2):
            raise ValueError(
                f"{dataset_label}: per-trial image size for qid={trial.trial_id} must be [w, h]; got {entry!r}."
            )
        w = int(entry[0])
        h = int(entry[1])
        if w <= 0 or h <= 0:
            raise ValueError(
                f"{dataset_label}: per-trial image size for qid={trial.trial_id} must be positive; got ({w}, {h})."
            )
        trial.human_image_size_xy = (w, h)

    if missing:
        raise RuntimeError(
            f"{dataset_label}: per-trial image-size sidecar {p} is missing {len(missing)} qid(s) "
            f"that the loader produced. First few: {missing[:5]}. "
            "Regenerate via dataset_configs/build_vqa_per_trial_image_sizes.py."
        )


def _optional_category_gt_mask(cat_dir: Path) -> Optional[str]:
    candidate = cat_dir / "gt_mask.npy"
    return str(candidate.resolve()) if candidate.exists() else None


def _load_asymmetry_task_descriptions(split_cfg: Dict[str, Any]) -> Dict[str, str]:
    raw_path = split_cfg.get("asymmetry_task_descriptions_path")
    if not raw_path:
        raise ValueError(
            "Asymmetry split config must define 'asymmetry_task_descriptions_path' pointing to a JSON file "
            "that maps asymmetry task paths to text descriptions."
        )
    p = Path(str(raw_path))
    if not p.exists():
        raise FileNotFoundError(f"Asymmetry task descriptions file not found: {p}")

    loaded = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError("Asymmetry task descriptions JSON must be an object mapping task-path keys to strings.")

    out: Dict[str, str] = {}
    for k, v in loaded.items():
        key = str(k).strip().strip("/")
        if not key:
            continue
        if not isinstance(v, str) or not v.strip():
            raise ValueError(f"Asymmetry description for key '{k}' must be a non-empty string.")
        out[key] = v.strip()
    return out


def _trial_fixation_path(split_cfg: Dict[str, Any], trial_id: str) -> Optional[str]:
    src = split_cfg.get("fixations_source")
    if not src:
        return None
    src_path = Path(src)
    if src_path.is_dir():
        for ext in [".json", ".csv", ".jsonl"]:
            candidate = src_path / f"{trial_id}{ext}"
            if candidate.exists():
                return str(candidate.resolve())
        return None
    return str(src_path.resolve())


def _load_table(path: Path) -> List[Dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if path.suffix.lower() == ".json":
        loaded = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            if "trials" in loaded and isinstance(loaded["trials"], list):
                return loaded["trials"]
            if "data" in loaded and isinstance(loaded["data"], list):
                return loaded["data"]
            return []
        return loaded if isinstance(loaded, list) else []
    if path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))
    raise ValueError(f"Unsupported cue source format: {path}")


def _load_fixation_file(dataset: str, path: str, trial_id: str) -> Optional[List[Dict[str, Any]]]:
    p = Path(path)
    if not p.exists():
        return None

    if p.suffix.lower() == ".jsonl":
        seq: List[Dict[str, Any]] = []
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if str(row.get("trial_id", trial_id)) == trial_id:
                seq.append(_normalize_fixation_row(row))
        return seq

    if p.suffix.lower() == ".json":
        loaded = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            if trial_id in loaded and isinstance(loaded[trial_id], list):
                return [_normalize_fixation_row(r) for r in loaded[trial_id]]
            if "fixations" in loaded and isinstance(loaded["fixations"], list):
                return [_normalize_fixation_row(r) for r in loaded["fixations"]]
        if isinstance(loaded, list):
            return [_normalize_fixation_row(r) for r in loaded]

    if p.suffix.lower() == ".csv":
        out: List[Dict[str, Any]] = []
        with p.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if row.get("trial_id") and str(row["trial_id"]) != trial_id:
                    continue
                out.append(_normalize_fixation_row(row))
        return out

    return None


def _normalize_fixation_row(row: Dict[str, Any]) -> Dict[str, Any]:
    x = row.get("x", row.get("X", row.get("fix_x", row.get("px", 0))))
    y = row.get("y", row.get("Y", row.get("fix_y", row.get("py", 0))))
    t = row.get("t", row.get("time", row.get("timestamp", 0)))
    return {"x": float(x), "y": float(y), "t": float(t)}


def _compute_lenient_targets_from_mask(split_cfg: Dict[str, Any], mask_path: Optional[str]) -> Optional[List[float]]:
    if not mask_path:
        return None
    img_size = split_cfg.get("img_size", (640, 640))
    if not (isinstance(img_size, (list, tuple)) and len(img_size) == 2):
        raise ValueError("split_cfg.img_size must be a 2-item size sequence in (w,h) order")
    img_size_xy = (int(img_size[0]), int(img_size[1]))
    grid_size = split_cfg.get("grid_size", (10, 10))
    if not (isinstance(grid_size, (list, tuple)) and len(grid_size) == 2):
        raise ValueError("split_cfg.grid_size must be a 2-item size sequence in (grid_w,grid_h) order")
    grid_size_xy = (int(grid_size[0]), int(grid_size[1]))
    return load_mask_and_compute_lenient_target_locs(mask_path, img_size_xy=img_size_xy, grid_size_xy=grid_size_xy)


def load_trial_id_subset(split_cfg: Dict[str, Any]) -> Optional[set]:
    """Read ``trial_id_subset_source`` from a split config, or None if absent.

    Pins evaluation to an explicit held-out trial list. Zihan's *.evaltest.json configs
    use this to fix the validation sets that every fine-tuning comparison is computed on
    (AiR-D 213, VQA-MHUG 597, COCO 88, Natural Design 36, Waldo 67). Without it a run
    silently evaluates the FULL split -- 240 Natural Design trials instead of 36 -- and
    the numbers are then not comparable to any other checkpoint.

    The file is a plain JSON list of trial-id strings, or a table with a trial_id /
    id / name column.
    """
    src = split_cfg.get("trial_id_subset_source")
    if not src:
        return None
    p = Path(str(src))
    if not p.exists():
        raise FileNotFoundError(
            f"trial_id_subset_source points at a missing file: {p}. Refusing to fall "
            "back to the full split, which would silently change the evaluation set."
        )
    if p.suffix.lower() == ".json":
        obj = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(obj, list):
            return {str(x) for x in obj} or None
        if isinstance(obj, dict):
            for k in ("trial_ids", "ids", "trials"):
                if k in obj:
                    return {str(x) for x in obj[k]} or None
    rows = _load_table(p)
    out = {str(r[k]) for r in rows for k in ("trial_id", "id", "name") if r.get(k) is not None}
    return out or None


def trial_matches_subset(trial_id: str, subset: set) -> bool:
    """Match a TrialRecord.trial_id against a subset entry.

    Trial ids and the held-out lists are not written the same way: the list stores
    "006" while the loader produces "natural_design:006", and COCO stores
    "bowl/000000123.jpg" against a bare basename. Compare the raw id, the part after
    ':', and the path basename.
    """
    t = str(trial_id)
    cands = {t, t.split(":", 1)[-1], t.rsplit("/", 1)[-1]}
    return bool(cands & subset)


def _load_subset_qids(split_cfg: Dict[str, Any]) -> Optional[set]:
    src = split_cfg.get("qid_subset_source")
    if not src:
        return None

    p = Path(str(src))
    if not p.exists():
        return None

    if p.suffix.lower() in {".json", ".jsonl", ".csv"}:
        rows = _load_table(p)
        out = set()
        for row in rows:
            qid = row.get("question_id") or row.get("qid") or row.get("trial_id")
            if qid is not None:
                out.add(str(qid))
        return out or None

    if p.suffix.lower() in {".pkl", ".pickle"}:
        with p.open("rb") as f:
            obj = pickle.load(f)
        return _qid_set_from_pickle_obj(obj)

    return None


def _qid_set_from_pickle_obj(obj: Any) -> Optional[set]:
    # Supports MHUG answer pickles where question ids are index values.
    try:
        idx = getattr(obj, "index", None)
        if idx is None:
            return None
        if hasattr(idx, "names") and len(getattr(idx, "names", [])) > 1 and "question_id" in idx.names:
            level = idx.names.index("question_id")
            return {str(x) for x in idx.get_level_values(level).tolist()}
        return {str(x) for x in idx.tolist()}
    except Exception:
        return None


def _read_h5_vector(path: str) -> List[Any]:
    try:
        import h5py  # type: ignore
    except Exception as e:
        raise RuntimeError("h5py is required for coco_search18 loader (pip install h5py).") from e

    with h5py.File(path, "r") as f:
        keys = list(f.keys())
        if not keys:
            return []
        return list(f[keys[0]][()])


def _decode_h5_item(x: Any) -> str:
    if isinstance(x, bytes):
        return x.decode("utf-8")
    return str(x)


def _decode_coco_cue(raw: Any) -> str:
    if raw is None:
        return "object"
    if isinstance(raw, bytes):
        decoded = raw.decode("utf-8").strip()
        if decoded:
            return decoded
    if isinstance(raw, (int, float)):
        return COCO_CATEGORY_ID_TO_NAME.get(int(raw), str(int(raw)))

    txt = str(raw).strip()
    if txt.isdigit():
        return COCO_CATEGORY_ID_TO_NAME.get(int(txt), txt)
    return txt or "object"


def _build_image_basename_index(image_root: Path) -> Dict[str, str]:
    index: Dict[str, str] = {}
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        for p in image_root.rglob(ext):
            index.setdefault(p.name, str(p.resolve()))
    return index


def _resolve_coco_image_path(
    image_root: Path, image_rel_or_name: str, basename_index: Dict[str, str]
) -> str:
    rel_candidate = (image_root / image_rel_or_name)
    if rel_candidate.exists():
        return str(rel_candidate.resolve())

    name_only = Path(image_rel_or_name).name
    if name_only in basename_index:
        return basename_index[name_only]

    raise FileNotFoundError(
        f"Could not resolve COCO18 image filename '{image_rel_or_name}' under {image_root}."
    )

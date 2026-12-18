#!/usr/bin/env python
"""Build the COCO-Search18 files the benchmark reads, from public downloads.

Inputs
* a clone of https://github.com/NeuroLIAA/visions (the ViSioNS benchmark): it has the human scanpaths
  of the 612 target-present test trials, one JSON per participant, and the trial list with the target
  boxes (``Results/COCOSearch18_dataset/IRL/Scanpaths.json``);
* the official images, http://vision.cs.stonybrook.edu/~cvlab_download/COCOSearch18-images-TP.zip,
  unzipped (an ``images/`` folder with one subfolder per category).

Output, in ``<root>/VS/coco18_test_dataset/`` (``<root>`` = ``roots.vlm_datasets``):
``images/`` (a link to the unzipped images), ``human_data/``, the three trial-list ``.h5`` files and
the 612 target masks.

    python brainscore/benchmarks/active_vision/prepare_data/prepare_coco_search18.py --visions <clone> --images <unzipped>/images

Port of ``scripts/01_dataset/coco18_test_612_trials.py`` of the source code. The masks are written the
same way (box drawn at 512 x 320, saved as JPEG, resized to 1680 x 1050), so the target cells are the
ones used in the paper.
"""
import argparse
import io
import json
import shutil
from pathlib import Path

import cv2
import h5py
import numpy as np
from PIL import Image

from brainscore.benchmarks.active_vision.data import COCO_SEARCH18_CATEGORY_ID

SIZE = (1680, 1050)


def target_mask(height, width, bbox):
    """The box (row_min, col_min, row_max, col_max) at the trial list's size -> mask at 1680 x 1050."""
    m = np.zeros((height, width), np.uint8)
    r0, c0, r1, c1 = bbox
    m[r0:r1, c0:c1] = 255
    buf = io.BytesIO()
    Image.fromarray(m).save(buf, format="JPEG")
    small = cv2.imdecode(np.frombuffer(buf.getvalue(), np.uint8), cv2.IMREAD_UNCHANGED)
    return cv2.resize(small, SIZE, interpolation=cv2.INTER_LINEAR)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--visions", type=Path, required=True, help="clone of NeuroLIAA/visions")
    ap.add_argument("--images", type=Path, required=True, help="the unzipped images/ folder")
    ap.add_argument("--root", type=Path, default=None, help="default: roots.vlm_datasets of your paths file")
    a = ap.parse_args(argv)
    if a.root is None:
        from brainscore.benchmarks.active_vision.paths import vlm_datasets_root
        a.root = vlm_datasets_root()
    out = a.root / "VS" / "coco18_test_dataset"
    lists, masks, human = (out / d for d in ("COCO_Search_18_612_Trials", "coco_search_18_612_trials_target_masks_imgs",
                                             "human_data"))
    trials = json.loads((a.visions / "Results/COCOSearch18_dataset/IRL/Scanpaths.json").read_text())
    # ViSioNS gives an image searched for a second target a key starting with 1; COCO names start with 0.
    names = [f"{v['target_object']}/0{k[1:]}" for k, v in trials.items()]
    missing = [n for n in names if not (a.images / n).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(names)} images not found under {a.images}, e.g. {missing[:3]}")
    for d in (lists, masks):
        d.mkdir(parents=True, exist_ok=True)

    arrays = {"cue_categories": np.array([COCO_SEARCH18_CATEGORY_ID[v["target_object"]] for v in trials.values()]),
              "search_img_ids": np.arange(len(trials)), "search_img_filenames": np.array(names, dtype=object)}
    for key, values in arrays.items():
        with h5py.File(lists / f"coco_search_18_612_trials_{key}.h5", "w") as f:
            f.create_dataset("dataset", data=values, **({"dtype": h5py.string_dtype()} if key.endswith("filenames") else {}))
    for i, v in enumerate(trials.values()):
        cv2.imwrite(str(masks / f"target_mask_idx_{i}.jpg"), target_mask(v["image_height"], v["image_width"], v["target_bbox"]))

    src = a.visions / "Datasets" / "COCOSearch18"
    (human / "human_scanpaths").mkdir(parents=True, exist_ok=True)
    shutil.copy2(src / "trials_properties.json", human)
    subjects = sorted((src / "human_scanpaths").glob("*.json"))
    for p in subjects:
        shutil.copy2(p, human / "human_scanpaths")
    if not (out / "images").exists():
        (out / "images").symlink_to(a.images.resolve())
    print(f"{len(trials)} trials, {len(subjects)} participants -> {out}")


if __name__ == "__main__":
    main()

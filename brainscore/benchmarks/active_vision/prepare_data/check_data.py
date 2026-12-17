#!/usr/bin/env python
"""Check that the five behavioural datasets are in place (README.md, "Data").

Lists every expected file or folder under ``roots.vlm_datasets``, then loads each dataset and compares
the number of trials and of participants with the expected ones.

    python brainscore/benchmarks/active_vision/prepare_data/check_data.py [--dataset Waldo]
"""
import argparse
from pathlib import Path

from brainscore.benchmarks.active_vision.data import DATASETS

COCO, ND, WALDO = "VS/coco18_test_dataset", "VS/natural_desgin", "VS/waldo"   # (sic) natural_desgin
AIR, MHUG = "VQA/AiR_D", "VQA/VQA_MHUG"
FILES = {
    "COCO-Search18": [f"{COCO}/images", f"{COCO}/human_data/human_scanpaths", f"{COCO}/human_data/trials_properties.json",
                      f"{COCO}/COCO_Search_18_612_Trials", f"{COCO}/coco_search_18_612_trials_target_masks_imgs"],
    "NaturalDesign": [f"{ND}/stimuli/stimuli", f"{ND}/targets/target", f"{ND}/gt_target_masks/gt",
                      f"{ND}/psy/naturaldesign_seq.mat", f"{ND}/psy/ProcessScanpath_naturaldesign"],
    "Waldo": [f"{WALDO}/stimuli", f"{WALDO}/target/waldo.JPG", f"{WALDO}/gt", f"{WALDO}/psy/waldo_seq.mat",
              f"{WALDO}/psy/waldo.mat", f"{WALDO}/psy/ProcessScanpath_waldo"],
    "AiR-D": [f"{AIR}/AiR-D/images", f"{AIR}/GQA/val_balanced_questions.json", f"{AIR}/air-fixations/fix",
              f"{AIR}/air-fixations/consolidated_answers.json"],
    "VQA-MHUG": [f"{MHUG}/mhug/vqa-mhug_gaze.pickle", f"{MHUG}/mhug/vqa-mhug_answers.pickle",
                 f"{MHUG}/mhug/vqa-mhug_bboxes.pickle", f"{MHUG}/VQA_v2/VQA_Input_Imgs/val2014",
                 f"{MHUG}/VQA_v2/VQA_Input_Qs/v2_OpenEnded_mscoco_val2014_questions.json",
                 f"{MHUG}/VQA_v2/VQA_Annotations/v2_mscoco_val2014_annotations.json"],
}
EXPECTED = {"COCO-Search18": (612, 10), "NaturalDesign": (240, 16), "Waldo": (67, 17), "AiR-D": (1422, 20),
            "VQA-MHUG": (3986, 49)}   # trials, participants


def check(dataset: str, root: Path) -> bool:
    missing = [f for f in FILES[dataset] if not (root / f).exists()]
    if missing:
        print(f"{dataset}: MISSING\n" + "\n".join(f"    {root / f}" for f in missing))
        return False
    from brainscore.benchmarks.active_vision.data import load_trials
    from brainscore.benchmarks.active_vision.humans import load_humans
    trials = load_trials(dataset)
    absent = [t.image_path for t in trials if not Path(t.image_path).exists()]
    n = (len(trials), len({str(h.subject_id) for h in load_humans(dataset)}))
    ok = n == EXPECTED[dataset] and not absent
    print(f"{dataset}: {'ok' if ok else 'PROBLEM'} - {n[0]} trials, {n[1]} participants (expected "
          f"{EXPECTED[dataset][0]}, {EXPECTED[dataset][1]})" + (f"; {len(absent)} images missing, e.g. {absent[0]}" if absent else ""))
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=DATASETS, default=None)
    a = ap.parse_args(argv)
    from brainscore.benchmarks.active_vision.paths import vlm_datasets_root
    results = [check(d, Path(vlm_datasets_root())) for d in ([a.dataset] if a.dataset else DATASETS)]
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())

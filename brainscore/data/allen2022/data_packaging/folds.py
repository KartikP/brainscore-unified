"""Write ``folds.csv`` of the data plugin: the 5 folds of each shared-image form and the scene group of each of the
1,000 shared images. The file is committed, so no user needs these sources; run this script only to make it again.

    python -m brainscore.data.allen2022.data_packaging.folds --coco DIR --stim-info FILE [--out FILE]

Sources:
- ``--coco``: the folder with ``instances_train2017.json`` and ``instances_val2017.json``, the COCO 2017 instance
  annotations (``annotations_trainval2017.zip`` from https://cocodataset.org, 253 MB; sha1
  8551ee4bb5860311e79dace7e79cb91e432e78b3). The NSD images are cropped COCO images.
- ``--stim-info``: ``nsd_stim_info_merged.csv`` of the NSD store (``nsddata/experiments/nsd/``): ``nsdId``
  (0-indexed, as ``stimulus_id``), ``cocoId``, ``shared1000``.
- The registered split: the hosted stimulus sets of the brainscore_vision Allen2022 benchmarks.

Folds, per form (515 and 1,000 images): fold 1 is the score images of the registered split (``split`` ``test``); the
fit images, in stimulus-set order, are permuted by ``numpy.random.default_rng(1000)`` and cut into folds 2 to 5 of
the same size as fold 1.

Scene groups: per shared image, 12 values, one per COCO supercategory: 1 when the annotations of its COCO image name
at least one object of that supercategory, else 0. K-means (scikit-learn) with 5 centres, 10 starts and
``random_state=0`` on these vectors; the group is the number of the centre + 1. The annotations are those of the
whole COCO image, also of objects outside the NSD crop. The script stops when a group holds less than a tenth of
the images.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from brainscore.data.allen2022.data import FOLDS, STIMULUS_SETS, hosted_table, stimulus_id

GROUPS = 5
FOLD_SEED = 1000
# One instance annotation of the COCO 2017 files, in the order of their keys (checked against the count below).
ANNOTATION = re.compile(rb'"area": *[0-9.e+-]+, *"iscrowd": *[0-9], *"image_id": *([0-9]+), *"bbox": *\[[^\]]*\], '
                        rb'*"category_id": *([0-9]+)')


def folds(test: np.ndarray) -> np.ndarray:
    """Fold 1 for the score images, folds 2 to 5 a fixed cut of the fit images (module docstring)."""
    fold = np.ones(len(test), dtype=int)
    fit = np.random.default_rng(FOLD_SEED).permutation(np.flatnonzero(~test))
    size = int(test.sum())
    if len(fit) != (GROUPS - 1) * size:
        raise ValueError(f'{len(fit)} fit images are not {GROUPS - 1} folds of {size}.')
    for index in range(GROUPS - 1):
        fold[fit[index * size:(index + 1) * size]] = index + 2
    return fold


def supercategories(coco: Path, coco_ids) -> pd.DataFrame:
    """Images x supercategories: 1 when an annotation of the image names an object of that supercategory."""
    wanted, pairs, categories = set(coco_ids), set(), None
    for split in ('train2017', 'val2017'):
        text = (coco / f'instances_{split}.json').read_bytes()
        found = 0
        for match in ANNOTATION.finditer(text):
            found += 1
            if int(match.group(1)) in wanted:
                pairs.add((int(match.group(1)), int(match.group(2))))
        if found != text.count(b'"category_id"'):
            raise ValueError(f'instances_{split}.json: {found} annotations read of {text.count(b"category_id")}; '
                             'the file is not a COCO 2017 annotation file.')
        if categories is None:
            categories = json.loads(b'{' + text[text.rfind(b'"categories"'):].rstrip().rstrip(b'}') + b'}')['categories']
        del text
    supercategory = {category['id']: category['supercategory'] for category in categories}
    table = pd.DataFrame(0, index=list(coco_ids), columns=sorted(set(supercategory.values())))
    for image, category in pairs:
        table.loc[image, supercategory[category]] = 1
    return table


def main(argv=None) -> int:
    from sklearn.cluster import KMeans
    parser = argparse.ArgumentParser()
    parser.add_argument('--coco', type=Path, required=True)
    parser.add_argument('--stim-info', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=FOLDS)
    args = parser.parse_args(argv)
    info = pd.read_csv(args.stim_info)
    shared = info[info['shared1000']].sort_values('nsdId')
    table = pd.DataFrame({'stimulus_id': [stimulus_id(i) for i in shared['nsdId']], 'coco_id': shared['cocoId'].values})
    labels = supercategories(args.coco, table['coco_id'])
    if (labels.sum(axis=1) == 0).any():
        raise ValueError(f'{int((labels.sum(axis=1) == 0).sum())} shared images have no COCO annotation.')
    table['scene_group'] = KMeans(GROUPS, n_init=10, random_state=0).fit(labels.values).labels_ + 1
    sizes = np.bincount(table['scene_group'], minlength=GROUPS + 1)[1:]
    if sizes.min() < len(table) / 10:
        raise ValueError(f'the scene groups hold {sizes.tolist()} images: a group of less than a tenth is not usable.')
    for n_images in STIMULUS_SETS:
        hosted = hosted_table(n_images)
        fold = pd.Series(folds(hosted['split'].values == 'test'), index=hosted['stimulus_id'])
        table[f'fold_{n_images}'] = table['stimulus_id'].map(fold).astype('Int64')
        if table[f'fold_{n_images}'].notna().sum() != n_images:
            raise ValueError(f'the hosted set of {n_images} images has an image that is not a shared image.')
    table.to_csv(args.out, index=False)
    for group in range(1, GROUPS + 1):
        mean = labels.values[table['scene_group'].values == group].mean(axis=0)
        print(f'group {group}: {sizes[group - 1]} images (515 form: '
              f'{int(((table["scene_group"] == group) & table["fold_515"].notna()).sum())}); most present: '
              + ', '.join(f'{labels.columns[i]} {mean[i]:.2f}' for i in np.argsort(-mean)[:4]))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

# ruff: noqa: F401, F601, F841
# Copied unchanged from the analysis code of the paper (README.md)
# Local edits (if any) are marked with "# avbench:" comments.
from __future__ import annotations

from typing import Dict, Tuple, Type

from .loaders import (
    AsymmetryLoader,
    BaseUnifiedDatasetLoader,
    CocoSearch18Loader,
    GQABaseLoader,
    NaturalDesignLoader,
    VQABaseLoader,
    VisualSearchFileLoader,
    WaldoLoader,
)


LOADER_FACTORY: Dict[Tuple[str, str], Type[BaseUnifiedDatasetLoader]] = {
    ("VQA", "VQA_MHUG"): VQABaseLoader,
    ("VQA", "AiR_D"): GQABaseLoader,
    ("Visual_Search", "coco_search18"): CocoSearch18Loader,
    ("Visual_Search", "waldo"): WaldoLoader,
    ("Visual_Search", "natural_design"): NaturalDesignLoader,
    ("Visual_Search", "asymmetry"): AsymmetryLoader,
}


def create_dataset_loader(task: str, dataset: str, split: str, config: dict) -> BaseUnifiedDatasetLoader:
    key = (task, dataset)
    if key not in LOADER_FACTORY:
        raise NotImplementedError(
            f"No dataset loader implemented for task={task}, dataset={dataset}. "
            "Supported datasets can be expanded by adding adapters to datasets/loaders.py."
        )
    return LOADER_FACTORY[key](task=task, dataset=dataset, split=split, config=config)

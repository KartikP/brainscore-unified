"""Data and repository locations, read from one YAML file (no hardcoded paths in code).

The file is chosen by the first match of:
  1. ``$AVBENCH_PATHS`` (a path to a YAML file)
  2. ``configs/paths_local.yaml`` (gitignored; for a new machine)
  3. ``configs/paths_server.yaml`` (the original server)
  4. none: the Brain-Score data home, ``$BRAINSCORE_DATA_HOME/active_vision`` (default
     ``~/brainscore-data/active_vision``), with ``datasets/``, ``macaque/`` and ``cache/``

Values may reference other values as ``${roots.vlm_datasets}`` or ``${repo}``.
"""
from __future__ import annotations

import functools
import os
import re
from pathlib import Path
from typing import Any, Dict, Optional

REPO = Path(__file__).resolve().parents[1]
_REF = re.compile(r"\$\{([^}]+)\}")


def _config_file() -> Optional[Path]:
    env = os.environ.get("AVBENCH_PATHS")
    if env:
        return Path(env)
    for name in ("paths_local.yaml", "paths_server.yaml"):
        p = REPO / "configs" / name
        if p.exists():
            return p
    return None


def _data_home_config() -> Dict[str, Any]:
    home = Path(os.environ.get("BRAINSCORE_DATA_HOME") or "~/brainscore-data").expanduser() / "active_vision"
    return {"roots": {"vlm_datasets": str(home / "datasets"), "packaged": str(home / "cache"),
                      "macaque_processed": str(home / "macaque")}}


def _lookup(cfg: Dict[str, Any], dotted: str) -> Any:
    if dotted == "repo":
        return str(REPO)
    node: Any = cfg
    for part in dotted.split("."):
        node = node[part]
    return node


def _resolve(value: Any, cfg: Dict[str, Any], depth: int = 0) -> Any:
    if isinstance(value, str):
        if depth > 10:
            raise ValueError(f"Circular reference in paths config: {value}")
        return _REF.sub(lambda m: str(_resolve(_lookup(cfg, m.group(1)), cfg, depth + 1)), value)
    if isinstance(value, dict):
        return {k: _resolve(v, cfg, depth) for k, v in value.items()}
    return value


@functools.lru_cache(maxsize=None)
def config() -> Dict[str, Any]:
    path = _config_file()
    if path is None:
        return _data_home_config()
    import yaml
    raw = yaml.safe_load(path.read_text()) or {}
    return _resolve(raw, raw)


def get(dotted: str) -> Path:
    """``get('roots.vlm_datasets')`` -> Path."""
    return Path(_lookup(config(), dotted))


def vlm_datasets_root() -> Path:
    return get("roots.vlm_datasets")


def packaged_root() -> Path:
    return get("roots.packaged")

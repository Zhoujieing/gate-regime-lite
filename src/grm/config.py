"""Configuration and path helpers."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Optional


def project_root() -> Path:
    """Return the gate_regime_lite project root."""
    return Path(__file__).resolve().parents[2]


def work_root(cfg: Optional[Dict[str, Any]] = None, override: Optional[str] = None) -> Path:
    """Return the data/results root for an experiment.

    The source tree stays in the project root; only ``data/`` and ``results/``
    move under ``workdir``.  This keeps the main run and side experiments from
    overwriting each other.
    """
    raw = override or (cfg or {}).get("workdir")
    if not raw:
        return project_root()
    p = Path(raw)
    if not p.is_absolute():
        p = project_root() / p
    return p


def load_cfg(path: Optional[str] = None) -> Dict[str, Any]:
    """Load a JSON config.

    Relative paths are resolved against the project root, not the current
    working directory, so every script can be launched from anywhere.
    """
    if path is None:
        path = os.environ.get("GRM_CONFIG", "configs/base.json")
    p = Path(path)
    if not p.is_absolute():
        p = project_root() / p
    with open(p, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    cfg["_config_path"] = str(p)
    cfg["_project_root"] = str(project_root())
    return cfg


def save_json(obj: Any, path: str | Path) -> None:
    p = Path(path)
    if not p.is_absolute():
        p = project_root() / p
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    if not p.is_absolute():
        p = project_root() / p
    p.mkdir(parents=True, exist_ok=True)
    return p


def resolve_path(path: str | Path) -> Path:
    p = Path(path)
    if not p.is_absolute():
        p = project_root() / p
    return p

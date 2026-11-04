"""Atomic, resumable experiment records with immutable protocol identity."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import sys
import platform
import atexit
from datetime import datetime, timezone

import numpy as np


def clean_json(value):
    if isinstance(value, dict):
        return {str(k): clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [clean_json(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    return value


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(clean_json(value), ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    os.replace(tmp, path)


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_hashes(root):
    root = Path(root)
    paths = sorted((root/"src/grm").glob("*.py")) + sorted((root/"scripts").glob("*.py"))
    return {str(p.relative_to(root)): file_hash(p) for p in paths}


class RunStore:
    def __init__(self, root, identity):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.identity = clean_json(identity)
        meta = self.root/"manifest.json"
        if meta.exists():
            old = json.loads(meta.read_text())
            if old["identity"] != self.identity:
                raise ValueError(f"protocol/data/source mismatch at {meta}; use a new output directory")
        else:
            if any(self.root.iterdir()):
                raise ValueError(f"unversioned/nonempty output directory {self.root}; preserve it and choose a new directory")
            atomic_json(meta, {"identity": self.identity, "command": sys.argv,
                "python": platform.python_version(), "created_utc": datetime.now(timezone.utc).isoformat()})
        self.items = self.root/"checkpoints"
        self.items.mkdir(exist_ok=True)
        atexit.register(self._finalize_unfinished)

    def _finalize_unfinished(self):
        path = self.root/"status.json"
        if not path.exists():
            return
        try:
            old = json.loads(path.read_text())
            if old.get("status") in {"running", "loading_model", "analyzing"}:
                self.status("incomplete", previous=old,
                            reason="process exited before successful completion; inspect log/traceback")
        except (OSError, ValueError):
            pass

    def path(self, key):
        return self.items/(hashlib.sha256(str(key).encode()).hexdigest()+".json")

    def load(self, key):
        path = self.path(key)
        if path.exists():
            return json.loads(path.read_text())
        return None

    def save(self, key, value):
        atomic_json(self.path(key), value)

    def status(self, status, **details):
        atomic_json(self.root/"status.json", {"status": status,
            "heartbeat_utc": datetime.now(timezone.utc).isoformat(), **details})

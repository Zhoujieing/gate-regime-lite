"""Dataset loading, integrity checks and pair construction."""

from __future__ import annotations

import hashlib
import logging
import os
import random
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pandas as pd

from grm.config import project_root, resolve_path
from grm.utils import read_jsonl, sha256_file, write_jsonl

logger = logging.getLogger(__name__)

HALUEVAL_SUBTASKS = ("qa", "dialogue", "summarization")

# Expected sha256 of the official GitHub JSONL files.  Only qa is required for
# the lightweight run; the others are recorded for completeness.
HALUEVAL_EXPECTED_SHA256 = {
    "qa": "89ed139ec5e3a3169a0b30e45569ac1283846f76f27f7bb5e908ee6deed57e88",
}

HALUEVAL_FILES = {
    "qa": "qa_data.json",
    "dialogue": "dialogue_data.json",
    "summarization": "summarization_data.json",
}


def _read_table(path: str | Path) -> List[Dict[str, Any]]:
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        df = pd.read_parquet(path)
        return df.to_dict(orient="records")
    return read_jsonl(path)


def _normalise_record(row: Dict[str, Any], subtask: str) -> Dict[str, str]:
    if subtask == "qa":
        return {
            "knowledge": str(row["knowledge"]),
            "question": str(row["question"]),
            "correct": str(row["right_answer"]),
            "hallucinated": str(row["hallucinated_answer"]),
        }
    if subtask == "dialogue":
        return {
            "knowledge": str(row["knowledge"]),
            "question": str(row["dialogue_history"]),
            "correct": str(row["right_response"]),
            "hallucinated": str(row["hallucinated_response"]),
        }
    if subtask == "summarization":
        return {
            "knowledge": str(row["document"]),
            "question": "Summarize the document.",
            "correct": str(row["right_summary"]),
            "hallucinated": str(row["hallucinated_summary"]),
        }
    raise ValueError(f"unknown HaluEval subtask: {subtask}")


def _prompt_text(rec: Dict[str, str], subtask: str) -> str:
    if subtask == "qa":
        return f"Knowledge:\n{rec['knowledge']}\n\nQuestion:\n{rec['question']}"
    if subtask == "dialogue":
        return f"Knowledge:\n{rec['knowledge']}\n\nDialogue:\n{rec['question']}"
    return f"Document:\n{rec['knowledge']}\n\nQuestion:\n{rec['question']}"


def load_halueval_records(
    path: str | Path,
    subtask: str = "qa",
    dedup: bool = True,
) -> List[Dict[str, Any]]:
    """Load and normalise a HaluEval JSONL/parquet file."""
    if subtask not in HALUEVAL_SUBTASKS:
        raise ValueError(f"subtask must be one of {HALUEVAL_SUBTASKS}")
    raw = _read_table(path)
    records: List[Dict[str, Any]] = []
    seen = set()
    for i, row in enumerate(raw):
        rec = _normalise_record(row, subtask)
        key = (rec["knowledge"], rec["question"])
        if dedup and key in seen:
            continue
        seen.add(key)
        rec["source_index"] = i
        rec["pair_id"] = f"{subtask}-{i:06d}"
        rec["subtask"] = subtask
        rec["prompt_text"] = _prompt_text(rec, subtask)
        rec["knowledge_hash"] = hashlib.sha1(rec["knowledge"].encode("utf-8")).hexdigest()[:16]
        records.append(rec)
    return records


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    logger.info("downloading %s -> %s", url, dest)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    with urllib.request.urlopen(url, timeout=120) as response, open(tmp, "wb") as f:
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    tmp.replace(dest)


def ensure_halueval(cfg: Dict[str, Any], subtask: str = "qa") -> Tuple[Path, Dict[str, Any]]:
    """Return a verified HaluEval path and a provenance dict.

    If the local file is missing or its sha256 does not match the official
    GitHub file, download the official parquet from the HF mirror and convert
    it to the same JSONL schema.  The download is recorded in provenance.
    """
    local = resolve_path(cfg["halueval_path"])
    expected = cfg.get("halueval_expected_sha256", HALUEVAL_EXPECTED_SHA256.get(subtask))
    provenance: Dict[str, Any] = {
        "subtask": subtask,
        "source_path": str(local),
        "expected_sha256": expected,
        "downloaded": False,
    }

    if local.exists():
        actual = sha256_file(local)
        provenance["sha256"] = actual
        if expected is None or actual == expected:
            provenance["status"] = "verified_local"
            return local, provenance
        logger.warning("local HaluEval sha256 mismatch: expected %s, got %s", expected, actual)
    else:
        logger.warning("local HaluEval file not found: %s", local)

    url = cfg.get("halueval_mirror_url")
    if not url:
        raise FileNotFoundError(
            f"HaluEval file {local} is missing or modified, and no mirror URL is configured. "
            "Set halueval_mirror_url in configs/base.json."
        )

    raw_dir = project_root() / "data" / "raw" / "halueval"
    raw_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = raw_dir / f"{subtask}_from_mirror.parquet"
    _download(url, parquet_path)

    rows = _read_table(parquet_path)
    normalised = []
    for i, row in enumerate(rows):
        rec = _normalise_record(row, subtask)
        rec["source_index"] = i
        rec["pair_id"] = f"{subtask}-mirror-{i:06d}"
        rec["subtask"] = subtask
        rec["prompt_text"] = _prompt_text(rec, subtask)
        rec["knowledge_hash"] = hashlib.sha1(rec["knowledge"].encode("utf-8")).hexdigest()[:16]
        normalised.append(rec)

    out_path = raw_dir / f"{subtask}_from_mirror.jsonl"
    write_jsonl(normalised, out_path)
    provenance.update({
        "status": "downloaded_from_mirror",
        "downloaded": True,
        "mirror_url": url,
        "parquet_path": str(parquet_path),
        "parquet_sha256": sha256_file(parquet_path),
        "normalised_path": str(out_path),
        "normalised_sha256": sha256_file(out_path),
        "n_rows": len(normalised),
    })
    return out_path, provenance


def sample_records(records: List[Dict[str, Any]], n: int, seed: int = 0) -> List[Dict[str, Any]]:
    if n <= 0:
        raise ValueError("n must be positive")
    if len(records) <= n:
        return list(records)
    rng = random.Random(seed)
    return rng.sample(records, n)


def build_pairs(
    records: List[Dict[str, Any]],
    tokenizer,
    n: Optional[int] = None,
    seed: int = 0,
    max_length_ratio: Optional[float] = None,
    max_length_diff: Optional[int] = None,
    min_common_len: int = 1,
    scan_all: bool = False,
) -> List[Dict[str, Any]]:
    """Sample/filter records and attach tokenisation/length metadata.

    ``scan_all=True`` scans the whole pool (in a seeded random order) and keeps
    every record that passes the length filters, up to ``n`` if given.  This is
    what makes a length-matched dataset possible: random sampling first would
    throw away most of the rare near-equal-length pairs.
    """
    if scan_all:
        candidates = list(records)
        random.Random(seed).shuffle(candidates)
    else:
        if n is None:
            raise ValueError("n is required unless scan_all=True")
        candidates = sample_records(records, n, seed)

    pairs = []
    for rec in candidates:
        ids_c = tokenizer(rec["correct"], add_special_tokens=False)["input_ids"]
        ids_h = tokenizer(rec["hallucinated"], add_special_tokens=False)["input_ids"]
        if not ids_c or not ids_h:
            logger.warning("skipping empty answer in %s", rec["pair_id"])
            continue
        common_len = min(len(ids_c), len(ids_h))
        if common_len < min_common_len:
            continue
        ratio = max(len(ids_c), len(ids_h)) / max(1, min(len(ids_c), len(ids_h)))
        if max_length_ratio is not None and ratio > max_length_ratio + 1e-9:
            continue
        if max_length_diff is not None and abs(len(ids_c) - len(ids_h)) > max_length_diff:
            continue
        pairs.append({
            **rec,
            "len_correct": len(ids_c),
            "len_hallucinated": len(ids_h),
            "common_len": common_len,
            "length_ratio": ratio,
            "first_token_correct": int(ids_c[0]),
            "first_token_hallucinated": int(ids_h[0]),
            "first_token_same": bool(ids_c[0] == ids_h[0]),
        })
        if n is not None and len(pairs) >= n:
            break
    return pairs


def save_pairs(pairs: List[Dict[str, Any]], path: str | Path) -> None:
    p = resolve_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(pairs)
    df.to_parquet(p, index=False)


def load_pairs(path: str | Path) -> pd.DataFrame:
    return pd.read_parquet(resolve_path(path))


def length_summary(pairs: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    rows = list(pairs)
    ratios = sorted(float(p["length_ratio"]) for p in rows)
    common = sorted(int(p["common_len"]) for p in rows)
    same = sum(1 for p in rows if p.get("first_token_same"))

    def q(vals, frac):
        if not vals:
            return None
        idx = min(len(vals) - 1, max(0, int(round(frac * (len(vals) - 1)))))
        return vals[idx]

    return {
        "n_pairs": len(rows),
        "length_ratio_median": q(ratios, 0.5),
        "length_ratio_p90": q(ratios, 0.9),
        "length_ratio_max": ratios[-1] if ratios else None,
        "length_ratio_le_2": sum(1 for r in ratios if r <= 2.0),
        "common_len_median": q(common, 0.5),
        "common_len_min": common[0] if common else None,
        "first_token_same_rate": same / len(rows) if rows else None,
    }

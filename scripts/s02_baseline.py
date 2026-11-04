#!/usr/bin/env python
"""Calibrate regime statistics on generic HaluEval knowledge text."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from grm.config import load_cfg, work_root
from grm.data import ensure_halueval, load_halueval_records
from grm.hooks import RegimeCapture
from grm.model_io import load_model, model_device
from grm.regimes import REGIME_FEATURES
from grm.utils import save_json, set_seed, setup_logging


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--n-texts", type=int, default=None)
    ap.add_argument("--workdir", default="experiments/baseline_v2")
    args = ap.parse_args()

    cfg = load_cfg(args.config)
    root = work_root(cfg, args.workdir)
    (root / "data" / "processed").mkdir(parents=True, exist_ok=True)
    n_texts = int(args.n_texts if args.n_texts is not None else cfg["baseline_texts"])
    set_seed(cfg["seed"])
    logger = setup_logging("s02_baseline", str(root / "results" / "logs" / "s02_baseline.log"))

    path, prov = ensure_halueval(cfg, cfg.get("subtask", "qa"))
    records = load_halueval_records(path, cfg.get("subtask", "qa"))
    texts = [r["knowledge"] for r in records[:n_texts]]
    if not texts:
        raise RuntimeError("no baseline texts")

    model, tok = load_model(cfg)
    device = model_device(model)
    layer_ids = [int(x) for x in cfg["layer_ids"]]

    # layer -> feature -> list of per-text arrays
    collected = {lid: {f: [] for f in REGIME_FEATURES} for lid in layer_ids}
    rho_err_max = 0.0

    for text in tqdm(texts, desc="baseline"):
        enc = tok(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=int(cfg["baseline_max_length"]),
        )
        input_ids = enc.input_ids.to(device)
        attention_mask = enc.attention_mask.to(device)
        with torch.no_grad(), RegimeCapture(
            model, layer_ids, sl=None, topk=8, check=True, save_topk=False
        ) as cap:
            model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        for lid in layer_ids:
            rec = cap.out[lid]
            rho_err_max = max(rho_err_max, float((rec["rho_sum"] - 1.0).abs().max().item()))
            for f in REGIME_FEATURES:
                if f in rec:
                    collected[lid][f].append(rec[f].numpy())

    rows = []
    for lid in layer_ids:
        for f in REGIME_FEATURES:
            arrs = collected[lid][f]
            if not arrs:
                continue
            arr = np.concatenate(arrs).astype(np.float64)
            arr = arr[np.isfinite(arr)]
            if arr.size == 0:
                continue
            rows.append({
                "layer": lid,
                "feature": f,
                "n": int(arr.size),
                "mean": float(arr.mean()),
                "std": float(arr.std()),
                "p50": float(np.percentile(arr, 50)),
                "p90": float(np.percentile(arr, 90)),
                "p99": float(np.percentile(arr, 99)),
                "p999": float(np.percentile(arr, 99.9)),
                "min": float(arr.min()),
                "max": float(arr.max()),
            })
    df = pd.DataFrame(rows)
    out_path = root / "data" / "processed" / "baseline_quantiles.parquet"
    df.to_parquet(out_path, index=False)

    summary = {
        "n_texts": len(texts),
        "layer_ids": layer_ids,
        "rho_sum_max_err": rho_err_max,
        "rho_nn_mean_by_layer": {
            int(lid): float(df[(df.layer == lid) & (df.feature == "rho_nn")]["mean"].iloc[0])
            for lid in layer_ids
        },
        "kappa_echo_median_by_layer": {
            int(lid): float(df[(df.layer == lid) & (df.feature == "kappa_echo")]["p50"].iloc[0])
            for lid in layer_ids
        },
        "provenance": prov,
    }
    save_json(summary, root / "results" / "baseline_summary.json")

    logger.info("baseline summary: %s", summary)
    print("\nBASELINE PASSED")
    print(df[df.feature.isin(["rho_nn", "kappa_echo", "rho_pp", "gate_open_rate"])]
          .pivot(index="layer", columns="feature", values="mean")
          .round(4).to_string())

    for lid in layer_ids:
        rho_nn_mean = summary["rho_nn_mean_by_layer"][lid]
        kappa_med = summary["kappa_echo_median_by_layer"][lid]
        assert 0.001 < rho_nn_mean < 0.5, f"layer {lid}: rho_nn mean {rho_nn_mean:.4f} out of range"
        assert kappa_med < 0.3, f"layer {lid}: kappa_echo median {kappa_med:.4f} >= 0.3"
    assert rho_err_max < 1e-5, f"rho completeness error {rho_err_max:.3e}"


if __name__ == "__main__":
    main()

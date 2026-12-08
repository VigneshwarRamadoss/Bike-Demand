"""
Reproducibility check: reruns forecast_pipeline.py into a temporary folder and
compares published vs reproduced metrics side by side. Exits non-zero on mismatch.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import forecast_pipeline as fp

ROOT = Path(__file__).resolve().parent


def load_summary(folder: Path) -> dict[str, float]:
    comp = pd.read_csv(folder / "model_comparison.csv").set_index("Model")
    val = pd.read_csv(folder / "validation_comparison.csv").set_index("Model")
    hol = pd.read_csv(folder / "holiday_evaluation.csv")
    fc = pd.read_csv(folder / "forecasts.csv", parse_dates=["timestamp"]).set_index("timestamp")
    meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))

    out: dict[str, float] = {}
    for m in fp.MODEL_NAMES:
        out[f"{m} Val MAE"] = float(val.loc[m, "MAE"])
        out[f"{m} Test MAE"] = float(comp.loc[m, "MAE"])
        out[f"{m} Test RMSE"] = float(comp.loc[m, "RMSE"])
        out[f"{m} Hourly coverage %"] = float(comp.loc[m, "Band_coverage_pct"])
        out[f"{m} Daily coverage %"] = float(comp.loc[m, "Daily_band_coverage_pct"])

    for d in ["2012-12-24", "2012-12-25"]:
        sub = fc[fc.index.normalize() == pd.Timestamp(d)]
        out[f"LightGBM {d} pred"] = float(sub["LightGBM"].sum())

    out["13-Holiday Before MAE"] = float(hol["Before_MAE"].mean())
    out["13-Holiday After MAE"] = float(hol["After_MAE"].mean())
    out["Counterfactual total"] = float(meta["counterfactual_summary"]["total_checks"])
    out["Counterfactual supported"] = float(meta["counterfactual_summary"]["supported_checks"])
    return out


def main() -> int:
    published = load_summary(ROOT)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        fp.run_full_pipeline(output_dir=tmp_path)
        reproduced = load_summary(tmp_path)

    print(f"{'Metric':34s} | {'Published':>12s} | {'Reproduced':>12s} | {'Status':>6s}")
    print("-" * 74)
    all_ok = True
    for key, pub_val in published.items():
        rep_val = reproduced[key]
        ok = bool(np.isclose(pub_val, rep_val, atol=1e-2))
        if not ok:
            all_ok = False
        status = "PASS" if ok else "FAIL"
        print(f"{key:34s} | {pub_val:12.2f} | {rep_val:12.2f} | {status:>6s}")

    print("-" * 74)
    if all_ok:
        print("REPRODUCE CHECK: ALL PASSED")
        return 0
    print("REPRODUCE CHECK: MISMATCH DETECTED")
    return 1


if __name__ == "__main__":
    sys.exit(main())


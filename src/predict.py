"""Generate validation_predictions.csv and fill data/december_chart_inputs.csv.

FULL model       -> 12,000 rows of validation.csv (market_index / quote_signal available)
CALENDAR model   -> December lane rows (only pickup, delivery, distance, equipment, weight, date)

Usage: python src/predict.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from features import make_features
from model import TwoStage  # noqa: F401  (needed to unpickle)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--model-dir", default="models")
    ap.add_argument("--out", default="validation_predictions.csv")
    a = ap.parse_args()
    d, md = Path(a.data_dir), Path(a.model_dir)

    # --- validation (12,000 loads) ---
    full = joblib.load(md / "full.joblib")
    va = pd.read_csv(d / "validation.csv", parse_dates=["date"])
    tpl = pd.read_csv(d / "validation_predictions_template.csv")
    p = full["model"].predict(make_features(va, full["cities"]))
    pred = pd.DataFrame({"load_id": va["load_id"], "predicted_rate": np.round(p, 2)})
    pred = tpl[["load_id"]].merge(pred, on="load_id", how="left", validate="one_to_one")
    assert len(pred) == 12000 and np.isfinite(pred.predicted_rate).all() and (pred.predicted_rate > 0).all()
    pred.to_csv(a.out, index=False)
    print(f"wrote {a.out}: {len(pred)} rows, mean={pred.predicted_rate.mean():.1f}")

    # --- December lane (no market_index / quote_signal at inference) ---
    cal = joblib.load(md / "calendar.joblib")
    path = d / "december_chart_inputs.csv"
    dec = pd.read_csv(path)
    feats = make_features(dec.drop(columns="predicted_rate"), cal["cities"])
    dec["predicted_rate"] = np.round(cal["model"].predict(feats), 2)
    assert np.isfinite(dec.predicted_rate).all() and (dec.predicted_rate > 0).all()
    dec.to_csv(path, index=False)
    print(f"wrote {path}: {len(dec)} rows, range {dec.predicted_rate.min():.2f}-{dec.predicted_rate.max():.2f}")


if __name__ == "__main__":
    main()

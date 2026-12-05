"""Time-forward CV, unseen-city holdout, and final fit.

Stage 1: LightGBM (L1 loss) on log(rate/mile) from distance, weight, equipment and city-coordinate features.
Stage 2 (optional ridge on the stage-1 log residual) is selectable with --full-stage2 / --cal-stage2:
  none | trend | seasonal | market | market+quote | market+trend
Time-forward CV found no stage 2 that beats "none", so BOTH saved models (full, calendar) use "none"
and are identical stage-1 models. The December chart is therefore flat.
Training rows whose rate/mile is outside [1, 4] are treated as contaminated labels and dropped.

Usage:
  python src/train.py --cv     # expanding-window CV + unseen-city holdout (prints results)
  python src/train.py          # fit final full + calendar models on all train data -> models/
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from features import build_city_table, make_features
from model import FOLDS, SEED, TARGET, TwoStage, clean_mask

def load(data_dir="data"):
    d = Path(data_dir)
    tr = pd.read_csv(d / "train_test.csv", parse_dates=["date"])
    va = pd.read_csv(d / "validation.csv", parse_dates=["date"])
    cities = build_city_table(tr, va)
    return make_features(tr, cities), make_features(va, cities), cities


def metrics(y, p):
    ape = np.abs(y - p) / y
    return dict(MAE=float(np.mean(np.abs(y - p))), MAPE=float(ape.mean() * 100),
                RMSE=float(np.sqrt(np.mean((y - p) ** 2))))


def cv(tr):
    rows = []
    for s2 in ("none", "trend", "seasonal", "market", "market+quote", "market+trend"):
        for end, vs, ve in FOLDS:
            a = tr[tr.date <= end]
            b = tr[(tr.date >= vs) & (tr.date <= ve)]
            p = TwoStage(s2).fit(a).predict(b)
            ok = clean_mask(b).values
            m_all, m_cl = metrics(b[TARGET].values, p), metrics(b[TARGET].values[ok], p[ok])
            rows.append(dict(stage2=s2, fold=vs[:7], MAE=m_all["MAE"], MAPE=m_all["MAPE"],
                             MAE_clean=m_cl["MAE"], MAPE_clean=m_cl["MAPE"], RMSE_clean=m_cl["RMSE"]))
    res = pd.DataFrame(rows)
    print(res.round(3).to_string(index=False))
    print("\nMean over folds:")
    print(res.groupby("stage2").mean(numeric_only=True).round(3).sort_values("MAE").to_string())


def city_holdout(tr):
    """Hold out 8 cities entirely (train never sees them) to mimic validation's unseen cities."""
    rng = np.random.RandomState(SEED)
    cities = sorted(set(tr.pickup) | set(tr.delivery))
    held = set(rng.choice(cities, 8, replace=False))
    touch = tr.pickup.isin(held) | tr.delivery.isin(held)
    a, b = tr[~touch], tr[touch]
    ok = clean_mask(b).values
    print(f"\nCity holdout: held={sorted(held)} train={len(a)} test={len(b)}")
    for s2 in ("none", "market"):
        p = TwoStage(s2).fit(a).predict(b)
        print(f"  {s2}: all={ {k: round(v, 2) for k, v in metrics(b[TARGET].values, p).items()} } "
              f"clean={ {k: round(v, 2) for k, v in metrics(b[TARGET].values[ok], p[ok]).items()} }")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--model-dir", default="models")
    ap.add_argument("--cv", action="store_true")
    ap.add_argument("--full-stage2", default="none")
    ap.add_argument("--cal-stage2", default="none")
    a = ap.parse_args()
    tr, va, cities = load(a.data_dir)
    if a.cv:
        cv(tr)
        city_holdout(tr)
        return
    out = Path(a.model_dir)
    out.mkdir(exist_ok=True)
    meta = {}
    for name, s2 in (("full", a.full_stage2), ("calendar", a.cal_stage2)):
        m = TwoStage(s2).fit(tr)
        joblib.dump(dict(model=m, cities=cities), out / f"{name}.joblib")
        meta[name] = dict(stage2=s2, stage1_cols=m.cols, train_rows=int(clean_mask(tr).sum()))
        print(f"saved {name} model (stage2={s2})")
    (out / "meta.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()

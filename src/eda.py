"""Phase 1 audit: schema, data quality, temporal/leakage checks.

Run: python src/eda.py [--data-dir data]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

TARGET = "posted_rate"
CATS = ["pickup", "delivery", "equipment"]
NUM = ["distance", "weight", "market_index", "quote_signal"]


def section(t):
    print(f"\n{'=' * 8} {t} {'=' * 8}")


def main(data_dir):
    d = Path(data_dir)
    tr = pd.read_csv(d / "train_test.csv", parse_dates=["date"])
    va = pd.read_csv(d / "validation.csv", parse_dates=["date"])
    tp = pd.read_csv(d / "validation_predictions_template.csv")
    dec = pd.read_csv(d / "december_chart_inputs.csv", parse_dates=["date"])

    section("1. Schema")
    for name, df in [("train_test", tr), ("validation", va), ("template", tp), ("december", dec)]:
        print(f"\n[{name}] shape={df.shape}")
        print(df.dtypes.to_string())
    print("\nIn train, not in validation:", set(tr) - set(va))
    print("In validation, not in december:", sorted(set(va) - set(dec)))
    print("Template ids == validation ids:", set(tp.load_id) == set(va.load_id), "| same order:", (tp.load_id.values == va.load_id.values).all())

    section("2. Target distribution")
    y = tr[TARGET]
    print(y.describe(percentiles=[.01, .05, .25, .5, .75, .95, .99]).round(2).to_string())
    print("zeros:", (y == 0).sum(), "negatives:", (y < 0).sum(), "nulls:", y.isna().sum())
    print("skew raw: %.2f | skew log1p: %.2f" % (y.skew(), np.log1p(y.clip(lower=0)).skew()))
    rpm = y / tr.distance
    print("rate/mile:", rpm.describe(percentiles=[.01, .5, .99]).round(3).to_string())
    print("rate/mile by equipment:\n", rpm.groupby(tr.equipment).median().round(3).to_string())

    section("3. Dates, missing, duplicates")
    for name, df in [("train", tr), ("validation", va), ("december", dec)]:
        print(f"{name}: {df.date.min().date()} -> {df.date.max().date()} ({df.date.nunique()} days)")
    print("train rows/month:\n", tr.groupby(tr.date.dt.to_period("M")).size().to_string())
    print("missing train:\n", tr.isna().sum()[lambda s: s > 0].to_string() or "none")
    print("missing validation:\n", va.isna().sum()[lambda s: s > 0].to_string() or "none")
    print("dup load_id train/val:", tr.load_id.duplicated().sum(), va.load_id.duplicated().sum())
    feat = [c for c in tr.columns if c not in ("load_id", TARGET)]
    print("dup feature rows train:", tr.duplicated(feat).sum(), "| full-row dups:", tr.drop(columns="load_id").duplicated().sum())
    print("train/val load_id overlap:", len(set(tr.load_id) & set(va.load_id)))
    print("train/val feature-row overlap:", len(tr[feat].merge(va[feat], how="inner")))
    print("numeric describe (train):\n", tr[NUM].describe().round(2).to_string())
    print("numeric describe (validation):\n", va[NUM].describe().round(2).to_string())
    print("nonpositive distance/weight train:", (tr.distance <= 0).sum(), (tr.weight <= 0).sum())

    section("4. Categories: unseen levels")
    for c in CATS:
        print(f"{c}: train={tr[c].nunique()} val unseen={sorted(set(va[c]) - set(tr[c]))} dec unseen={sorted(set(dec[c]) - set(tr[c])) if c in dec else 'n/a'}")
    print("equipment counts train:\n", tr.equipment.value_counts().to_string())
    lane = lambda df: df.pickup + "->" + df.delivery
    tl, vl = set(lane(tr)), set(lane(va))
    print(f"lanes: train={len(tl)} val={len(vl)} val lanes unseen={len(vl - tl)} | val rows on unseen lanes={(~lane(va).isin(tl)).sum()}")
    m = (tr.pickup == "Lexington") & (tr.delivery == "Fort Wayne")
    print("Dec lane rows in train (any equip):", m.sum(), "| Dry Van:", (m & (tr.equipment == "Dry Van")).sum())
    print("Dec lane in validation:", ((va.pickup == "Lexington") & (va.delivery == "Fort Wayne")).sum())

    section("5. Leakage / consistency checks")
    print("pickup coords unique per city (train):", tr.groupby("pickup")[["pickup_lat", "pickup_lon"]].nunique().max().tolist())
    print("distance unique per lane (std of distance within lane, median):", tr.assign(l=lane(tr)).groupby("l").distance.std().median())
    print("Corr with target:\n", tr[NUM].corrwith(y).round(3).to_string())
    print("corr(quote_signal, target/dist):", round(tr.quote_signal.corr(rpm), 3), "| corr(market_index, rpm):", round(tr.market_index.corr(rpm), 3))
    print("corr(quote_signal, market_index):", round(tr.quote_signal.corr(tr.market_index), 3))
    print("quote_signal by month (mean):\n", tr.groupby(tr.date.dt.to_period("M")).quote_signal.mean().round(3).to_string())
    print("market_index by month (train mean):\n", tr.groupby(tr.date.dt.to_period("M")).market_index.mean().round(3).to_string())
    print("validation market_index/quote by month:\n", va.groupby(va.date.dt.to_period("M"))[["market_index", "quote_signal"]].mean().round(3).to_string())
    print("rate/mile by month (median):\n", rpm.groupby(tr.date.dt.to_period("M")).median().round(3).to_string())
    print("rate/mile by day-of-week (median):\n", rpm.groupby(tr.date.dt.dayofweek).median().round(3).to_string())
    print("pickup lat/lon sanity (US lon range):", tr.pickup_lon.min(), tr.pickup_lon.max(), "lat:", tr.pickup_lat.min(), tr.pickup_lat.max())

    section("6. December input")
    print(dec.drop(columns="predicted_rate").nunique().to_string())
    print("NOTE: december inputs have no market_index / quote_signal, so the December model uses date-free stage-1 features only.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    main(ap.parse_args().data_dir)

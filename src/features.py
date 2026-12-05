"""Cleaning + feature engineering.

Stage 1 (the model actually used) needs only pickup, delivery, distance, equipment and weight
(city coordinates come from a static city table), so it works for both the validation rows and the
December inputs. The date/calendar columns (CAL) and market columns (MARKET) are defined for
experiments but are not used by the final model.

Nothing here uses the target, so it is safe to call before splitting.
No target encodings or group aggregates are built anywhere in the repo.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EQUIPMENT = ["Dry Van", "Flatbed", "Reefer"]
T0 = pd.Timestamp("2025-01-01")

BASE = ["distance", "log_distance", "weight", "weight_missing", "equip",
        "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
        "geo_km", "circuity"]
CAL = ["dow", "dom", "is_weekend", "month_pos"]  # tested in CV; hurt, kept for reference
HARMONICS = (1, 2)
MARKET = ["market_index", "quote_signal"]


def feature_columns(kind: str, calendar: bool = True) -> list[str]:
    cols = list(BASE)
    if calendar:
        cols += CAL
    if kind == "full":
        cols += MARKET
    elif kind != "calendar":
        raise ValueError(kind)
    return cols


def build_city_table(*frames: pd.DataFrame) -> pd.DataFrame:
    """City -> (lat, lon). Coordinates are static attributes (no target use)."""
    parts = []
    for f in frames:
        if "pickup_lat" not in f:
            continue
        parts.append(f[["pickup", "pickup_lat", "pickup_lon"]].set_axis(["city", "lat", "lon"], axis=1))
        parts.append(f[["delivery", "delivery_lat", "delivery_lon"]].set_axis(["city", "lat", "lon"], axis=1))
    return pd.concat(parts).drop_duplicates("city").set_index("city")


def add_coords(df: pd.DataFrame, cities: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "pickup_lat" not in df:
        df["pickup_lat"] = df.pickup.map(cities.lat)
        df["pickup_lon"] = df.pickup.map(cities.lon)
        df["delivery_lat"] = df.delivery.map(cities.lat)
        df["delivery_lon"] = df.delivery.map(cities.lon)
    return df


def _haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = p2 - p1
    dl = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def make_features(df: pd.DataFrame, cities: pd.DataFrame | None = None) -> pd.DataFrame:
    """Return a cleaned frame with engineered columns (original columns kept)."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    if cities is not None:
        df = add_coords(df, cities)

    df = impute_market_index(df)

    # Data quality: weight has NaNs and sign-flipped (negative) values.
    df["weight_missing"] = df["weight"].isna().astype(int)
    df["weight"] = df["weight"].abs()

    df["log_distance"] = np.log(df["distance"])
    df["equip"] = pd.Categorical(df["equipment"], categories=EQUIPMENT).codes
    df["geo_km"] = _haversine_km(df.pickup_lat, df.pickup_lon, df.delivery_lat, df.delivery_lon)
    df["circuity"] = df["distance"] / (df["geo_km"] * 0.621371).clip(lower=1)

    # Calendar features that generalise to December (no raw day-of-year / trend:
    # trees cannot extrapolate beyond Jan-Oct, so those would just freeze).
    df["dow"] = df["date"].dt.dayofweek
    df["dom"] = df["date"].dt.day
    df["is_weekend"] = (df["dow"] >= 5).astype(int)
    df["month_pos"] = (df["date"].dt.day - 1) / df["date"].dt.days_in_month  # position within month
    return df


def impute_market_index(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing market_index with the same-day mean of the other rows in the SAME frame.

    market_index is a date-level series (within-date SD ~0.025 vs between-date SD ~0.17), so this is
    accurate and label-free. Remaining gaps use the nearest dated value.
    """
    df = df.copy()
    if "market_index" not in df:
        return df
    daily = df.groupby("date")["market_index"].mean()
    daily = daily.reindex(pd.date_range(daily.index.min(), daily.index.max())).interpolate(limit_direction="both")
    df["market_index"] = df["market_index"].fillna(df["date"].map(daily))
    return df


def seasonal_features(dates: pd.Series) -> pd.DataFrame:
    """Annual Fourier terms on day-of-year (period 365.25) so December connects back to January."""
    doy = pd.to_datetime(dates).dt.dayofyear.values
    out = {}
    for k in HARMONICS:
        out[f"sin{k}"] = np.sin(2 * np.pi * k * doy / 365.25)
        out[f"cos{k}"] = np.cos(2 * np.pi * k * doy / 365.25)
    return pd.DataFrame(out, index=dates.index)

"""Two-stage model (stage 1 LightGBM on log rate/mile, stage 2 optional ridge seasonal adjustment)."""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from features import feature_columns, seasonal_features

SEED = 42
TARGET = "posted_rate"
RPM_LO, RPM_HI = 1.0, 4.0
PARAMS = dict(objective="l1", learning_rate=0.03, n_estimators=1500, num_leaves=63,
              min_child_samples=30, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
              reg_lambda=1.0, random_state=SEED, verbose=-1, n_jobs=-1)
FOLDS = [("2025-06-30", "2025-07-01", "2025-08-31"),
         ("2025-08-31", "2025-09-01", "2025-10-31")]



def clean_mask(df):
    rpm = df[TARGET] / df["distance"]
    return (rpm >= RPM_LO) & (rpm <= RPM_HI)


class TwoStage:
    """stage2: 'none' | 'trend' | 'seasonal' | 'market' | 'market+quote' | 'market+trend' ('none' is used)."""

    def __init__(self, stage2="none", n_estimators=None, params=None):
        self.stage2 = stage2
        self.params = dict(PARAMS, **(params or {}))
        if n_estimators:
            self.params["n_estimators"] = n_estimators
        self.cols = feature_columns("calendar", calendar=False)  # stage 1: no date / market inputs

    def _z(self, df):
        if self.stage2 == "seasonal":
            return seasonal_features(df["date"]).values
        t = ((df["date"] - pd.Timestamp("2025-01-01")).dt.days / 100.0).values[:, None]
        if self.stage2 == "trend":
            return t
        if self.stage2 == "market+trend":
            return np.c_[df["market_index"].values, t]
        if self.stage2 == "market":
            return df[["market_index"]].values
        if self.stage2 == "market+quote":
            return df[["market_index", "quote_signal"]].values
        return None

    def fit(self, df):
        df = df[clean_mask(df)]
        y = np.log(df[TARGET] / df["distance"])
        self.gbm = lgb.LGBMRegressor(**self.params).fit(df[self.cols], y)
        if self.stage2 != "none":
            res = y - self.gbm.predict(df[self.cols])
            self.ridge = Ridge(alpha=1.0).fit(self._z(df), res)
        return self

    def predict(self, df):
        out = self.gbm.predict(df[self.cols])
        if self.stage2 != "none":
            out = out + self.ridge.predict(self._z(df))
        return np.exp(out) * df["distance"].values



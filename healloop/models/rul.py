"""Remaining Useful Life model: LightGBM point model + RUL-band conformal intervals, plus baselines.

Why not three quantile models? In C-MAPSS a large share of training rows sit at the
125-cycle cap, so a P90 quantile model collapses to ~125 everywhere and the interval
becomes useless near failure, exactly where the agent needs it. Instead we:
  1. train the P50 LightGBM model with 5-fold GroupKFold by engine (no leakage),
  2. collect out-of-fold residuals for every training row,
  3. per band of predicted RUL, take the residual quantiles that give ~80% coverage,
  4. P10/P90 = P50 + those band quantiles (narrow near failure, wide in mid-life).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from healloop.config import RUL_CAP, SEED

LGB_PARAMS = dict(objective="regression", n_estimators=600, learning_rate=0.03, num_leaves=31,
                  min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
                  reg_lambda=1.0, random_state=SEED, n_jobs=-1, verbose=-1)
BANDS = [-np.inf, 20, 40, 60, 90, np.inf]


def sample_weights(y_capped: np.ndarray, low_rul: float = 30, weight: float = 2.5) -> np.ndarray:
    """Up-weight the rare near-failure windows (mild imbalance)."""
    return np.where(y_capped <= low_rul, weight, 1.0)


class RULModel:
    def __init__(self, target_coverage: float = 0.86, n_folds: int = 5):
        self.target_coverage = target_coverage
        self.n_folds = n_folds
        self.cols: list[str] = []
        self.model: lgb.LGBMRegressor | None = None
        self.band_q: pd.DataFrame | None = None
        self.oof: np.ndarray | None = None

    def fit(self, x: pd.DataFrame, y: np.ndarray, groups: np.ndarray) -> "RULModel":
        self.cols = list(x.columns)
        X = x.to_numpy()
        y = np.minimum(np.asarray(y, float), RUL_CAP)
        w = sample_weights(y)
        oof = np.zeros(len(y))
        for tr_idx, va_idx in GroupKFold(n_splits=self.n_folds).split(X, y, groups):
            m = lgb.LGBMRegressor(**LGB_PARAMS).fit(X[tr_idx], y[tr_idx], sample_weight=w[tr_idx])
            oof[va_idx] = m.predict(X[va_idx])
        self.oof = np.clip(oof, 0, RUL_CAP)
        lo_q, hi_q = (1 - self.target_coverage) / 2, 1 - (1 - self.target_coverage) / 2
        res = pd.DataFrame({"r": y - self.oof, "band": pd.cut(self.oof, BANDS, labels=False)})
        self.band_q = res.groupby("band")["r"].quantile([lo_q, hi_q]).unstack()
        self.band_q.columns = ["lo", "hi"]
        self.model = lgb.LGBMRegressor(**LGB_PARAMS).fit(X, y, sample_weight=w)
        return self

    def interval(self, p50: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        band = pd.cut(p50, BANDS, labels=False)
        bq = self.band_q.reindex(range(len(BANDS) - 1)).ffill().bfill()
        lo = p50 + bq["lo"].to_numpy()[band]
        hi = p50 + bq["hi"].to_numpy()[band]
        return np.clip(np.minimum(lo, p50), 0, RUL_CAP), np.maximum(hi, p50)

    def predict(self, x: pd.DataFrame) -> pd.DataFrame:
        p50 = np.clip(self.model.predict(x[self.cols].to_numpy()), 0, RUL_CAP)
        p10, p90 = self.interval(p50)
        return pd.DataFrame({"rul_p10": p10, "rul_p50": p50, "rul_p90": p90}, index=x.index)

    def predict_oof(self, index) -> pd.DataFrame:
        p10, p90 = self.interval(self.oof)
        return pd.DataFrame({"rul_p10": p10, "rul_p50": self.oof, "rul_p90": p90}, index=index)

    def feature_importance(self, top: int = 15) -> pd.Series:
        imp = pd.Series(self.model.booster_.feature_importance("gain"), index=self.cols)
        return (imp / imp.sum()).sort_values(ascending=False).head(top)


def fit_baselines(x: pd.DataFrame, y: np.ndarray) -> dict:
    y = np.minimum(y, RUL_CAP)
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(x.to_numpy(), y)
    rf = RandomForestRegressor(n_estimators=150, max_depth=14, min_samples_leaf=5, max_features=0.4,
                               random_state=SEED, n_jobs=-1).fit(x.to_numpy(), y)
    return {"ridge": ridge, "random_forest": rf}

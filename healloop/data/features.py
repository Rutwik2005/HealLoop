"""Causal rolling-window features. Every value uses only cycles at or before the current one."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from healloop.config import (BASELINE_CYCLES, EWM_SPAN, HEALTHY_RUL, MEAN_WINDOWS, SEED,
                             SLOPE_WINDOWS, STD_WINDOWS)


def _rolling_slope(y: np.ndarray, w: int) -> np.ndarray:
    """Least-squares slope over the trailing window (expanding at the start)."""
    n = len(y)
    t = np.arange(n, dtype=float)
    cy, ct, cty, ctt = (np.concatenate([[0.0], np.cumsum(a)]) for a in (y, t, t * y, t * t))
    i = np.arange(1, n + 1)
    j = np.maximum(i - w, 0)
    m = (i - j).astype(float)
    sy, st, sty, stt = cy[i] - cy[j], ct[i] - ct[j], cty[i] - cty[j], ctt[i] - ctt[j]
    den = m * stt - st * st
    with np.errstate(invalid="ignore", divide="ignore"):
        slope = np.where(den > 0, (m * sty - st * sy) / den, 0.0)
    return slope


def build_features(clean: pd.DataFrame, sensors: list[str], n_regimes: int = 1) -> pd.DataFrame:
    df = clean.sort_values(["unit", "cycle"]).reset_index(drop=True)
    feats: dict[str, np.ndarray] = {}
    n = len(df)
    for c in sensors:
        for w in MEAN_WINDOWS:
            feats[f"{c}_mean{w}"] = np.empty(n)
        for w in STD_WINDOWS:
            feats[f"{c}_std{w}"] = np.empty(n)
        for w in SLOPE_WINDOWS:
            feats[f"{c}_slope{w}"] = np.empty(n)
        feats[f"{c}_ewm"] = np.empty(n)
        feats[f"{c}_delta"] = np.empty(n)

    dq_window = np.empty(n)
    for _, idx in df.groupby("unit").indices.items():
        idx = np.sort(idx)
        block = df.iloc[idx]
        for c in sensors:
            s = block[c].reset_index(drop=True)
            for w in MEAN_WINDOWS:
                feats[f"{c}_mean{w}"][idx] = s.rolling(w, min_periods=1).mean().to_numpy()
            for w in STD_WINDOWS:
                feats[f"{c}_std{w}"][idx] = s.rolling(w, min_periods=2).std().fillna(0.0).to_numpy()
            for w in SLOPE_WINDOWS:
                feats[f"{c}_slope{w}"][idx] = _rolling_slope(s.to_numpy(float), w)
            feats[f"{c}_ewm"][idx] = s.ewm(span=EWM_SPAN, adjust=False).mean().to_numpy()
            baseline = s.expanding().mean().where(np.arange(len(s)) < BASELINE_CYCLES).ffill()
            feats[f"{c}_delta"][idx] = (s.rolling(10, min_periods=1).mean() - baseline).to_numpy()
        dq_window[idx] = block["dq_flag"].rolling(30, min_periods=1).max().to_numpy()

    out = df[[c for c in ["unit", "cycle", "rul", "subset", "regime", "unknown_regime"] if c in df.columns]].copy()
    out = pd.concat([out, pd.DataFrame(feats)], axis=1)
    out["cycle_feat"] = df["cycle"].astype(float)
    out["dq_flag"] = dq_window.astype(int)
    if n_regimes > 1:
        for r in range(n_regimes):
            hit = (df["regime"] == r).astype(float)
            out[f"regime_share_{r}"] = hit.groupby(df["unit"]).cumsum() / df.groupby("unit").cumcount().add(1)
    return out


class HealthIndex:
    """First principal component of the delta features, fitted on healthy windows only."""

    def __init__(self):
        self.pca = PCA(n_components=1, random_state=SEED)
        self.cols: list[str] = []
        self.sign = 1.0
        self.lo, self.hi = 0.0, 1.0

    def fit(self, feats: pd.DataFrame) -> "HealthIndex":
        self.cols = [c for c in feats.columns if c.endswith("_delta")]
        x = feats[self.cols].to_numpy()
        self.pca.fit(x)
        hi = self.pca.transform(x)[:, 0]
        if "rul" in feats and np.corrcoef(hi, -feats["rul"].clip(upper=300))[0, 1] < 0:
            self.sign = -1.0
        hi = hi * self.sign
        healthy = feats["rul"] > HEALTHY_RUL if "rul" in feats else np.ones(len(feats), bool)
        self.lo = float(np.quantile(hi[healthy], 0.5))
        self.hi = float(np.quantile(hi, 0.995))
        return self

    def transform(self, feats: pd.DataFrame) -> np.ndarray:
        hi = self.pca.transform(feats[self.cols].to_numpy())[:, 0] * self.sign
        return np.clip((hi - self.lo) / max(self.hi - self.lo, 1e-9), 0, 1.2)


def feature_columns(feats: pd.DataFrame) -> list[str]:
    skip = {"unit", "cycle", "rul", "subset", "regime", "unknown_regime", "dq_flag", "health_index"}
    return [c for c in feats.columns if c not in skip]

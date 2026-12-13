"""Cleaning: gap filling, spike clamping, flat-sensor removal, regime normalisation.

`Cleaner.fit` learns everything from TRAINING data only; `transform` is causal
(each row uses only its own unit's past), so the same code serves batch
training and cycle-by-cycle streaming.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from healloop.config import MAX_FILL_GAP, RUL_CAP, SEED, SENSOR_COLS, SETTING_COLS


def _hampel_causal(x: np.ndarray, window: int = 11, n_sigma: float = 4.0) -> tuple[np.ndarray, int]:
    """Clamp spikes to the trailing rolling median. Returns (clean, n_clamped)."""
    s = pd.Series(x)
    med = s.rolling(window, min_periods=3).median()
    mad = (s - med).abs().rolling(window, min_periods=3).median()
    thr = n_sigma * 1.4826 * mad
    spike = (s - med).abs() > thr.clip(lower=1e-9)
    spike &= med.notna() & (mad > 0)
    out = s.where(~spike, med)
    return out.to_numpy(), int(spike.sum())


class Cleaner:
    def __init__(self, n_regimes: int = 1, hampel: bool = True):
        self.n_regimes = n_regimes
        self.hampel = hampel
        self.kmeans: KMeans | None = None
        self.regime_mean: pd.DataFrame | None = None
        self.regime_std: pd.DataFrame | None = None
        self.max_regime_dist: float = np.inf
        self.sensors: list[str] = []
        self.dropped: dict[str, str] = {}
        self.stats: dict = {}

    # ---------------- fit ----------------
    def _regimes(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        x = df[SETTING_COLS].to_numpy()
        if self.kmeans is None:
            return np.zeros(len(df), dtype=int), np.zeros(len(df))
        lab = self.kmeans.predict(x)
        dist = np.linalg.norm(x - self.kmeans.cluster_centers_[lab], axis=1)
        return lab, dist

    def fit(self, train: pd.DataFrame) -> "Cleaner":
        if self.n_regimes > 1:
            self.kmeans = KMeans(n_clusters=self.n_regimes, n_init=10, random_state=SEED)
            self.kmeans.fit(train[SETTING_COLS].to_numpy())
        reg, dist = self._regimes(train)
        self.max_regime_dist = float(np.quantile(dist, 0.999)) * 3 + 1e-6 if self.kmeans is not None else np.inf
        t = train.assign(regime=reg)
        self.regime_mean = t.groupby("regime")[SENSOR_COLS].mean()
        self.regime_std = t.groupby("regime")[SENSOR_COLS].std().replace(0, np.nan)

        # Flat / uninformative sensors, decided by rule on training data only.
        z = self._normalise(t, SENSOR_COLS)
        capped = np.minimum(train["rul"].to_numpy(), RUL_CAP)
        self.sensors, self.dropped = [], {}
        for c in SENSOR_COLS:
            nunique_per_regime = t.groupby("regime")[c].nunique().max()
            col = z[c].fillna(0.0)
            if nunique_per_regime <= 3 or col.std() < 1e-6:
                self.dropped[c] = "flat"
                continue
            corr = abs(pd.Series(col.to_numpy()).corr(pd.Series(capped), method="spearman"))
            if not np.isfinite(corr) or corr < 0.05:
                self.dropped[c] = f"uninformative (|rho|={0 if not np.isfinite(corr) else corr:.2f})"
                continue
            self.sensors.append(c)
        return self

    def _normalise(self, df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
        mean = self.regime_mean.loc[df["regime"], cols].to_numpy()
        std = self.regime_std.loc[df["regime"], cols].to_numpy()
        z = (df[cols].to_numpy() - mean) / np.where(np.isnan(std), 1.0, std)
        return pd.DataFrame(z, columns=cols, index=df.index)

    # ---------------- transform ----------------
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.sort_values(["unit", "cycle"]).reset_index(drop=True)
        reg, dist = self._regimes(df.fillna({c: 0.0 for c in SETTING_COLS}))
        out = df[["unit", "cycle"] + [c for c in ("rul", "subset") if c in df.columns]].copy()
        out["regime"] = reg
        out["unknown_regime"] = (dist > self.max_regime_dist).astype(int)

        # 1) regime-normalise raw readings (NaNs stay NaN), 2) fill short gaps per unit,
        # 3) clamp spikes on the normalised signal (regime jumps are gone by then).
        z = self._normalise(df.assign(regime=reg), self.sensors)
        filled_total, clamped_total = 0, 0
        dq = np.zeros(len(df), dtype=int)
        cols = {c: np.empty(len(df)) for c in self.sensors}
        for _, idx in df.groupby("unit").indices.items():
            idx = np.sort(idx)
            for c in self.sensors:
                s = z[c].iloc[idx].reset_index(drop=True)
                n_missing = int(s.isna().sum())
                if n_missing:
                    s2 = s.interpolate(limit=MAX_FILL_GAP, limit_area="inside").ffill(limit=3).bfill(limit=3)
                    still = s2.isna().to_numpy()
                    dq[idx[still]] = 1
                    filled_total += n_missing - int(still.sum())
                    s = s2.fillna(0.0)   # long gap: neutral value + data-quality flag
                x = s.to_numpy(dtype=float)
                if self.hampel:
                    x, n = _hampel_causal(x)
                    clamped_total += n
                cols[c][idx] = x
        for c in self.sensors:
            out[c] = cols[c]
        out["dq_flag"] = dq
        self.stats = {"values_filled": filled_total, "spikes_clamped": clamped_total,
                      "rows_dq_flagged": int(dq.sum()), "sensors_kept": len(self.sensors),
                      "sensors_dropped": self.dropped}
        return out

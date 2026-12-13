"""Anomaly detection trained on healthy behaviour only (so failure rarity does not matter)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from healloop.config import HEALTHY_RUL, SEED


def anomaly_columns(feats: pd.DataFrame, sensors: list[str]) -> list[str]:
    cols = []
    for c in sensors:
        cols += [f"{c}_mean10", f"{c}_delta", f"{c}_slope30"]
    return [c for c in cols if c in feats.columns]


class AnomalyDetector:
    """kind='iforest' (primary) or 'pca' (challenger: reconstruction error)."""

    def __init__(self, kind: str = "iforest", quantile: float = 0.99, persist_k: int = 3, persist_n: int = 5,
                 warmup: int = 20):
        self.warmup = warmup  # cycles of history needed before an engine can alarm
        self.kind = kind
        self.quantile = quantile
        self.persist_k, self.persist_n = persist_k, persist_n
        self.cols: list[str] = []
        self.scaler = StandardScaler()
        self.model = None
        self.threshold = np.inf

    def _raw_score(self, x: np.ndarray) -> np.ndarray:
        if self.kind == "iforest":
            return -self.model.score_samples(x)
        recon = self.model.inverse_transform(self.model.transform(x))
        return np.mean((x - recon) ** 2, axis=1)

    def fit(self, feats: pd.DataFrame, sensors: list[str]) -> "AnomalyDetector":
        self.cols = anomaly_columns(feats, sensors)
        healthy = feats[(feats["rul"] > HEALTHY_RUL) & (feats["cycle"] >= self.warmup)]
        units = np.sort(healthy["unit"].unique())
        rng = np.random.default_rng(SEED)
        held = set(rng.choice(units, size=max(1, len(units) // 5), replace=False))
        fit_rows = healthy[~healthy["unit"].isin(held)]
        thr_rows = healthy[healthy["unit"].isin(held)]
        x_fit = self.scaler.fit_transform(fit_rows[self.cols].to_numpy())
        if self.kind == "iforest":
            self.model = IsolationForest(n_estimators=200, max_samples=min(2048, len(x_fit)),
                                         random_state=SEED, n_jobs=-1).fit(x_fit)
        else:
            self.model = PCA(n_components=0.9, random_state=SEED).fit(x_fit)
        s_thr = self._raw_score(self.scaler.transform(thr_rows[self.cols].to_numpy()))
        self.threshold = float(np.quantile(s_thr, self.quantile))
        return self

    def score(self, feats: pd.DataFrame) -> pd.DataFrame:
        s = self._raw_score(self.scaler.transform(feats[self.cols].to_numpy()))
        out = pd.DataFrame({"anomaly_score": s / self.threshold}, index=feats.index)  # 1.0 = threshold
        out["anomaly_flag"] = ((out["anomaly_score"] > 1.0) & (feats["cycle"] >= self.warmup)).astype(int)
        roll = out["anomaly_flag"].groupby(feats["unit"]).transform(
            lambda v: v.rolling(self.persist_n, min_periods=1).sum())
        out["anomaly_persistent"] = (roll >= self.persist_k).astype(int)
        # cycles since the last persistent anomaly (used by guard rule G3)
        quiet = []
        for _, v in out["anomaly_persistent"].groupby(feats["unit"]):
            cnt, run = [], 10_000
            for a in v.to_numpy():
                run = 0 if a else run + 1
                cnt.append(run)
            quiet.append(pd.Series(cnt, index=v.index))
        out["cycles_since_anomaly"] = pd.concat(quiet).reindex(out.index)
        return out


def anomaly_report(scored: pd.DataFrame, rul_col: str = "rul") -> dict:
    """Lead time and false-alarm rate on run-to-failure units."""
    healthy = scored[scored[rul_col] > HEALTHY_RUL + 25]   # clearly healthy: > 150 cycles to failure
    far = float(healthy["anomaly_persistent"].mean()) if len(healthy) else float("nan")
    leads = []
    for _, g in scored.groupby("unit"):
        hit = g[(g["anomaly_persistent"] == 1) & (g[rul_col] <= HEALTHY_RUL)]
        leads.append(float(hit[rul_col].max()) if len(hit) else 0.0)
    leads = np.array(leads)
    return {"false_alarm_rate_healthy": far,
            "median_lead_time_cycles": float(np.median(leads)),
            "units_detected_before_failure": float(np.mean(leads > 0)),
            "units_detected_30_cycles_ahead": float(np.mean(leads >= 30))}

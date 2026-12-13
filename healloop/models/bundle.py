"""HealLoopModel: everything needed to score raw sensor rows, trained in one call.

A bundle holds the validation ranges, the fitted cleaner, the health index, the
anomaly detector and the RUL model, so one versioned object in MLflow is all the
scoring service needs.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from healloop.config import FAULT_GROUPS, SEED, SENSOR_NAMES, load_subset_config
from healloop.data.clean import Cleaner
from healloop.data.features import HealthIndex, build_features, feature_columns
from healloop.data.validate import fit_ranges, validate
from healloop.models.anomaly import AnomalyDetector, anomaly_report
from healloop.models.metrics import rmse, rul_report
from healloop.models.rul import RULModel, fit_baselines


def split_units(units: np.ndarray, frac: float = 0.2, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """Group split by engine: no engine appears on both sides (no leakage)."""
    rng = np.random.default_rng(seed)
    units = np.sort(units)
    cal = rng.choice(units, size=max(2, int(round(len(units) * frac))), replace=False)
    return np.setdiff1d(units, cal), np.sort(cal)


def truncation_sample(feats: pd.DataFrame, per_unit: int = 10, seed: int = SEED) -> pd.DataFrame:
    """Emulate the official test files: score each engine at random cut-off cycles."""
    rng = np.random.default_rng(seed)
    rows = []
    for _, g in feats.groupby("unit"):
        k = min(per_unit, len(g))
        rows.append(g.iloc[np.sort(rng.choice(len(g), size=k, replace=False))])
    return pd.concat(rows)


class HealLoopModel:
    def __init__(self, subset: str):
        self.subset = subset
        self.cfg = load_subset_config(subset)
        self.version_note = ""

    # ------------------------------------------------------------------ train
    def fit(self, train_raw: pd.DataFrame, with_baselines: bool = True) -> dict:
        t0 = time.time()
        self.ranges = fit_ranges(train_raw)
        train_ok, quarantined, vrep = validate(train_raw, self.ranges)
        self.cleaner = Cleaner(self.cfg.n_regimes).fit(train_ok)
        clean = self.cleaner.transform(train_ok)
        feats = build_features(clean, self.cleaner.sensors, self.cfg.n_regimes)
        self.health = HealthIndex().fit(feats)
        feats["health_index"] = self.health.transform(feats)
        self.feature_cols = feature_columns(feats) + ["health_index"]

        # Engines held out for honest anomaly/agent evaluation (anomaly model never sees them).
        fit_units, cal_units = split_units(feats["unit"].unique())
        self.train_units, self.cal_units = fit_units.tolist(), cal_units.tolist()
        f_fit = feats[feats["unit"].isin(fit_units)]
        f_cal = feats[feats["unit"].isin(cal_units)]

        self.anomaly = AnomalyDetector("iforest").fit(f_fit, self.cleaner.sensors)
        challenger = AnomalyDetector("pca").fit(f_fit, self.cleaner.sensors)
        # RUL: 5-fold GroupKFold by engine -> out-of-fold residuals -> calibrated intervals;
        # the final model is refit on all training engines.
        self.rul = RULModel().fit(feats[self.feature_cols], feats["rul"].to_numpy(), feats["unit"].to_numpy())
        oof = self.rul.predict_oof(feats.index)
        self.oof_scored = self._assemble(feats, self.anomaly.score(feats), oof)
        self.oof_scored = self.oof_scored[self.oof_scored["unit"].isin(cal_units)]

        # ---- cross-validated metrics, scored like the test files (random truncation points)
        trunc = truncation_sample(pd.concat([feats[["unit", "cycle", "rul"]], oof], axis=1))
        val = rul_report(trunc["rul"], trunc["rul_p10"], trunc["rul_p50"], trunc["rul_p90"])
        an_val = anomaly_report(pd.concat([f_cal[["unit", "rul"]], self.anomaly.score(f_cal)], axis=1))
        an_ch = anomaly_report(pd.concat([f_cal[["unit", "rul"]], challenger.score(f_cal)], axis=1))
        metrics = {f"cv_{k}": v for k, v in val.items()}
        metrics.update({f"val_anomaly_{k}": v for k, v in an_val.items()})
        metrics.update({f"val_anomaly_pca_{k}": v for k, v in an_ch.items()})
        self.baselines = fit_baselines(f_fit[self.feature_cols], f_fit["rul"].to_numpy()) if with_baselines else {}
        self.train_info = {
            "subset": self.subset, "train_units": len(fit_units), "cal_units": len(cal_units),
            "rows": len(train_raw), "n_features": len(self.feature_cols),
            "sensors_kept": self.cleaner.sensors, "sensors_dropped": self.cleaner.dropped,
            "validation": vrep.as_dict(), "cleaning": self.cleaner.stats,
            "anomaly_threshold": self.anomaly.threshold,
            "interval_bands": self.rul.band_q.round(2).to_dict(),
            "train_seconds": round(time.time() - t0, 1),
        }
        return metrics

    # ------------------------------------------------------------------ score
    def featurise(self, raw: pd.DataFrame) -> pd.DataFrame:
        ok, quarantined, _ = validate(raw, self.ranges)
        clean = self.cleaner.transform(ok)
        feats = build_features(clean, self.cleaner.sensors, self.cfg.n_regimes)
        feats["health_index"] = self.health.transform(feats)
        return feats

    def score(self, raw: pd.DataFrame) -> pd.DataFrame:
        """Score every row (engine x cycle). Causal features => row c equals 'stream up to c'."""
        feats = self.featurise(raw)
        return self._assemble(feats, self.anomaly.score(feats), self.rul.predict(feats[self.feature_cols]))

    def _assemble(self, feats: pd.DataFrame, an: pd.DataFrame, rul: pd.DataFrame) -> pd.DataFrame:
        out = feats[[c for c in ["unit", "cycle", "rul", "regime", "unknown_regime", "dq_flag",
                                 "health_index"] if c in feats.columns]].copy()
        out = pd.concat([out, an, rul], axis=1)
        out["uncertainty"] = out["rul_p90"] - out["rul_p10"]
        # How much this engine's own P50 has jumped around over its last 10 cycles (causal; used by guard G2).
        out["p50_volatility"] = (out.groupby("unit")["rul_p50"]
                                 .transform(lambda v: v.rolling(10, min_periods=3).std()).fillna(0.0))
        out["subset"] = self.subset
        out[["top_sensors", "fault_hint"]] = self._attribution(feats)
        return out

    def _attribution(self, feats: pd.DataFrame) -> pd.DataFrame:
        sens = self.cleaner.sensors
        d = feats[[f"{c}_delta" for c in sens]].abs().to_numpy()
        top_idx = np.argsort(-d, axis=1)[:, :3]
        names = np.array([SENSOR_NAMES[c] for c in sens])
        top = [", ".join(names[i]) for i in top_idx]
        grp = {}
        for g, cols in FAULT_GROUPS.items():
            ix = [sens.index(c) for c in cols if c in sens]
            grp[g] = d[:, ix].mean(axis=1) if ix else np.zeros(len(feats))
        ratio = grp["HPC"] / np.maximum(grp["fan"], 1e-9)
        hint = np.where(ratio > 1.15, "likely HPC", np.where(ratio < 1 / 1.15, "likely fan", "mixed HPC/fan"))
        if self.cfg.fault_modes == 1:
            hint = np.full(len(feats), "HPC (only fault mode in subset)")
        return pd.DataFrame({"top_sensors": top, "fault_hint": hint}, index=feats.index)

    def evaluate_test(self, test_raw: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
        scored = self.score(test_raw)
        last = scored.sort_values("cycle").groupby("unit").tail(1).sort_values("unit")
        rep = rul_report(last["rul"], last["rul_p10"], last["rul_p50"], last["rul_p90"])
        metrics = {f"test_{k}": v for k, v in rep.items()}
        if self.baselines:
            feats = self.featurise(test_raw)
            lastf = feats.sort_values("cycle").groupby("unit").tail(1).sort_values("unit")
            for name, m in self.baselines.items():
                p = np.clip(m.predict(lastf[self.feature_cols].to_numpy()), 0, 125)
                metrics[f"test_{name}_rmse"] = rmse(np.minimum(lastf["rul"], 125), p)
        return metrics, scored

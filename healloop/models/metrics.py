"""Evaluation metrics for RUL prediction and anomaly alerting."""
from __future__ import annotations

import numpy as np


def rmse(y, p) -> float:
    return float(np.sqrt(np.mean((np.asarray(p) - np.asarray(y)) ** 2)))


def mae(y, p) -> float:
    return float(np.mean(np.abs(np.asarray(p) - np.asarray(y))))


def nasa_score(y, p) -> float:
    """Asymmetric PHM08 score: late predictions (d > 0) cost more than early ones. Lower is better."""
    d = np.asarray(p, float) - np.asarray(y, float)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13.0) - 1, np.exp(d / 10.0) - 1)))


def coverage(y, lo, hi) -> float:
    y = np.asarray(y)
    return float(np.mean((y >= np.asarray(lo)) & (y <= np.asarray(hi))))


def rul_report(y_true, p10, p50, p90, cap: float | None = 125) -> dict:
    y = np.asarray(y_true, float)
    yc = np.minimum(y, cap) if cap else y
    return {
        "rmse": rmse(yc, p50),
        "mae": mae(yc, p50),
        "nasa_score": nasa_score(yc, p50),
        "rmse_uncapped_truth": rmse(y, p50),
        "p10_p90_coverage": coverage(yc, p10, p90),
        "mean_interval_width": float(np.mean(np.asarray(p90) - np.asarray(p10))),
        "n_units": int(len(y)),
    }

"""Schema and sanity checks. Bad rows are quarantined with a reason, never silently dropped."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from healloop.config import RAW_COLS, SENSOR_COLS, SETTING_COLS


@dataclass
class ValidationReport:
    rows_in: int
    rows_ok: int
    rows_quarantined: int
    reasons: dict

    def as_dict(self) -> dict:
        return {"rows_in": self.rows_in, "rows_ok": self.rows_ok,
                "rows_quarantined": self.rows_quarantined, "reasons": self.reasons}


def fit_ranges(train: pd.DataFrame, margin: float = 0.25) -> dict:
    """Learn allowed [min, max] per numeric column from training data, widened by a margin."""
    ranges = {}
    for c in SETTING_COLS + SENSOR_COLS:
        lo, hi = float(train[c].min()), float(train[c].max())
        span = max(hi - lo, abs(hi) * 0.01, 1e-6)
        ranges[c] = (lo - margin * span, hi + margin * span)
    return ranges


def validate(df: pd.DataFrame, ranges: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame, ValidationReport]:
    """Return (clean_rows, quarantined_rows, report)."""
    missing_cols = [c for c in RAW_COLS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing columns: {missing_cols}")

    reason = pd.Series("", index=df.index, dtype=object)

    def flag(mask: pd.Series, why: str) -> None:
        nonlocal reason
        mask = mask & (reason == "")
        reason[mask] = why

    flag(df["unit"].isna() | (df["unit"] <= 0), "bad_unit_id")
    flag(df["cycle"].isna() | (df["cycle"] <= 0), "bad_cycle")
    flag(df.duplicated(["unit", "cycle"], keep="first"), "duplicate_cycle")
    # cycles must be strictly increasing within a unit (in file order)
    order_bad = df.groupby("unit")["cycle"].diff().fillna(1) <= 0
    flag(order_bad, "cycle_not_increasing")
    if ranges:
        for c, (lo, hi) in ranges.items():
            v = df[c]
            flag(v.notna() & ((v < lo) | (v > hi)), f"out_of_range:{c}")

    bad = reason != ""
    quarantined = df[bad].assign(reason=reason[bad])
    clean = df[~bad].copy()
    counts = reason[bad].value_counts().to_dict()
    report = ValidationReport(len(df), len(clean), int(bad.sum()), {k: int(v) for k, v in counts.items()})
    return clean, quarantined, report


def inject_gaps(df: pd.DataFrame, frac: float = 0.01, seed: int = 0) -> pd.DataFrame:
    """Robustness test helper: blank out a fraction of sensor readings."""
    rng = np.random.default_rng(seed)
    out = df.copy()
    mask = rng.random((len(out), len(SENSOR_COLS))) < frac
    vals = out[SENSOR_COLS].to_numpy(copy=True)
    vals[mask] = np.nan
    out[SENSOR_COLS] = vals
    return out

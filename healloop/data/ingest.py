"""Read raw C-MAPSS text files into typed DataFrames (and Parquet)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from healloop.config import PROCESSED_DIR, RAW_COLS, RAW_DIR


def read_raw_file(path: Path) -> pd.DataFrame:
    """Parse one space-separated C-MAPSS file (no header, trailing spaces)."""
    df = pd.read_csv(path, sep=r"\s+", header=None, engine="python")
    df = df.iloc[:, : len(RAW_COLS)]
    df.columns = RAW_COLS
    df["unit"] = df["unit"].astype(int)
    df["cycle"] = df["cycle"].astype(int)
    for c in RAW_COLS[2:]:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    return df


def add_train_rul(df: pd.DataFrame) -> pd.DataFrame:
    """Training files run to failure: RUL = last cycle - cycle."""
    df = df.copy()
    last = df.groupby("unit")["cycle"].transform("max")
    df["rul"] = (last - df["cycle"]).astype(float)
    return df


def add_test_rul(df: pd.DataFrame, rul_last: np.ndarray) -> pd.DataFrame:
    """Test files stop before failure; RUL_FD00x gives the RUL at each unit's last cycle."""
    df = df.copy()
    units = np.sort(df["unit"].unique())
    rul_map = dict(zip(units, rul_last[: len(units)]))
    last = df.groupby("unit")["cycle"].transform("max")
    df["rul"] = df["unit"].map(rul_map) + (last - df["cycle"])
    return df.astype({"rul": float})


def load_subset(subset: str, raw_dir: Path = RAW_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (train, test) for one subset, each with a true RUL column."""
    train = add_train_rul(read_raw_file(raw_dir / f"train_{subset}.txt"))
    test = read_raw_file(raw_dir / f"test_{subset}.txt")
    rul_last = pd.read_csv(raw_dir / f"RUL_{subset}.txt", sep=r"\s+", header=None, engine="python")[0].to_numpy(float)
    test = add_test_rul(test, rul_last)
    train["subset"] = subset
    test["subset"] = subset
    return train, test


def save_parquet(df: pd.DataFrame, name: str) -> Path:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    path = PROCESSED_DIR / f"{name}.parquet"
    df.to_parquet(path, index=False)
    return path

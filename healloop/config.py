"""Central configuration: paths, column names and per-subset settings."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROOT = Path(os.environ.get("HEALLOOP_ROOT", Path(__file__).resolve().parents[1]))
RAW_DIR = ROOT / "data" / "raw"
INCOMING_DIR = ROOT / "data" / "incoming"
PROCESSED_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "outputs"
CONFIG_DIR = ROOT / "configs"
MLFLOW_URI = os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
WORKORDER_DB = OUTPUT_DIR / "workorders.db"

SEED = 42
SUBSETS = ["FD001", "FD002", "FD003", "FD004"]

SETTING_COLS = ["os1", "os2", "os3"]
SENSOR_COLS = [f"s{i}" for i in range(1, 22)]
RAW_COLS = ["unit", "cycle"] + SETTING_COLS + SENSOR_COLS

# Physical names of the 21 C-MAPSS sensors (Saxena et al., 2008).
SENSOR_NAMES = {
    "s1": "T2", "s2": "T24", "s3": "T30", "s4": "T50", "s5": "P2", "s6": "P15",
    "s7": "P30", "s8": "Nf", "s9": "Nc", "s10": "epr", "s11": "Ps30", "s12": "phi",
    "s13": "NRf", "s14": "NRc", "s15": "BPR", "s16": "farB", "s17": "htBleed",
    "s18": "Nf_dmd", "s19": "PCNfR_dmd", "s20": "W31", "s21": "W32",
}

# Sensor groups used for the fault-mode hint on work orders.
FAULT_GROUPS = {
    "HPC": ["s3", "s7", "s11", "s12"],   # T30, P30, Ps30, phi
    "fan": ["s8", "s13", "s15", "s2"],   # Nf, NRf, BPR, T24
}

RUL_CAP = 125          # piecewise-linear RUL target cap (cycles)
HEALTHY_RUL = 125      # windows with uncapped RUL above this are "healthy"
MEAN_WINDOWS = [5, 10, 20, 30]
STD_WINDOWS = [10, 30]
SLOPE_WINDOWS = [10, 30]
EWM_SPAN = 10
BASELINE_CYCLES = 10
MAX_FILL_GAP = 5       # cycles; longer gaps raise dq_flag


@dataclass
class SubsetConfig:
    name: str
    n_regimes: int
    fault_modes: int
    extra: dict = field(default_factory=dict)


def load_subset_config(name: str) -> SubsetConfig:
    with open(CONFIG_DIR / "subsets.yaml") as fh:
        cfg = yaml.safe_load(fh)[name]
    return SubsetConfig(name=name, n_regimes=cfg["n_regimes"], fault_modes=cfg["fault_modes"], extra=cfg)


def load_rules() -> dict:
    with open(CONFIG_DIR / "rules.yaml") as fh:
        return yaml.safe_load(fh)


def ensure_dirs() -> None:
    for d in (PROCESSED_DIR, OUTPUT_DIR, INCOMING_DIR, OUTPUT_DIR / "plots"):
        d.mkdir(parents=True, exist_ok=True)

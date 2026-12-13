"""Retraining flow: new run-to-failure data -> challenger -> promotion gate -> champion.

Trigger: a file named like `train_FD001_<anything>.txt` (C-MAPSS format) appears in
data/incoming/, drift crosses the threshold, or someone runs `make retrain`.
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import pandas as pd
import yaml

from healloop.agent.triage import evaluate_agent
from healloop.config import CONFIG_DIR, INCOMING_DIR, OUTPUT_DIR, PROCESSED_DIR, ensure_dirs, load_rules
from healloop.data.ingest import add_train_rul, load_subset, read_raw_file
from healloop.mlops import tracking
from healloop.models.bundle import HealLoopModel


def load_gate() -> dict:
    return yaml.safe_load(open(CONFIG_DIR / "mlops.yaml"))


def current_train_path(subset: str) -> Path:
    return PROCESSED_DIR / f"train_{subset}_current.parquet"


def current_train(subset: str) -> pd.DataFrame:
    p = current_train_path(subset)
    if p.exists():
        return pd.read_parquet(p)
    return load_subset(subset)[0]


def incoming_files(subset: str) -> list[Path]:
    return sorted(INCOMING_DIR.glob(f"train_{subset}_*.txt"))


def read_incoming(paths: list[Path], start_unit: int) -> pd.DataFrame:
    """Parse new run-to-failure files and renumber engines so ids never collide."""
    frames, next_id = [], start_unit
    for p in paths:
        df = add_train_rul(read_raw_file(p))
        mapping = {u: next_id + i for i, u in enumerate(sorted(df["unit"].unique()))}
        next_id += len(mapping)
        frames.append(df.assign(unit=df["unit"].map(mapping)))
    return pd.concat(frames, ignore_index=True)


def train_and_log(subset: str, train: pd.DataFrame, test: pd.DataFrame, kind: str, run_name: str):
    """Fit a bundle, evaluate it on the fixed holdout, log + register it. Returns (bundle, metrics, version)."""
    bundle = HealLoopModel(subset)
    metrics = bundle.fit(train)
    test_metrics, _ = bundle.evaluate_test(test)
    metrics.update(test_metrics)
    agent_eval = evaluate_agent(bundle.oof_scored, load_rules())
    metrics.update({f"agent_{k}": v for k, v in agent_eval.items()})
    params = {"subset": subset, "kind": kind, "train_engines": int(train["unit"].nunique()),
              "train_rows": len(train), "n_features": len(bundle.feature_cols),
              "data_hash": _df_hash(train),
              "config_hash": tracking.config_hash(), "seed": 42,
              "rul_model": "LightGBM + band conformal", "anomaly_model": "IsolationForest"}
    run_id, version = tracking.log_bundle(bundle, metrics, params, run_name)
    return bundle, metrics, version, run_id


def _df_hash(df: pd.DataFrame) -> str:
    import hashlib
    return hashlib.sha256(pd.util.hash_pandas_object(df, index=False).values.tobytes()).hexdigest()[:12]


def gate_decision(champ: dict, chall: dict, gate: dict) -> tuple[bool, list[str]]:
    g = gate["gate"]
    checks = []
    ok = True

    def check(cond: bool, text: str):
        nonlocal ok
        ok &= cond
        checks.append(("PASS " if cond else "FAIL ") + text)

    check(chall["test_rmse"] <= champ["test_rmse"],
          f"RMSE {chall['test_rmse']:.2f} <= champion {champ['test_rmse']:.2f}")
    lim = champ["test_nasa_score"] * (1 + g["nasa_score_max_worse_pct"] / 100)
    check(chall["test_nasa_score"] <= lim, f"NASA score {chall['test_nasa_score']:.1f} <= {lim:.1f}")
    cov = chall["test_p10_p90_coverage"]
    check(g["coverage_min"] <= cov <= g["coverage_max"],
          f"coverage {cov:.2f} in [{g['coverage_min']}, {g['coverage_max']}]")
    if g.get("agent_missed_failure_must_not_increase"):
        check(chall["agent_missed_failure_rate"] <= champ.get("agent_missed_failure_rate", 1.0),
              f"agent missed-failure rate {chall['agent_missed_failure_rate']:.2f} <= "
              f"{champ.get('agent_missed_failure_rate', 1.0):.2f}")
    return bool(ok), checks


def retrain(subset: str, reason: str = "new data") -> dict:
    """Run one retraining cycle for a subset. Returns the decision record."""
    ensure_dirs()
    gate = load_gate()
    files = incoming_files(subset)
    base = current_train(subset)
    test = load_subset(subset)[1]
    if files:
        new = read_incoming(files, start_unit=int(base["unit"].max()) + 1)
        new["subset"] = subset
        merged = pd.concat([base, new], ignore_index=True)
    else:
        new, merged = base.iloc[0:0], base
    champ_version = tracking.get_alias_version(subset, "champion")
    champ_metrics = tracking.run_metrics(subset, "champion") if champ_version else None

    t0 = time.time()
    _, chall_metrics, chall_version, run_id = train_and_log(
        subset, merged, test, kind="challenger", run_name=f"{subset}-challenger-{int(merged['unit'].nunique())}eng")
    tracking.set_alias(subset, "challenger", chall_version)
    if champ_metrics is None:
        promote, checks = True, ["PASS no champion yet"]
    else:
        promote, checks = gate_decision(champ_metrics, chall_metrics, gate)
    if promote:
        tracking.set_alias(subset, "champion", chall_version)
        merged.to_parquet(current_train_path(subset), index=False)
        done = INCOMING_DIR / "processed"
        done.mkdir(exist_ok=True)
        for f in files:
            shutil.move(str(f), done / f.name)
    record = {
        "subset": subset, "reason": reason, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "new_files": [f.name for f in files], "new_engines": int(new["unit"].nunique()) if len(new) else 0,
        "champion_version": champ_version, "challenger_version": chall_version,
        "decision": "PROMOTED" if promote else "KEPT CHAMPION", "checks": checks,
        "champion": {k: champ_metrics[k] for k in ("test_rmse", "test_nasa_score", "test_p10_p90_coverage")}
        if champ_metrics else None,
        "challenger": {k: chall_metrics[k] for k in ("test_rmse", "test_nasa_score", "test_p10_p90_coverage")},
        "seconds": round(time.time() - t0, 1),
    }
    log = OUTPUT_DIR / "retrain_log.json"
    hist = json.loads(log.read_text()) if log.exists() else []
    hist.append(record)
    log.write_text(json.dumps(hist, indent=2))
    tracking.setup()
    import mlflow
    with mlflow.start_run(run_id=run_id):
        mlflow.set_tags({"gate_decision": record["decision"], "gate_checks": " | ".join(checks)})
    return record


def main():
    ap = argparse.ArgumentParser(description="Retrain a subset's model from new data in data/incoming/")
    ap.add_argument("--subset", default="FD001")
    ap.add_argument("--reason", default="manual")
    a = ap.parse_args()
    rec = retrain(a.subset, a.reason)
    print(json.dumps(rec, indent=2))


if __name__ == "__main__":
    main()

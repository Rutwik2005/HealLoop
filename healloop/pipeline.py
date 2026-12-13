"""One command, end to end: ingest -> validate -> clean -> features -> models -> MLflow ->
champion scoring -> Triage Agent -> work orders -> drift report -> plots.

    python -m healloop.pipeline --subsets FD001 FD002 FD003 FD004 --fresh --demo-retrain
"""
from __future__ import annotations

import argparse
import json
import shutil
import time

import numpy as np
import pandas as pd

from healloop.agent.store import WorkOrderStore
from healloop.agent.triage import TriageAgent, replay
from healloop.config import (INCOMING_DIR, OUTPUT_DIR, PROCESSED_DIR, RAW_COLS, ROOT, SUBSETS, WORKORDER_DB,
                             ensure_dirs, load_rules, load_subset_config)
from healloop.data.ingest import load_subset, save_parquet
from healloop.mlops import drift, tracking
from healloop.mlops.retrain import current_train_path, load_gate, retrain, train_and_log


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def fresh_start() -> None:
    for p in (OUTPUT_DIR, PROCESSED_DIR, INCOMING_DIR, ROOT / "mlartifacts", ROOT / "mlruns"):
        shutil.rmtree(p, ignore_errors=True)
    (ROOT / "mlflow.db").unlink(missing_ok=True)
    ensure_dirs()


def write_raw(df: pd.DataFrame, path) -> None:
    """Write rows back in the original C-MAPSS text format (used to simulate new data arriving)."""
    df[RAW_COLS].to_csv(path, sep=" ", header=False, index=False, float_format="%.4f")


def run_subset(subset: str, demo_retrain: bool = False) -> dict:
    t0 = time.time()
    cfg = load_subset_config(subset)
    log(f"{subset}: {cfg.extra['description']}")
    train, test = load_subset(subset)
    save_parquet(train, f"raw_train_{subset}")
    save_parquet(test, f"raw_test_{subset}")

    demo = demo_retrain and subset == load_gate()["demo"]["subset"]
    if demo:
        n0 = load_gate()["demo"]["initial_engines"]
        base, later = train[train["unit"] <= n0], train[train["unit"] > n0]
        log(f"{subset}: retraining demo - champion v1 on engines 1-{n0}; {later['unit'].nunique()} engines held back")
    else:
        base, later = train, None

    if tracking.get_alias_version(subset, "champion") is None:
        base.to_parquet(current_train_path(subset), index=False)
        log(f"{subset}: training initial model on {base['unit'].nunique()} engines")
        _, m, version, _ = train_and_log(subset, base, test, kind="initial",
                                         run_name=f"{subset}-initial-{base['unit'].nunique()}eng")
        tracking.set_alias(subset, "champion", version)
        log(f"{subset}: v{version} is champion  test RMSE={m['test_rmse']:.2f}  NASA={m['test_nasa_score']:.0f}")

    if demo and later is not None and len(later):
        path = INCOMING_DIR / f"train_{subset}_batch2.txt"
        write_raw(later, path)
        log(f"{subset}: NEW DATA ARRIVED -> {path.name} ({later['unit'].nunique()} engines). Retraining...")
        rec = retrain(subset, reason="demo: new run-to-failure data arrived")
        log(f"{subset}: gate decision = {rec['decision']}")
        for c in rec["checks"]:
            log(f"    {c}")

    # ---- production path: always score with whatever the registry calls champion
    version = tracking.get_alias_version(subset, "champion")
    bundle = tracking.load_bundle(subset, "champion")
    metrics = tracking.run_metrics(subset, "champion")
    scored = bundle.score(test)
    scored.to_parquet(OUTPUT_DIR / f"scored_{subset}.parquet", index=False)
    bundle.oof_scored.to_parquet(OUTPUT_DIR / f"holdout_scored_{subset}.parquet", index=False)

    rules = load_rules()
    store = WorkOrderStore(WORKORDER_DB, rules["lifecycle"].get("webhook_url"))
    store.reset_subset(subset)
    agent = replay(scored, TriageAgent(rules, store, model_version=f"{tracking.model_name(subset)} v{version}"))
    n_orders = store.export_json(OUTPUT_DIR / f"workorders_{subset}.json", subset)
    ev = pd.DataFrame(agent.events)
    orders = pd.read_sql("SELECT severity, status, COUNT(*) n FROM workorders WHERE subset=? GROUP BY 1,2",
                         store.conn, params=(subset,))
    log(f"{subset}: agent raised {n_orders} work orders ({len(ev)} lifecycle events) for {test['unit'].nunique()} engines")

    # ---- drift: training reference vs the fleet we just scored
    ref = bundle.featurise(pd.read_parquet(current_train_path(subset)))
    cur = bundle.featurise(test)
    cols = drift.key_drift_columns(bundle.feature_cols)
    g = load_gate()["drift"]
    drep = drift.drift_report(ref, cur, cols, g["psi_alert"], g["min_drifted_features"])
    (OUTPUT_DIR / f"drift_{subset}.json").write_text(json.dumps(drep, indent=2))

    summary = {
        "subset": subset, "description": cfg.extra["description"], "champion_version": version,
        "train_engines": int(pd.read_parquet(current_train_path(subset))["unit"].nunique()),
        "test_engines": int(test["unit"].nunique()),
        "metrics": {k: round(float(v), 4) for k, v in metrics.items()},
        "workorders": orders.to_dict("records"), "n_workorders": n_orders,
        "drift": {k: drep[k] for k in ("n_features", "n_drifted", "retrain_triggered")},
        "train_info": bundle.train_info, "seconds": round(time.time() - t0, 1),
        "feature_importance": bundle.rul.feature_importance(10).round(4).to_dict(),
    }
    (OUTPUT_DIR / f"summary_{subset}.json").write_text(json.dumps(summary, indent=2, default=str))
    log(f"{subset}: done in {summary['seconds']}s")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subsets", nargs="+", default=SUBSETS)
    ap.add_argument("--fresh", action="store_true", help="wipe outputs, MLflow and data/processed first")
    ap.add_argument("--demo-retrain", action="store_true", help="show the retraining flow on FD001")
    a = ap.parse_args()
    if a.fresh:
        fresh_start()
    ensure_dirs()
    tracking.setup()
    results = [run_subset(s, a.demo_retrain) for s in a.subsets]
    from healloop.report import build_report
    build_report()
    log("ALL DONE. Dashboard: streamlit run app/dashboard.py   |   MLflow UI: mlflow ui --backend-store-uri "
        + tracking.MLFLOW_URI)
    return results


if __name__ == "__main__":
    main()

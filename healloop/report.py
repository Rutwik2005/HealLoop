"""Results report: per-subset table (results.md + results.json) and plots for the deck/video."""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from healloop.config import OUTPUT_DIR, SUBSETS  # noqa: E402

INK, ACCENT, MUTED, ORANGE = "#1f2a37", "#157fc1", "#9aa5b1", "#e86e14"


def _style(ax, title):
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color=INK)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors="#445261")
    ax.grid(alpha=0.25)


def plot_pred_vs_true(subset: str, scored: pd.DataFrame, out):
    last = scored.sort_values("cycle").groupby("unit").tail(1)
    y = np.minimum(last["rul"], 125)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.errorbar(y, last["rul_p50"], yerr=[last["rul_p50"] - last["rul_p10"], last["rul_p90"] - last["rul_p50"]],
                fmt="o", ms=4, color=ACCENT, ecolor="#b9d7ee", elinewidth=1, alpha=0.9)
    ax.plot([0, 130], [0, 130], "--", color=MUTED)
    ax.set_xlabel("True RUL (cycles, capped at 125)")
    ax.set_ylabel("Predicted RUL P50 with P10-P90 band")
    _style(ax, f"{subset}: predicted vs true RUL, official test set")
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def plot_trajectory(subset: str, hold: pd.DataFrame, out):
    unit = hold.groupby("unit")["cycle"].max().sort_values().index[len(hold["unit"].unique()) // 2]
    g = hold[hold["unit"] == unit].sort_values("cycle")
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.fill_between(g["cycle"], g["rul_p10"], g["rul_p90"], color="#cfe5f5", label="P10-P90 band")
    ax.plot(g["cycle"], np.minimum(g["rul"], 125), color=INK, lw=1.5, label="True RUL (capped)")
    ax.plot(g["cycle"], g["rul_p50"], color=ACCENT, lw=2, label="Predicted RUL P50")
    first = g[g["anomaly_persistent"] == 1]
    if len(first):
        c = first["cycle"].iloc[0]
        ax.axvline(c, color=ORANGE, ls="--", lw=1.2)
        ax.text(c + 2, 118, "first persistent anomaly", color=ORANGE, fontsize=9)
    ax.set_xlabel("Cycle")
    ax.set_ylabel("RUL (cycles)")
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    _style(ax, f"{subset}: one held-out engine, run to failure (unit {int(unit)})")
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def plot_rmse_bars(rows: list[dict], out):
    df = pd.DataFrame(rows).set_index("subset")
    cols = [("ridge_rmse", "Ridge baseline", MUTED), ("rf_rmse", "Random Forest", "#7fb3d5"),
            ("rmse", "HealLoop (LightGBM)", ACCENT)]
    x = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for i, (c, label, color) in enumerate(cols):
        vals = df[c].to_numpy()
        bars = ax.bar(x + (i - 1) * 0.26, vals, 0.26, label=label, color=color)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.3, f"{v:.1f}", ha="center", fontsize=8, color=INK)
    ax.set_xticks(x, df.index)
    ax.set_ylabel("Test RMSE (cycles, lower is better)")
    ax.set_ylim(0, df[[c for c, _, _ in cols]].to_numpy().max() * 1.25)
    ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper center")
    _style(ax, "RUL error on the official test sets")
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def build_report() -> dict:
    plots = OUTPUT_DIR / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in SUBSETS:
        p = OUTPUT_DIR / f"summary_{s}.json"
        if not p.exists():
            continue
        summ = json.loads(p.read_text())
        m = summ["metrics"]
        scored = pd.read_parquet(OUTPUT_DIR / f"scored_{s}.parquet")
        hold = pd.read_parquet(OUTPUT_DIR / f"holdout_scored_{s}.parquet")
        plot_pred_vs_true(s, scored, plots / f"pred_vs_true_{s}.png")
        plot_trajectory(s, hold, plots / f"trajectory_{s}.png")
        sev = {}
        for r in summ["workorders"]:
            sev[r["severity"]] = sev.get(r["severity"], 0) + r["n"]
        rows.append({
            "subset": s, "description": summ["description"], "train_engines": summ["train_engines"],
            "test_engines": summ["test_engines"], "champion_version": summ["champion_version"],
            "rmse": m["test_rmse"], "mae": m["test_mae"], "nasa_score": m["test_nasa_score"],
            "coverage": m["test_p10_p90_coverage"], "ridge_rmse": m.get("test_ridge_rmse", np.nan),
            "rf_rmse": m.get("test_random_forest_rmse", np.nan), "cv_rmse": m["cv_rmse"],
            "anomaly_false_alarm": m["val_anomaly_false_alarm_rate_healthy"],
            "anomaly_lead_median": m["val_anomaly_median_lead_time_cycles"],
            "agent_missed": m["agent_missed_failure_rate"], "agent_premature": m["agent_premature_order_rate"],
            "agent_lead_median": m["agent_median_rul_left_at_high_order"], "agent_review_rate": m["agent_review_rate"],
            "orders": summ["n_workorders"], "orders_by_severity": sev,
            "drifted_features": summ["drift"]["n_drifted"],
        })
    if not rows:
        return {}
    plot_rmse_bars(rows, plots / "rmse_by_subset.png")
    (OUTPUT_DIR / "results.json").write_text(json.dumps(rows, indent=2, default=str))
    lines = ["# HealLoop results\n",
             "| Subset | Engines (train/test) | Test RMSE | MAE | NASA score | P10-P90 coverage | Ridge RMSE | RF RMSE | "
             "Anomaly lead (median cycles) | Agent missed / premature | Orders |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['subset']} | {r['train_engines']}/{r['test_engines']} | {r['rmse']:.2f} | {r['mae']:.2f} | "
                     f"{r['nasa_score']:.0f} | {r['coverage']:.0%} | {r['ridge_rmse']:.2f} | {r['rf_rmse']:.2f} | "
                     f"{r['anomaly_lead_median']:.0f} | {r['agent_missed']:.0%} / {r['agent_premature']:.0%} | "
                     f"{r['orders']} |")
    (OUTPUT_DIR / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return {"rows": rows}


if __name__ == "__main__":
    build_report()

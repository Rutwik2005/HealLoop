"""HealLoop monitoring dashboard.   Run:  streamlit run app/dashboard.py"""
from __future__ import annotations

import json
import os
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from healloop.config import MLFLOW_URI, OUTPUT_DIR, PROCESSED_DIR, SENSOR_NAMES, SUBSETS, WORKORDER_DB  # noqa: E402

st.set_page_config(page_title="HealLoop - Fleet Health", layout="wide", page_icon="🛠️")
SEV_COLOR = {"CRITICAL": "#d64545", "HIGH": "#e8a33d", "MEDIUM": "#e6d15a", "LOW": "#5aa469", "-": "#cccccc"}
SEV_RANK = {"CRITICAL": 3, "HIGH": 2, "MEDIUM": 1, "LOW": 0}


# ------------------------------------------------------------------ data access
@st.cache_data(ttl=30)
def available_subsets() -> list[str]:
    return [s for s in SUBSETS if (OUTPUT_DIR / f"scored_{s}.parquet").exists()]


@st.cache_data(ttl=30)
def load_scored(subset: str) -> pd.DataFrame:
    return pd.read_parquet(OUTPUT_DIR / f"scored_{subset}.parquet")


@st.cache_data(ttl=30)
def load_raw_test(subset: str) -> pd.DataFrame:
    return pd.read_parquet(PROCESSED_DIR / f"raw_test_{subset}.parquet")


def db() -> sqlite3.Connection:
    return sqlite3.connect(WORKORDER_DB)


def load_orders(subset: str) -> pd.DataFrame:
    with db() as c:
        return pd.read_sql("SELECT * FROM workorders WHERE subset=?", c, params=(subset,))


def load_audit(subset: str) -> pd.DataFrame:
    with db() as c:
        return pd.read_sql("SELECT * FROM audit WHERE subset=? ORDER BY cycle", c, params=(subset,))


def read_json(name: str):
    p = OUTPUT_DIR / name
    return json.loads(p.read_text()) if p.exists() else None


# ------------------------------------------------------------------ sidebar
subsets = available_subsets()
if not subsets:
    st.error("No results yet. Run `make all` (or `python -m healloop.pipeline --fresh --demo-retrain`) first.")
    st.stop()
st.sidebar.title("🛠️ HealLoop")
st.sidebar.caption("Self-healing predictive maintenance · NASA C-MAPSS")
subset = st.sidebar.selectbox("Fleet (C-MAPSS subset)", subsets)
summary = read_json(f"summary_{subset}.json") or {}
st.sidebar.markdown(f"**{summary.get('description', '')}**")
st.sidebar.markdown(f"Serving model: `healloop-{subset}` **v{summary.get('champion_version', '?')}** (champion)")

scored = load_scored(subset)
orders = load_orders(subset)
audit = load_audit(subset)
max_cycle = int(scored["cycle"].max())
st.sidebar.divider()
st.sidebar.markdown("**Replay the fleet**")
as_of = st.sidebar.slider("Fleet cycle", 1, max_cycle, max_cycle,
                          help="Drag to watch the fleet degrade and the agent raise orders cycle by cycle.")

# state of every engine at the chosen cycle
upto = scored[scored["cycle"] <= as_of]
latest = upto.sort_values("cycle").groupby("unit").tail(1).set_index("unit")
ev = audit[audit["cycle"] <= as_of]
last_ev = ev.groupby("asset_id").tail(1).set_index("asset_id") if len(ev) else pd.DataFrame()
latest["asset_id"] = [f"{subset}-unit-{u:03d}" for u in latest.index]


def sev_of(asset):
    if asset in last_ev.index and last_ev.loc[asset, "event"] != "auto_closed":
        return last_ev.loc[asset, "severity"]
    return "LOW"


latest["severity"] = latest["asset_id"].map(sev_of)

tabs = st.tabs(["Fleet overview", "Engine detail", "Work orders", "Models & MLOps", "Drift", "Data quality"])

# ------------------------------------------------------------------ fleet
with tabs[0]:
    st.subheader(f"Fleet health at cycle {as_of}")
    c = st.columns(6)
    c[0].metric("Engines reporting", len(latest))
    for i, s in enumerate(["CRITICAL", "HIGH", "MEDIUM"]):
        c[i + 1].metric(s, int((latest["severity"] == s).sum()))
    open_now = orders[orders["created_cycle"] <= as_of]
    c[4].metric("Work orders raised", len(open_now))
    c[5].metric("Pending human review", int((open_now["status"] == "PENDING_REVIEW").sum()))

    view = latest.reset_index()[["unit", "cycle", "severity", "rul_p10", "rul_p50", "rul_p90",
                                 "health_index", "anomaly_score", "anomaly_persistent", "fault_hint"]]
    view = view.assign(rank=view["severity"].map(SEV_RANK)).sort_values(["rank", "rul_p10"], ascending=[False, True])
    fig = go.Figure(go.Scatter(
        x=view["health_index"], y=view["rul_p50"], mode="markers",
        marker=dict(size=10, color=[SEV_COLOR[s] for s in view["severity"]], line=dict(width=0.5, color="#333")),
        text=[f"Engine {u} · {s}" for u, s in zip(view["unit"], view["severity"])], hoverinfo="text"))
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=30, b=10), xaxis_title="Health index (0 = healthy)",
                      yaxis_title="Predicted RUL P50 (cycles)", title="Every engine: wear vs. remaining life")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(view.drop(columns="rank").round(2), use_container_width=True, hide_index=True,
                 column_config={"severity": st.column_config.TextColumn("Severity")})

# ------------------------------------------------------------------ engine
with tabs[1]:
    units = sorted(scored["unit"].unique())
    default = int(view.iloc[0]["unit"]) if len(view) else int(units[0])
    unit = st.selectbox("Engine", units, index=units.index(default))
    g = scored[(scored["unit"] == unit) & (scored["cycle"] <= as_of)].sort_values("cycle")
    raw = load_raw_test(subset)
    raw = raw[(raw["unit"] == unit) & (raw["cycle"] <= as_of)]
    left, right = st.columns(2)
    f1 = go.Figure()
    f1.add_trace(go.Scatter(x=g["cycle"], y=g["rul_p90"], line=dict(width=0), showlegend=False))
    f1.add_trace(go.Scatter(x=g["cycle"], y=g["rul_p10"], fill="tonexty", fillcolor="rgba(21,127,193,0.18)",
                            line=dict(width=0), name="P10-P90"))
    f1.add_trace(go.Scatter(x=g["cycle"], y=g["rul_p50"], line=dict(color="#157fc1", width=2), name="RUL P50"))
    if "rul" in g:
        f1.add_trace(go.Scatter(x=g["cycle"], y=np.minimum(g["rul"], 125), line=dict(color="#333", dash="dot"),
                                name="True RUL (capped)"))
    f1.update_layout(height=320, title="Remaining useful life", xaxis_title="Cycle", yaxis_title="Cycles",
                     margin=dict(l=10, r=10, t=40, b=10))
    left.plotly_chart(f1, use_container_width=True)
    f2 = go.Figure()
    an = g["anomaly_score"].where(g["cycle"] >= 20)  # engines need 20 cycles of history before they can alarm
    f2.add_trace(go.Scatter(x=g["cycle"], y=an, name="Anomaly score", line=dict(color="#e86e14")))
    f2.add_hline(y=1.0, line_dash="dash", annotation_text="threshold (healthy p99)")
    f2.add_trace(go.Scatter(x=g["cycle"], y=g["health_index"], name="Health index", yaxis="y2",
                            line=dict(color="#5a6b7b")))
    f2.update_layout(height=320, title="Anomaly score and health index", xaxis_title="Cycle",
                     yaxis2=dict(overlaying="y", side="right", title="Health index"),
                     margin=dict(l=10, r=10, t=40, b=10))
    right.plotly_chart(f2, use_container_width=True)
    top = (g["top_sensors"].iloc[-1] if len(g) else "").split(", ")
    name_to_col = {v: k for k, v in SENSOR_NAMES.items()}
    f3 = go.Figure()
    for nm in top:
        col = name_to_col.get(nm)
        if col in raw:
            v = raw[col]
            f3.add_trace(go.Scatter(x=raw["cycle"], y=(v - v.iloc[:10].mean()) / (v.std() or 1), name=nm))
    f3.update_layout(height=280, title=f"Top drifting sensors (raw, standardised): {', '.join(top)}",
                     xaxis_title="Cycle", margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(f3, use_container_width=True)
    mine = orders[orders["unit"] == unit]
    if len(mine):
        o = mine.iloc[-1].to_dict()
        st.markdown(f"**Work order {o['wo_id']}** · {o['severity']} · {o['priority']} · status **{o['status']}** · "
                    f"due by cycle {o['due_by_cycle']} · {o['fault_hint']}")
        st.json({k: o[k] for k in ("action", "rule_fired", "guards", "model_version")} |
                {"history": json.loads(o["history"])})
    else:
        st.info("No work order for this engine: the agent is monitoring only.")

# ------------------------------------------------------------------ work orders
with tabs[2]:
    st.subheader("Work orders")
    status = st.multiselect("Status", ["OPEN", "PENDING_REVIEW", "CLOSED"], default=["OPEN", "PENDING_REVIEW"])
    show = orders[orders["status"].isin(status)].copy()
    show["rank"] = show["severity"].map(SEV_RANK)
    show = show.sort_values(["rank", "due_by_cycle"], ascending=[False, True])
    st.dataframe(show[["wo_id", "severity", "priority", "status", "created_cycle", "due_by_cycle", "rul_p10",
                       "rul_p50", "fault_hint", "action", "rule_fired", "guards"]],
                 use_container_width=True, hide_index=True)
    st.markdown("#### Human review queue")
    queue = orders[orders["status"] == "PENDING_REVIEW"]
    if queue.empty:
        st.success("Nothing waiting for review.")
    for _, o in queue.head(15).iterrows():
        with st.expander(f"{o['wo_id']} · {o['severity']} · guards: {o['guards']}"):
            st.write(f"RUL P10/P50/P90 = {o['rul_p10']}/{o['rul_p50']}/{o['rul_p90']} · anomaly {o['anomaly_score']} · "
                     f"{o['fault_hint']}")
            note = st.text_input("Reviewer note", key=f"n_{o['wo_id']}")
            a, b = st.columns(2)
            if a.button("Approve", key=f"a_{o['wo_id']}"):
                with db() as c:
                    c.execute("UPDATE workorders SET status='OPEN', reviewer_note=? WHERE wo_id=?",
                              (f"approved: {note}", o["wo_id"]))
                st.rerun()
            if b.button("Override (close)", key=f"o_{o['wo_id']}"):
                with db() as c:
                    c.execute("UPDATE workorders SET status='CLOSED', reviewer_note=? WHERE wo_id=?",
                              (f"overridden: {note}", o["wo_id"]))
                st.rerun()

# ------------------------------------------------------------------ MLOps
with tabs[3]:
    st.subheader("Model registry (MLflow)")
    try:
        from mlflow.tracking import MlflowClient
        client = MlflowClient(MLFLOW_URI)
        name = f"healloop-{subset}"
        rm = client.get_registered_model(name)
        aliases = {v: k for k, v in rm.aliases.items()} if rm.aliases else {}
        rows = []
        for v in client.search_model_versions(f"name='{name}'"):
            m = client.get_run(v.run_id).data
            rows.append({"version": int(v.version), "alias": aliases.get(v.version, ""),
                         "train_engines": m.params.get("train_engines"), "kind": m.params.get("kind"),
                         "test_rmse": round(m.metrics.get("test_rmse", np.nan), 2),
                         "nasa_score": round(m.metrics.get("test_nasa_score", np.nan), 1),
                         "coverage": round(m.metrics.get("test_p10_p90_coverage", np.nan), 2),
                         "gate": m.tags.get("gate_decision", "initial")})
        st.dataframe(pd.DataFrame(rows).sort_values("version"), hide_index=True, use_container_width=True)
    except Exception as e:  # registry unreachable must not break the dashboard
        st.warning(f"MLflow registry not available: {e}")
    log = read_json("retrain_log.json") or []
    mine = [r for r in log if r["subset"] == subset]
    st.markdown("#### Retraining runs")
    if not mine:
        st.info("No retraining run yet for this subset. Drop a file named `train_<subset>_<name>.txt` into "
                "`data/incoming/` and run `make retrain` (or `make watch`).")
    for r in reversed(mine):
        st.markdown(f"**{r['time']} · {r['decision']}** · reason: {r['reason']} · new engines: {r['new_engines']} · "
                    f"v{r['champion_version']} → v{r['challenger_version']}")
        st.code("\n".join(r["checks"]))
    res = read_json("results.json")
    if res:
        st.markdown("#### Results across subsets (official test sets)")
        st.dataframe(pd.DataFrame(res).drop(columns=["orders_by_severity"]).round(3), hide_index=True,
                     use_container_width=True)
    for img in ("rmse_by_subset.png", f"pred_vs_true_{subset}.png", f"trajectory_{subset}.png"):
        p = OUTPUT_DIR / "plots" / img
        if p.exists():
            st.image(str(p))

# ------------------------------------------------------------------ drift
with tabs[4]:
    d = read_json(f"drift_{subset}.json")
    if d:
        st.subheader("Feature drift: training reference vs. current fleet")
        st.markdown(f"{d['n_drifted']} of {d['n_features']} monitored features have PSI > {d['psi_alert']}. "
                    f"Retraining trigger: **{'YES' if d['retrain_triggered'] else 'no'}**.")
        st.caption("Note: C-MAPSS test engines stop before failure, so they are on average less worn than the "
                   "run-to-failure training data. Some drift is expected for that reason alone.")
        df = pd.DataFrame(d["features"])
        fig = go.Figure(go.Bar(x=df["feature"], y=df["psi"],
                               marker_color=["#d64545" if p > d["psi_alert"] else "#157fc1" for p in df["psi"]]))
        fig.add_hline(y=d["psi_alert"], line_dash="dash")
        fig.update_layout(height=340, yaxis_title="PSI", margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(df, hide_index=True, use_container_width=True)

# ------------------------------------------------------------------ data quality
with tabs[5]:
    ti = summary.get("train_info", {})
    st.subheader("Data quality and cleaning")
    a, b, c = st.columns(3)
    a.metric("Rows validated", ti.get("validation", {}).get("rows_in", "-"))
    b.metric("Rows quarantined", ti.get("validation", {}).get("rows_quarantined", "-"))
    c.metric("Spikes clamped (Hampel)", ti.get("cleaning", {}).get("spikes_clamped", "-"))
    st.markdown(f"**Sensors kept ({len(ti.get('sensors_kept', []))}):** "
                + ", ".join(f"{s} ({SENSOR_NAMES[s]})" for s in ti.get("sensors_kept", [])))
    st.markdown("**Sensors dropped by rule:** "
                + ", ".join(f"{k} ({SENSOR_NAMES[k]}): {v}" for k, v in ti.get("sensors_dropped", {}).items()))
    st.json(ti.get("cleaning", {}))

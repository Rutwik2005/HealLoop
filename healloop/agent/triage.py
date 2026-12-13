"""Rule-based Triage Agent (no LLM).

For every engine, every cycle:
  1. propose a severity from the severity ladder (first match wins),
  2. if the severity needs action, check guard rules G1-G5 -> human review when any fires,
  3. apply the work-order lifecycle: one open order per engine, escalate at once,
     downgrade only after N quiet cycles (hysteresis), audit every change.
All thresholds come from configs/rules.yaml.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from healloop.agent.store import WorkOrderStore

RANK = {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "CRITICAL": 3}


def severity_for(r: dict, rules: dict) -> tuple[str, str]:
    s = rules["severity"]
    p10, p50, anom = r["rul_p10"], r["rul_p50"], bool(r["anomaly_persistent"])
    c = s["CRITICAL"]
    if p10 <= c["p10_max"]:
        return "CRITICAL", "SEV-CRITICAL-1 (P10 <= %g)" % c["p10_max"]
    if p50 <= c["p50_max_with_anomaly"] and anom:
        return "CRITICAL", "SEV-CRITICAL-2 (P50 <= %g + persistent anomaly)" % c["p50_max_with_anomaly"]
    h = s["HIGH"]
    if p50 <= h["p50_max"]:
        return "HIGH", "SEV-HIGH-1 (P50 <= %g)" % h["p50_max"]
    if p10 <= h["p10_max"]:
        return "HIGH", "SEV-HIGH-2 (P10 <= %g)" % h["p10_max"]
    m = s["MEDIUM"]
    if p50 <= m["p50_max"]:
        return "MEDIUM", "SEV-MEDIUM-1 (P50 <= %g)" % m["p50_max"]
    if m.get("anomaly") and anom:
        return "MEDIUM", "SEV-MEDIUM-2 (persistent anomaly)"
    return "LOW", "SEV-LOW"


def guards_for(r: dict, rules: dict) -> list[str]:
    g = rules["guards"]
    hits = []
    if g.get("G1_data_quality") and r.get("dq_flag", 0):
        hits.append("G1 data quality")
    if r.get("p50_volatility", 0) > g["G2_max_p50_volatility"] and r["rul_p10"] <= g["G2_near_danger_p10"]:
        hits.append("G2 model unsure near danger")
    if (r["anomaly_persistent"] and r["rul_p50"] > g["G3_anomaly_but_rul_p50_above"]) or \
       (r["rul_p50"] <= 30 and r.get("cycles_since_anomaly", 0) >= g["G3_low_rul_quiet_cycles"]):
        hits.append("G3 models disagree")
    if g.get("G4_unknown_regime") and r.get("unknown_regime", 0):
        hits.append("G4 unknown operating regime")
    return hits


def due_by(sev: str, r: dict, cycle: int, rules: dict) -> int | None:
    s = rules["severity"][sev]
    if sev == "CRITICAL":
        return int(cycle + s["due_within"])
    if sev in ("HIGH", "MEDIUM"):
        return int(cycle + max(s["min_due"], r["rul_p10"] - s["buffer"]))
    return None


@dataclass
class EngineState:
    order: dict | None = None
    lower_streak: int = 0
    seen_severity: str = "LOW"
    history: list = field(default_factory=list)


class TriageAgent:
    def __init__(self, rules: dict, store: WorkOrderStore | None = None, model_version: str = "unversioned"):
        self.rules = rules
        self.store = store
        self.model_version = model_version
        self.state: dict[str, EngineState] = {}
        self.events: list[dict] = []

    def _asset(self, r) -> str:
        return f"{r['subset']}-unit-{int(r['unit']):03d}"

    def _snapshot(self, wo: dict, r: dict, cycle: int) -> None:
        wo.update(updated_cycle=int(cycle), rul_p10=round(float(r["rul_p10"]), 1), rul_p50=round(float(r["rul_p50"]), 1),
                  rul_p90=round(float(r["rul_p90"]), 1), anomaly_score=round(float(r["anomaly_score"]), 3),
                  anomaly_persistent=int(r["anomaly_persistent"]), fault_hint=r.get("fault_hint", ""),
                  top_sensors=r.get("top_sensors", ""))

    def _emit(self, event: str, wo: dict, r: dict, cycle: int, rule: str) -> None:
        self.events.append({"event": event, "asset_id": wo["asset_id"], "cycle": int(cycle),
                            "severity": wo["severity"], "status": wo["status"], "rule": rule,
                            "rul_true": float(r["rul"]) if "rul" in r and r["rul"] == r["rul"] else None})
        if self.store:
            self.store.upsert(wo)
            inputs = {k: (float(r[k]) if isinstance(r[k], (int, float, np.floating, np.integer)) else r[k])
                      for k in ("rul_p10", "rul_p50", "rul_p90", "anomaly_score", "anomaly_persistent",
                                "dq_flag", "unknown_regime") if k in r}
            self.store.audit(wo["asset_id"], r["subset"], cycle, event, wo["severity"], rule, inputs, self.model_version)

    def step(self, records: list[dict], cycle: int) -> None:
        """Process one cycle for every engine that reported in it."""
        decisions = []
        for r in records:
            sev, rule = severity_for(r, self.rules)
            guards = guards_for(r, self.rules) if sev != "LOW" else []
            decisions.append((r, sev, rule, guards))
        # G5: fleet-wide spike of new CRITICALs -> likely a data/model fault, hold for review
        newly_crit = sum(1 for r, sev, _, _ in decisions
                         if sev == "CRITICAL" and self.state.get(self._asset(r), EngineState()).seen_severity != "CRITICAL")
        spike = len(decisions) >= 10 and newly_crit / len(decisions) > self.rules["guards"]["G5_fleet_critical_share"]

        for r, sev, rule, guards in decisions:
            if spike and sev == "CRITICAL":
                guards = guards + ["G5 fleet-wide CRITICAL spike"]
            asset = self._asset(r)
            st = self.state.setdefault(asset, EngineState())
            st.seen_severity = sev
            wo = st.order
            if wo is not None and wo["status"] == "CLOSED":
                st.order = wo = None          # a closed order frees the engine for a new one
            if wo is None:
                if sev == "LOW":
                    continue
                wo = {"wo_id": f"WO-{asset}-{int(cycle):04d}", "asset_id": asset, "subset": r["subset"],
                      "unit": int(r["unit"]), "created_cycle": int(cycle), "severity": sev,
                      "priority": self.rules["severity"][sev]["priority"],
                      "status": "PENDING_REVIEW" if guards else "OPEN", "action": self.rules["actions"][sev],
                      "due_by_cycle": due_by(sev, r, cycle, self.rules), "rule_fired": rule, "guards": guards,
                      "model_version": self.model_version, "history": []}
                self._snapshot(wo, r, cycle)
                wo["history"].append({"cycle": int(cycle), "event": "created", "severity": sev, "rule": rule})
                st.order, st.lower_streak = wo, 0
                self._emit("created", wo, r, cycle, rule)
                continue
            cur = wo["severity"]
            if RANK[sev] > RANK[cur]:
                wo.update(severity=sev, priority=self.rules["severity"][sev]["priority"], action=self.rules["actions"][sev],
                          due_by_cycle=due_by(sev, r, cycle, self.rules), rule_fired=rule,
                          guards=sorted(set(wo.get("guards", [])) | set(guards)))
                if guards:
                    wo["status"] = "PENDING_REVIEW"
                self._snapshot(wo, r, cycle)
                wo["history"].append({"cycle": int(cycle), "event": "escalated", "from": cur, "to": sev, "rule": rule})
                st.lower_streak = 0
                self._emit("escalated", wo, r, cycle, rule)
            elif RANK[sev] < RANK[cur]:
                st.lower_streak += 1
                if st.lower_streak >= self.rules["lifecycle"]["downgrade_after_cycles"]:
                    if sev == "LOW":
                        wo.update(status="CLOSED", rule_fired="AUTO-CLOSE (recovered for N cycles)")
                        wo["history"].append({"cycle": int(cycle), "event": "auto_closed", "from": cur})
                        event = "auto_closed"
                    else:
                        wo.update(severity=sev, priority=self.rules["severity"][sev]["priority"],
                                  action=self.rules["actions"][sev], due_by_cycle=due_by(sev, r, cycle, self.rules),
                                  rule_fired=rule)
                        wo["history"].append({"cycle": int(cycle), "event": "downgraded", "from": cur, "to": sev})
                        event = "downgraded"
                    self._snapshot(wo, r, cycle)
                    st.lower_streak = 0
                    self._emit(event, wo, r, cycle, rule)
            else:
                st.lower_streak = 0
                self._snapshot(wo, r, cycle)  # keep the latest numbers on the order, no event

    def finish(self) -> None:
        """Write the final state of every order (latest RUL snapshot) and commit."""
        if self.store:
            for st in self.state.values():
                if st.order:
                    self.store.upsert(st.order)
            self.store.commit()


def replay(scored: pd.DataFrame, agent: TriageAgent) -> TriageAgent:
    """Stream the scored fleet through the agent one cycle at a time."""
    cols = [c for c in ["unit", "cycle", "subset", "rul", "rul_p10", "rul_p50", "rul_p90", "uncertainty", "p50_volatility",
                        "anomaly_score", "anomaly_persistent", "cycles_since_anomaly", "dq_flag",
                        "unknown_regime", "fault_hint", "top_sensors"] if c in scored.columns]
    for cycle, g in scored[cols].sort_values(["cycle", "unit"]).groupby("cycle", sort=True):
        agent.step(g.to_dict("records"), int(cycle))
    agent.finish()
    return agent


def evaluate_agent(scored_rtf: pd.DataFrame, rules: dict, miss_margin: int = 10, premature_rul: int = 60) -> dict:
    """On run-to-failure engines: was each failure caught in time, and how early?"""
    agent = replay(scored_rtf, TriageAgent(rules))
    ev = pd.DataFrame(agent.events)
    units = scored_rtf["unit"].unique()
    first_high, reviewed = {}, set()
    if len(ev):
        act = ev[ev["severity"].isin(["HIGH", "CRITICAL"]) & ev["event"].isin(["created", "escalated"])]
        for a, g in act.groupby("asset_id"):
            first_high[a] = g.sort_values("cycle").iloc[0]["rul_true"]
        reviewed = set(ev.loc[ev["status"] == "PENDING_REVIEW", "asset_id"])
    subset = scored_rtf["subset"].iloc[0]
    leads = [first_high.get(f"{subset}-unit-{int(u):03d}") for u in units]
    caught = [l for l in leads if l is not None]
    missed = sum(1 for l in leads if l is None or l < miss_margin)
    premature = sum(1 for l in caught if l > premature_rul)
    n = len(units)
    return {"engines": n, "missed_failure_rate": missed / n, "premature_order_rate": premature / n,
            "median_rul_left_at_high_order": float(np.median(caught)) if caught else 0.0,
            "review_rate": len(reviewed) / n,
            "cost": 10 * missed + 1 * premature}

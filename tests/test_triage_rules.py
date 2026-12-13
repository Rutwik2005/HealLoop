"""Table-driven tests on every rule boundary of the Triage Agent."""
import pytest

from healloop.agent.triage import TriageAgent, guards_for, severity_for
from healloop.config import load_rules

RULES = load_rules()


def rec(p10, p50, p90=None, anom=0, **kw):
    r = {"unit": 1, "subset": "FD001", "rul_p10": p10, "rul_p50": p50, "rul_p90": p90 if p90 is not None else p50 + 5,
         "anomaly_score": 1.2 if anom else 0.5, "anomaly_persistent": anom, "cycles_since_anomaly": 0 if anom else 999,
         "dq_flag": 0, "unknown_regime": 0, "fault_hint": "", "top_sensors": ""}
    r["uncertainty"] = r["rul_p90"] - r["rul_p10"]
    r.update(kw)
    return r


@pytest.mark.parametrize("p10,p50,anom,expected", [
    (15, 40, 0, "CRITICAL"),   # P10 at the CRITICAL edge
    (16, 40, 0, "HIGH"),       # just above -> falls to HIGH via P10 <= 40
    (20, 30, 1, "CRITICAL"),   # P50 <= 30 with persistent anomaly
    (25, 30, 0, "HIGH"),       # same P50 without anomaly
    (41, 31, 0, "MEDIUM"),     # just outside both HIGH edges (P10 41 > 40, P50 31 > 30)
    (60, 75, 0, "MEDIUM"),     # P50 at the MEDIUM edge
    (70, 76, 0, "LOW"),
    (90, 110, 1, "MEDIUM"),    # anomaly alone -> inspection
])
def test_severity_ladder(p10, p50, anom, expected):
    assert severity_for(rec(p10, p50, anom=anom), RULES)[0] == expected


def test_guards():
    assert "G1 data quality" in guards_for(rec(20, 25, dq_flag=1), RULES)
    assert "G2 model unsure near danger" in guards_for(rec(20, 40, p50_volatility=12.5), RULES)       # 12.5 > 12, P10 20 <= 60
    assert "G2 model unsure near danger" not in guards_for(rec(20, 40, p50_volatility=12.0), RULES)  # at the edge: no fire
    assert "G2 model unsure near danger" not in guards_for(rec(61, 70, p50_volatility=15), RULES)   # volatile but P10 > 60
    assert "G2 model unsure near danger" not in guards_for(rec(20, 40, p90=90), RULES)              # wide band alone no longer fires
    assert "G3 models disagree" in guards_for(rec(90, 110, anom=1), RULES)               # anomaly, RUL healthy
    assert "G3 models disagree" in guards_for(rec(20, 28), RULES)                        # low RUL, quiet sensors
    assert "G4 unknown operating regime" in guards_for(rec(20, 25, unknown_regime=1), RULES)


def test_lifecycle_dedup_escalate_hysteresis():
    agent = TriageAgent(RULES)
    agent.step([rec(60, 70)], 1)                       # MEDIUM -> created
    agent.step([rec(60, 70)], 2)                       # same -> no new order
    agent.step([rec(30, 28, anom=1)], 3)               # -> CRITICAL, escalated in place
    events = [e["event"] for e in agent.events]
    assert events == ["created", "escalated"]
    for c in range(4, 8):                              # 4 quieter cycles: not enough to downgrade
        agent.step([rec(60, 70)], c)
    assert agent.events[-1]["event"] == "escalated"
    agent.step([rec(60, 70)], 8)                       # 5th quiet cycle -> downgrade
    assert agent.events[-1]["event"] == "downgraded"
    assert len({e["asset_id"] for e in agent.events}) == 1


def test_replay_is_deterministic():
    seq = [rec(80 - i, 90 - i, anom=int(i > 40)) for i in range(70)]
    runs = []
    for _ in range(2):
        a = TriageAgent(RULES)
        for c, r in enumerate(seq, 1):
            a.step([r], c)
        runs.append([(e["event"], e["cycle"], e["severity"]) for e in a.events])
    assert runs[0] == runs[1]

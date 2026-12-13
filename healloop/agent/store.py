"""Work-order store: SQLite (system of record), JSON export, optional webhook (CMMS stub)."""
from __future__ import annotations

import json
import sqlite3
import urllib.request
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS workorders (
  wo_id TEXT PRIMARY KEY, asset_id TEXT, subset TEXT, unit INTEGER,
  created_cycle INTEGER, updated_cycle INTEGER, severity TEXT, priority TEXT, status TEXT,
  rul_p10 REAL, rul_p50 REAL, rul_p90 REAL, anomaly_score REAL, anomaly_persistent INTEGER,
  fault_hint TEXT, top_sensors TEXT, action TEXT, due_by_cycle INTEGER,
  rule_fired TEXT, guards TEXT, model_version TEXT, history TEXT, reviewer_note TEXT
);
CREATE TABLE IF NOT EXISTS audit (
  id INTEGER PRIMARY KEY AUTOINCREMENT, asset_id TEXT, subset TEXT, cycle INTEGER,
  event TEXT, severity TEXT, rule_fired TEXT, inputs TEXT, model_version TEXT
);
"""
COLS = ["wo_id", "asset_id", "subset", "unit", "created_cycle", "updated_cycle", "severity", "priority",
        "status", "rul_p10", "rul_p50", "rul_p90", "anomaly_score", "anomaly_persistent", "fault_hint",
        "top_sensors", "action", "due_by_cycle", "rule_fired", "guards", "model_version", "history",
        "reviewer_note"]


class WorkOrderStore:
    def __init__(self, path: Path, webhook_url: str | None = None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.webhook_url = webhook_url
        self.conn = sqlite3.connect(self.path)
        self.conn.executescript(SCHEMA)

    def reset_subset(self, subset: str) -> None:
        self.conn.execute("DELETE FROM workorders WHERE subset=?", (subset,))
        self.conn.execute("DELETE FROM audit WHERE subset=?", (subset,))
        self.conn.commit()

    def upsert(self, wo: dict) -> None:
        row = {k: wo.get(k) for k in COLS}
        row["history"] = json.dumps(wo.get("history", []))
        row["guards"] = ",".join(wo.get("guards", []) or [])
        self.conn.execute(f"INSERT OR REPLACE INTO workorders ({','.join(COLS)}) VALUES ({','.join('?' * len(COLS))})",
                          [row[k] for k in COLS])
        if self.webhook_url:
            self._post(wo)

    def audit(self, asset_id, subset, cycle, event, severity, rule, inputs, model_version) -> None:
        self.conn.execute("INSERT INTO audit (asset_id, subset, cycle, event, severity, rule_fired, inputs, model_version)"
                          " VALUES (?,?,?,?,?,?,?,?)",
                          (asset_id, subset, int(cycle), event, severity, rule, json.dumps(inputs), model_version))

    def commit(self) -> None:
        self.conn.commit()

    def set_status(self, wo_id: str, status: str, note: str = "") -> None:
        self.conn.execute("UPDATE workorders SET status=?, reviewer_note=? WHERE wo_id=?", (status, note, wo_id))
        self.conn.commit()

    def export_json(self, out: Path, subset: str | None = None) -> int:
        q = "SELECT * FROM workorders" + (" WHERE subset=?" if subset else "")
        cur = self.conn.execute(q, (subset,) if subset else ())
        names = [d[0] for d in cur.description]
        rows = [dict(zip(names, r)) for r in cur.fetchall()]
        for r in rows:
            r["history"] = json.loads(r["history"] or "[]")
        Path(out).write_text(json.dumps(rows, indent=2))
        return len(rows)

    def _post(self, wo: dict) -> None:
        try:
            req = urllib.request.Request(self.webhook_url, data=json.dumps(wo, default=str).encode(),
                                         headers={"Content-Type": "application/json"}, method="POST")
            urllib.request.urlopen(req, timeout=3)
        except Exception:
            pass  # a CMMS outage must never stop the pipeline; the order is safe in SQLite

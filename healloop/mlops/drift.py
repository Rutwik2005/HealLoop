"""Feature drift monitoring: PSI and KS test between training reference and a new scoring batch."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


def psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    ref, cur = ref[np.isfinite(ref)], cur[np.isfinite(cur)]
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / max(len(ref), 1)
    c = np.histogram(cur, edges)[0] / max(len(cur), 1)
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


def drift_report(ref: pd.DataFrame, cur: pd.DataFrame, cols: list[str], psi_alert: float = 0.2,
                 min_features: int = 3) -> dict:
    rows = []
    for c in cols:
        a, b = ref[c].to_numpy(float), cur[c].to_numpy(float)
        rows.append({"feature": c, "psi": psi(a, b), "ks_pvalue": float(ks_2samp(a, b).pvalue),
                     "ref_mean": float(np.nanmean(a)), "cur_mean": float(np.nanmean(b))})
    tab = pd.DataFrame(rows).sort_values("psi", ascending=False)
    drifted = tab[tab["psi"] > psi_alert]
    return {"n_features": len(cols), "n_drifted": int(len(drifted)), "psi_alert": psi_alert,
            "retrain_triggered": bool(len(drifted) >= min_features),
            "features": tab.round(4).to_dict("records")}


def key_drift_columns(feature_cols: list[str]) -> list[str]:
    """Monitor the 10-cycle means and the health index (readable, low-noise)."""
    return [c for c in feature_cols if c.endswith("_mean10")] + ["health_index"]

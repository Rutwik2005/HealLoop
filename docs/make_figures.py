"""Extra figures for the Round 2 deck, drawn from the real C-MAPSS data and the latest run.

    python docs/make_figures.py      -> docs/figures/*.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from healloop.data.clean import Cleaner          # noqa: E402
from healloop.data.ingest import load_subset     # noqa: E402

OUT = ROOT / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
INK, MUTED, BLUE, ORANGE = "#1f2a37", "#6b7280", "#1a7cc1", "#e8711a"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(alpha=0.25)
    ax.tick_params(colors=MUTED, labelsize=9)


def regime_figure(subset="FD002", unit=1, sensor="s4", label="T50 (LPT outlet temperature)"):
    train, _ = load_subset(subset)
    cleaner = Cleaner(n_regimes=6).fit(train)
    clean = cleaner.transform(train)
    raw_u = train[train["unit"] == unit].sort_values("cycle")
    cl_u = clean[clean["unit"] == unit].sort_values("cycle")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), dpi=160)
    ax = axes[0]
    sc = ax.scatter(raw_u["cycle"], raw_u[sensor], c=cl_u["regime"].to_numpy(), cmap="tab10", s=9, vmin=0, vmax=9)
    ax.set_title(f"Before: raw {label}", loc="left", fontsize=10.5, color=INK, fontweight="bold")
    ax.set_xlabel("Cycle   (colour = one of the 6 flight conditions; they hide the wear)", fontsize=9, color=MUTED)
    ax.set_ylabel("Raw reading", fontsize=9, color=MUTED)
    style(ax)

    ax = axes[1]
    ax.plot(cl_u["cycle"], cl_u[sensor], color=BLUE, lw=1.2, label="regime z-score + spike clamp")
    smooth = cl_u[sensor].rolling(10, min_periods=1).mean()
    ax.plot(cl_u["cycle"], smooth, color=ORANGE, lw=2, label="10-cycle rolling mean")
    ax.set_title("After: normalised within each condition", loc="left", fontsize=10.5, color=INK, fontweight="bold")
    ax.set_xlabel("Cycle", fontsize=9, color=MUTED)
    ax.set_ylabel("z-score", fontsize=9, color=MUTED)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    style(ax)

    fig.suptitle(f"{subset}, engine {unit}: the same sensor, before and after cleaning", x=0.01, ha="left",
                 fontsize=11, color=INK)
    fig.tight_layout()
    path = OUT / f"regime_norm_{subset}.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


if __name__ == "__main__":
    print(regime_figure())

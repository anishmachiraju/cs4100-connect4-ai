"""Shared plotting style and helpers for the experiment scripts."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")                       # write files, never open windows
import matplotlib.pyplot as plt  # noqa: E402

from ..tournament import RESULTS_DIR, default_workers, write_csv  # noqa: E402,F401

# Categorical colors, always used in this order (colorblind-checked palette)
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
# One-hue blue ramp for ordered values (e.g. search depth), light to dark
BLUES = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
INK = "#2b2b2b"
MUTED = "#6b6b6b"
GRID = "#e4e4e4"


def style() -> None:
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "legend.frameon": False,
        "lines.linewidth": 2, "lines.markersize": 6,
    })


def save(fig, name: str) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / name
    fig.savefig(path)
    plt.close(fig)
    return path


def print_table(rows: list[dict], cols: list[str]) -> None:
    widths = {c: max(len(c), *(len(str(r[c])) for r in rows)) for c in cols}
    print("  ".join(c.ljust(widths[c]) for c in cols))
    for r in rows:
        print("  ".join(str(r[c]).ljust(widths[c]) for c in cols))

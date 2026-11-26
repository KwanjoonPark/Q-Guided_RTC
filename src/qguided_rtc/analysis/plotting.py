"""Shared figure style for analysis outputs (dataviz reference palette, light mode, static PNG/PDF)."""

from pathlib import Path

import numpy as np
import pandas as pd

# Categorical slots 1-3 of the dataviz reference palette (validated all-pairs, light mode); fixed per method order.
METHOD_COLORS = ["#257de0", "#f47230", "#00b894"]
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ_BLUE = ["#f4f8fd", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "axes.edgecolor": INK_2, "axes.labelcolor": INK, "xtick.color": INK_2, "ytick.color": INK_2,
        "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight", "pdf.fonttype": 42,
    })  # fmt: skip
    return plt


def save(fig, prefix: Path, name: str, data: pd.DataFrame) -> None:
    """Write <prefix>_<name>.png/.pdf and the exact numbers shown as <prefix>_<name>_data.csv."""
    for ext in ("png", "pdf"):
        fig.savefig(prefix.with_name(f"{prefix.name}_{name}.{ext}"))
    data.to_csv(prefix.with_name(f"{prefix.name}_{name}_data.csv"), index=False, na_rep="N/A")


def errbar(ax, x, y, lo, hi, **kwargs):
    y, lo, hi = (np.asarray(v, dtype=float) for v in (y, lo, hi))
    ax.errorbar(x, y, yerr=[y - lo, hi - y], fmt="none", ecolor=INK_2, elinewidth=1, capsize=3, capthick=1,
                zorder=3, **kwargs)  # fmt: skip

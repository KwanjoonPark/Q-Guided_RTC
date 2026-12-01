"""Presentation variant of EXP007 fig2 (success rate vs available time): execution horizons 25 and 10 only, and only
the three protocols that share the action budget: action-budget delayed sync (EXP006), naive async and RTC-Identity
(EXP007). Curves are read from the committed data of fig2 (reports/figures/EXP007_fig2_success_vs_time_budget_data.csv),
so the numbers are exactly those of the original figure; only the selection and the labels differ.

Labels: "Execution 25 / 10" for s = 25 / 10, "Synchronous" for action-budget delayed sync, "RTC" for RTC-Identity.
Colours are this figure's own (chosen by the project lead), not the protocol colours of the other EXP007 figures.

Outputs: reports/figures/EXP007_fig2_success_vs_time_budget_exec25_exec10.{png,pdf} (+ _data.csv)
Usage:  python scripts/analysis/plot_exp007_time_budget_exec25_exec10.py
"""

from pathlib import Path

import pandas as pd

import qguided_rtc
from qguided_rtc.analysis.plotting import save, style

REPO_ROOT = Path(qguided_rtc.__file__).resolve().parents[2]

HORIZONS = (25, 10)
SERIES = (  # label in this figure, colour, method name per execution horizon in the fig2 data
    ("Synchronous", "#84E291", "ds_s{s}_action_budget"),
    ("Naive async", "#E97132", "naive_s{s}_action_budget"),
    ("RTC", "#13501B", "rtcid_s{s}_action_budget"),
)


def main() -> None:
    figures = REPO_ROOT / "reports/figures"
    curve = pd.read_csv(figures / "EXP007_fig2_success_vs_time_budget_data.csv")
    plt = style()
    fig, axes = plt.subplots(1, len(HORIZONS), figsize=(6.6, 3.2), sharey=True)
    shown = []
    for ax, s in zip(axes, HORIZONS, strict=True):
        for label, color, method in SERIES:
            c = curve[curve["method"] == method.format(s=s)]
            assert len(c), f"{method.format(s=s)} is missing from the fig2 data"
            ax.plot(c["t_s"], 100 * c["success_rate"], color=color, linewidth=1.7, label=label)
            shown.append(c.assign(label=label, execution_horizon=s))
        ax.set_title(f"Execution {s}", fontsize=9)
        ax.set_xlabel("Available time T (s, 20 Hz env steps)", fontsize=8)
        ax.set_ylim(0, 100)
    axes[0].set_ylabel("Episodes successful within T (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, -0.12), ncol=len(SERIES), fontsize=7.5)
    fig.suptitle("Success rate vs available time SR(T) (recorded success times)", fontsize=9, y=1.03)
    save(fig, figures / "EXP007", "fig2_success_vs_time_budget_exec25_exec10", pd.concat(shown, ignore_index=True))
    plt.close(fig)
    print(f"[figure] {figures / 'EXP007_fig2_success_vs_time_budget_exec25_exec10.png'}")


if __name__ == "__main__":
    main()

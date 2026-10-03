"""Plot epoch_sweep CSVs: eval-set loss and Top-1 per epoch, one line per run.

The loss row is what checkpoints are picked on (lower is better); the Top-1 row
is there to confirm the pick. Each column is one eval set, and every value is
the mean over its query sizes, weighted by question count.

    python scripts/plot_sweep.py runs/cnn_full/epoch_sweep_val.csv
    python scripts/plot_sweep.py runs/a/sweep.csv runs/b/sweep.csv --labels baseline random_d4 \
        --eval-sets local_eval_g30_big local_eval_g10_big local_eval_g5_big --out docs/figures/sweep.png

CSVs written before the loss column existed still plot, Top-1 only. Labels are
in English because the training box may not have a CJK font.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

SURFACE, TEXT, TEXT2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
# Categorical slots in fixed order; a run keeps its colour across every panel.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]


def summarise(path: Path) -> pd.DataFrame:
    """One row per (epoch, eval set): metrics averaged over query sizes, weighted by n."""
    sweep = pd.read_csv(path)
    metrics = [m for m in ("loss", "top1") if m in sweep.columns]
    weighted = sweep[metrics].multiply(sweep["n"], axis=0)
    weighted[["epoch", "eval_set", "n"]] = sweep[["epoch", "eval_set", "n"]]
    totals = weighted.groupby(["epoch", "eval_set"], as_index=False).sum()
    totals[metrics] = totals[metrics].div(totals["n"], axis=0)
    return totals


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("csvs", type=Path, nargs="+", help="epoch_sweep.py outputs, one per run")
    parser.add_argument(
        "--labels", nargs="+", default=None, help="legend names; default: run directory names"
    )
    parser.add_argument(
        "--eval-sets",
        nargs="+",
        default=None,
        help="columns to plot; default: every set in the CSVs",
    )
    parser.add_argument("--out", type=Path, default=Path("runs/sweep.png"))
    args = parser.parse_args()

    if len(args.csvs) > len(SERIES):
        raise SystemExit(f"at most {len(SERIES)} runs per plot; split them across figures")
    labels = args.labels or [path.parent.name for path in args.csvs]
    if len(labels) != len(args.csvs):
        raise SystemExit("--labels needs one name per CSV")

    runs = [summarise(path) for path in args.csvs]
    eval_sets = args.eval_sets or sorted({name for run in runs for name in run["eval_set"]})
    metrics = [m for m in ("loss", "top1") if any(m in run.columns for run in runs)]
    titles = {"loss": "Eval loss (lower is better)", "top1": "Top-1 (%)"}

    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "axes.edgecolor": GRID,
            "axes.labelcolor": TEXT2,
            "axes.titlecolor": TEXT,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "axes.axisbelow": True,
            "xtick.color": TEXT2,
            "ytick.color": TEXT2,
            "lines.linewidth": 2,
            "lines.markersize": 6,
            "legend.frameon": False,
            "legend.labelcolor": TEXT2,
        }
    )
    fig, axes = plt.subplots(
        len(metrics),
        len(eval_sets),
        figsize=(5 * len(eval_sets), 3.8 * len(metrics)),
        squeeze=False,
        sharex=True,
    )
    for col, eval_set in enumerate(eval_sets):
        for row, metric in enumerate(metrics):
            ax = axes[row][col]
            for i, (run, label) in enumerate(zip(runs, labels)):
                cells = run[run["eval_set"] == eval_set].sort_values("epoch")
                if metric not in cells.columns or cells.empty:
                    continue
                values = cells[metric] * (100 if metric == "top1" else 1)
                ax.plot(cells["epoch"], values, "-o", color=SERIES[i], label=label)
                best = values.idxmin() if metric == "loss" else values.idxmax()
                ax.plot(
                    cells.at[best, "epoch"],
                    values[best],
                    "o",
                    markersize=11,
                    markerfacecolor="none",
                    markeredgecolor=TEXT,
                    markeredgewidth=1.5,
                )
            ax.set_title(f"{eval_set}: {titles[metric]}", fontsize=11)
            if row == len(metrics) - 1:
                ax.set_xlabel("epoch")
    # One legend for the figure: a run without a loss column only appears in
    # the Top-1 row, so no single panel is guaranteed to hold every run.
    handles = {}
    for ax in axes.flat:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(label, handle)
    fig.legend(handles.values(), handles.keys(), loc="upper center", ncol=len(handles))
    fig.text(0.01, 0.005, "circle = best epoch per run", fontsize=9, color=TEXT2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=110)
    print(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Compare finished runs side by side: loss curves, eval Top-1 error, attention lift.

Takes run directories and reads whatever each one holds:

* ``train.log``      training loss (every log_every steps) and validation loss
* ``sweep*.csv``     epoch_sweep.py output; the ``*_big`` eval sets at the last
                     epoch become a Top-1 error bar chart
* ``attention.csv``  attention-stats output; lift per ply bin, one panel per layer

    python scripts/plot_runs.py runs/color_both runs/color_white_late runs/color_black
    python scripts/plot_runs.py runs/a runs/b --labels baseline landing --out runs/ab.png

A run missing one of the files is only left out of that panel. Labels are in
English because the training box may not have a CJK font.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from plot_sweep import SERIES, STYLE, TEXT2, summarise

NUMBER = r"([-+\d.eE]+|nan)"
TRAIN_LINE = re.compile(rf"epoch=\d+ step=(\d+) loss={NUMBER}")
VAL_LINE = re.compile(rf"validation step=(\d+) loss={NUMBER}")
# attention-stats bins in game order; an unknown bin sorts after them.
PLY_BINS = ["0-29", "30-59", "60-99", "100-149", "150-199", "200-249", "250+"]


def read_log(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(train, validation) frames of step and loss parsed out of a train.log."""
    train, val = [], []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if match := VAL_LINE.search(line):
            val.append((int(match[1]), float(match[2])))
        elif match := TRAIN_LINE.search(line):
            train.append((int(match[1]), float(match[2])))
    columns = ["step", "loss"]
    return pd.DataFrame(train, columns=columns), pd.DataFrame(val, columns=columns)


def find_sweep(run: Path) -> Path | None:
    """The run's sweep CSV; with several, the most recently written one."""
    found = sorted(run.glob("sweep*.csv"), key=lambda path: path.stat().st_mtime)
    if len(found) > 1:
        print(f"{run}: several sweep CSVs, using {found[-1].name}")
    return found[-1] if found else None


def big_set_errors(path: Path) -> pd.Series:
    """Top-1 error per ``*_big`` eval set at the sweep's last epoch."""
    totals = summarise(path)
    totals = totals[totals["eval_set"].str.endswith("_big")]
    last = totals[totals["epoch"] == totals["epoch"].max()]
    return 1 - last.set_index("eval_set")["top1"]


def big_set_order(name: str) -> tuple[int, str]:
    """Largest gallery first (g100 before g30): the order the sets get harder in."""
    match = re.search(r"_g(\d+)_big$", name)
    return (-int(match[1]) if match else 0, name)


def ply_bin_order(name: str) -> int:
    return PLY_BINS.index(name) if name in PLY_BINS else len(PLY_BINS)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("runs", type=Path, nargs="+", help="run directories")
    parser.add_argument(
        "--labels", nargs="+", default=None, help="legend names; default: run directory names"
    )
    parser.add_argument(
        "--color",
        default="B",
        help="attention.csv colour to plot, B or W; default B, the colour the questions are",
    )
    parser.add_argument(
        "--smooth",
        type=int,
        default=50,
        help="rolling window over the logged training losses; 1 plots them raw",
    )
    parser.add_argument("--out", type=Path, default=Path("runs/runs.png"))
    args = parser.parse_args()

    if len(args.runs) > len(SERIES):
        raise SystemExit(f"at most {len(SERIES)} runs per plot; split them across figures")
    labels = args.labels or [run.name for run in args.runs]
    if len(labels) != len(args.runs):
        raise SystemExit("--labels needs one name per run")

    logs, errors, attention = {}, {}, {}
    for run, label in zip(args.runs, labels):
        if (run / "train.log").exists():
            logs[label] = read_log(run / "train.log")
        else:
            print(f"{run}: no train.log, left out of the loss curves")
        if sweep := find_sweep(run):
            errors[label] = big_set_errors(sweep)
        else:
            print(f"{run}: no sweep*.csv, left out of the Top-1 bars")
        if (run / "attention.csv").exists():
            table = pd.read_csv(run / "attention.csv")
            attention[label] = table[table["color"] == args.color]
        else:
            print(f"{run}: no attention.csv, left out of the lift curves")
    # A run keeps its colour in every panel, whichever files it has.
    colours = dict(zip(labels, SERIES))
    layers = sorted({int(layer) for table in attention.values() for layer in table["layer"]})

    plt.rcParams.update(STYLE)
    n_cols = max(len(layers), 2)
    fig = plt.figure(figsize=(4.2 * n_cols, 11.5))
    # Twice as many grid columns as layer panels, so the top row splits in half
    # whatever the layer count.
    grid = fig.add_gridspec(3, 2 * n_cols)

    # Row 1: train and validation loss on separate axes; the validation loss
    # runs on fixed ply draws without dropout and sits on its own scale.
    ax_train = fig.add_subplot(grid[0, :n_cols])
    ax_val = fig.add_subplot(grid[0, n_cols:])
    for label, (train, val) in logs.items():
        if not train.empty:
            smoothed = train["loss"].rolling(max(args.smooth, 1), min_periods=1).mean()
            ax_train.plot(train["step"], smoothed, color=colours[label])
        if not val.empty:
            # Markers only while they stay apart; a full run validates hundreds of times.
            marker = "o" if len(val) <= 40 else None
            ax_val.plot(val["step"], val["loss"], marker=marker, color=colours[label])
    window = f", rolling mean of {args.smooth} logs" if args.smooth > 1 else ""
    ax_train.set_title(f"Training loss{window}", fontsize=11)
    ax_val.set_title("Validation loss (held-out games of training players)", fontsize=11)
    for ax in (ax_train, ax_val):
        ax.set_xlabel("step")
        ax.set_ylabel("loss")

    # Row 2: Top-1 error per *_big eval set, one bar per run.
    ax_err = fig.add_subplot(grid[1, :])
    eval_sets = sorted(
        {name for series in errors.values() for name in series.index}, key=big_set_order
    )
    width = 0.8 / max(len(errors), 1)
    for i, (label, series) in enumerate(errors.items()):
        offset = (i - (len(errors) - 1) / 2) * width
        values = [series.get(name, float("nan")) * 100 for name in eval_sets]
        bars = ax_err.bar(
            [k + offset for k in range(len(eval_sets))],
            values,
            width - 0.02,
            color=colours[label],
        )
        ax_err.bar_label(bars, fmt="%.1f", fontsize=8, color=TEXT2, padding=2)
    ax_err.set_xticks(range(len(eval_sets)), eval_sets)
    ax_err.set_ylabel("Top-1 error (%)")
    ax_err.set_title(
        "Top-1 error on the *_big eval sets, last epoch (lower is better)", fontsize=11
    )
    ax_err.grid(axis="x", visible=False)

    # Row 3: attention lift per ply bin, one panel per Transformer layer.
    for col, layer in enumerate(layers):
        ax = fig.add_subplot(grid[2, 2 * col : 2 * col + 2])
        for label, table in attention.items():
            rows = table[table["layer"] == layer].sort_values(
                "ply_bin", key=lambda bins: bins.map(ply_bin_order)
            )
            ax.plot(rows["ply_bin"], rows["lift"], "-o", color=colours[label])
        ax.axhline(1.0, color=TEXT2, linewidth=1, linestyle="--")
        ax.set_title(f"Attention lift, layer {layer} ({args.color})", fontsize=11)
        ax.set_xlabel("ply bin")
        ax.tick_params(axis="x", labelrotation=45)
        if col == 0:
            ax.set_ylabel("attention share / token share")

    handles = [plt.Line2D([], [], color=colours[label], label=label) for label in labels]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles))
    fig.text(
        0.01, 0.005, "dashed line = attention in proportion to tokens", fontsize=9, color=TEXT2
    )
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=110)
    print(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Training curves written while a run is going: a CSV and a PNG next to the checkpoint.

Opening ``train.log`` and running ``scripts/plot_runs.py`` by hand works once a
run is over; this keeps ``train_curves.png`` up to date during it, so a glance
at the run directory shows whether the loss is still falling and the holdout
has turned. The same rows go to ``train_history.csv``.

A resumed run that writes into the same directory picks the CSV up and carries
on from the resumed step, so the picture stays one continuous curve.

Plotting must never cost a training run: every failure is logged as a warning
and training carries on. Labels are in English because the training box may
not have a CJK font (as in ``scripts/plot_runs.py``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from ..utils.logging import get_logger

TRAIN_COLUMNS = ["step", "epoch", "loss", "lr", "episode"]
VAL_COLUMNS = ["step", "val_loss", "val_top1"]
CURVES_PNG = "train_curves.png"
HISTORY_CSV = "train_history.csv"


@dataclass
class TrainingHistory:
    """Per-window training loss and per-validation holdout numbers of one run."""

    train: list[tuple] = field(default_factory=list)
    validation: list[tuple] = field(default_factory=list)

    def log_train(
        self, step: int, epoch: int, loss: float, lr: float, episode: float | None = None
    ) -> None:
        self.train.append((step, epoch, loss, lr, math.nan if episode is None else episode))

    def log_validation(self, step: int, loss: float, top1: float) -> None:
        self.validation.append((step, loss, top1))

    def frames(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        return (
            pd.DataFrame(self.train, columns=TRAIN_COLUMNS),
            pd.DataFrame(self.validation, columns=VAL_COLUMNS),
        )

    @classmethod
    def resume_from(cls, directory: Path, before_step: int) -> TrainingHistory:
        """Rows an earlier run left in ``directory``, up to the step this run resumes at."""
        history = cls()
        path = directory / HISTORY_CSV
        if not path.exists() or before_step <= 0:
            return history
        frame = pd.read_csv(path)
        frame = frame[frame["step"] <= before_step]
        for row in frame.itertuples(index=False):
            if row.kind == "train":
                history.train.append((row.step, row.epoch, row.loss, row.lr, row.episode))
            else:
                history.validation.append((row.step, row.val_loss, row.val_top1))
        return history

    def save(self, directory: Path, title: str = "") -> Path | None:
        """Write the CSV and redraw the PNG; return the PNG, or None if drawing failed."""
        log = get_logger()
        try:
            directory.mkdir(parents=True, exist_ok=True)
            train, validation = self.frames()
            pd.concat(
                [train.assign(kind="train"), validation.assign(kind="validation")],
                ignore_index=True,
            ).to_csv(directory / HISTORY_CSV, index=False)
            path = directory / CURVES_PNG
            plot_curves(train, validation, path, title=title)
            return path
        except Exception as error:  # noqa: BLE001 -- a plot must never stop training
            log.warning("could not write training curves to %s: %s", directory, error)
            return None


def plot_curves(train: pd.DataFrame, validation: pd.DataFrame, path: Path, title: str = "") -> None:
    """Four panels: training loss, holdout loss, holdout top-1, learning rate."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blue, orange, aqua, grey = "#2a78d6", "#eb6834", "#1baf7a", "#8a897f"
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    for ax in axes.flat:
        ax.grid(True, color="#e9e8e3", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    # Faint lines where each epoch starts, on every panel.
    if len(train):
        starts = train.groupby("epoch")["step"].min().iloc[1:]
        for ax in axes.flat:
            for step in starts:
                ax.axvline(step, color="#d6d5cf", linewidth=0.8, zorder=0)
        for epoch, step in starts.items():
            axes[0, 0].annotate(
                f"ep{epoch}",
                (step, 1),
                xycoords=("data", "axes fraction"),
                xytext=(3, -12),
                textcoords="offset points",
                fontsize=8,
                color="#8a897f",
            )

    ax = axes[0, 0]
    if len(train):
        smooth = max(1, len(train) // 50)
        ax.plot(train["step"], train["loss"], color=blue, alpha=0.25, linewidth=0.8)
        ax.plot(
            train["step"],
            train["loss"].rolling(smooth, min_periods=1).mean(),
            color=blue,
            linewidth=2,
            label="total",
        )
        if train["episode"].notna().any():
            ax.plot(
                train["step"],
                train["episode"].rolling(smooth, min_periods=1).mean(),
                color=orange,
                linewidth=2,
                label="episode part",
            )
            ax.legend(frameon=False)
    ax.set_title("Training loss", loc="left", fontweight="bold")
    ax.set_xlabel("step")

    ax = axes[0, 1]
    if len(validation):
        ax.plot(
            validation["step"],
            validation["val_loss"],
            color=orange,
            linewidth=2,
            marker="o",
            markersize=4,
        )
        best = validation.loc[validation["val_loss"].idxmin()]
        late = best["step"] > 0.7 * validation["step"].max()
        ax.annotate(
            f"best {best['val_loss']:.3f} @ step {int(best['step'])}",
            (best["step"], best["val_loss"]),
            # Below the point: it is the minimum, so nothing is drawn there.
            xytext=(0, -10),
            textcoords="offset points",
            va="top",
            ha="right" if late else "center",
            fontsize=9,
            color="#52514e",
        )
    ax.set_title("Holdout loss (training players' unseen games)", loc="left", fontweight="bold")
    ax.set_xlabel("step")

    ax = axes[1, 0]
    if len(validation):
        ax.plot(
            validation["step"],
            validation["val_top1"] * 100,
            color=aqua,
            linewidth=2,
            marker="o",
            markersize=4,
        )
        ax.yaxis.set_major_formatter(lambda value, _: f"{value:.0f}%")
    ax.set_title("Holdout top-1", loc="left", fontweight="bold")
    ax.set_xlabel("step")

    ax = axes[1, 1]
    if len(train):
        ax.plot(train["step"], train["lr"], color=grey, linewidth=2)
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
    ax.set_title("Learning rate", loc="left", fontweight="bold")
    ax.set_xlabel("step")

    fig.suptitle(title or "training curves", x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.text(
        0.01,
        0.005,
        "Holdout games come from training players, so these say nothing about unseen candidates;"
        " pick checkpoints with scripts/epoch_sweep.py.",
        fontsize=8,
        color="#52514e",
    )
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.png")
    fig.savefig(tmp, dpi=120)
    plt.close(fig)
    tmp.replace(path)  # never leave a half-written PNG for someone looking mid-run

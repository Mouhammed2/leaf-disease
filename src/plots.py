"""
src/plots.py
============

Small matplotlib helpers shared by ``train.py`` and ``evaluate.py``:
training curves and confusion-matrix plots.  Kept separate so the training
script stays focused on training.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")            # headless: write PNGs, never open a window
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def plot_training_history(history: Dict[str, List[float]], out_path: str | Path,
                          phase1_epochs: Optional[int] = None,
                          title: str = "Training history") -> None:
    """
    Plot loss / accuracy / top-3 accuracy for both training phases.

    ``history`` is a dict of metric -> list of values (the concatenation of the
    phase-1 and phase-2 histories).  A dashed vertical line marks the switch to
    fine-tuning so the reader can see whether phase 2 actually helped.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    keys = set(history.keys())
    panels: List[tuple] = []
    if {"loss", "val_loss"} <= keys:
        panels.append(("loss", "val_loss", "Loss"))
    if {"accuracy", "val_accuracy"} <= keys:
        panels.append(("accuracy", "val_accuracy", "Accuracy"))
    if {"top3_accuracy", "val_top3_accuracy"} <= keys:
        panels.append(("top3_accuracy", "val_top3_accuracy", "Top-3 accuracy"))

    if not panels:
        return

    fig, axes = plt.subplots(1, len(panels), figsize=(6 * len(panels), 4.5))
    if len(panels) == 1:
        axes = [axes]

    for ax, (tr_key, va_key, label) in zip(axes, panels):
        epochs = range(1, len(history[tr_key]) + 1)
        ax.plot(epochs, history[tr_key], label="train", linewidth=2)
        ax.plot(epochs, history[va_key], label="val", linewidth=2)
        if phase1_epochs:
            ax.axvline(phase1_epochs + 0.5, color="grey", linestyle="--",
                       linewidth=1)
            ax.text(phase1_epochs + 0.6, ax.get_ylim()[0], " fine-tune",
                    color="grey", fontsize=8, va="bottom")
        ax.set_xlabel("epoch")
        ax.set_ylabel(label)
        ax.set_title(label)
        ax.grid(alpha=0.3)
        ax.legend()

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[plot] training curves -> {out_path}")


def plot_confusion_matrix(cm: np.ndarray, class_names: Sequence[str],
                          out_path: str | Path, normalize: bool = False,
                          title: Optional[str] = None) -> None:
    """Save a seaborn heat-map of the confusion matrix."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        cm = np.divide(cm, np.maximum(row_sums, 1e-9))
        fmt = ".2f"
        if title is None:
            title = "Normalized confusion matrix"
    else:
        fmt = "d"
        if title is None:
            title = "Confusion matrix"

    n = len(class_names)
    fig, ax = plt.subplots(figsize=(max(8, n * 0.7), max(7, n * 0.6)))
    sns.heatmap(cm, annot=(n <= 20), fmt=fmt, cmap="Blues",
                xticklabels=class_names, yticklabels=class_names,
                square=True, cbar=True, ax=ax,
                annot_kws={"size": 7} if n <= 20 else None)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=8)
    plt.setp(ax.get_yticklabels(), fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[plot] confusion matrix -> {out_path}")


def plot_per_class_metrics(report: Dict[str, Dict[str, float]],
                           out_path: str | Path) -> None:
    """Bar chart of per-class precision / recall / F1 from a classification report."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # keep only the per-class rows (drop accuracy / macro avg / weighted avg)
    classes = [k for k, v in report.items() if isinstance(v, dict) and "f1-score" in v]
    if not classes:
        return

    precision = [report[c]["precision"] for c in classes]
    recall = [report[c]["recall"] for c in classes]
    f1 = [report[c]["f1-score"] for c in classes]

    y = np.arange(len(classes))
    height = 0.26
    fig, ax = plt.subplots(figsize=(10, max(5, len(classes) * 0.5)))
    ax.barh(y - height, precision, height, label="precision")
    ax.barh(y, recall, height, label="recall")
    ax.barh(y + height, f1, height, label="F1")
    ax.set_yticks(y)
    ax.set_yticklabels(classes, fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_xlabel("score")
    ax.set_title("Per-class precision / recall / F1")
    ax.legend()
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[plot] per-class metrics -> {out_path}")

#!/usr/bin/env python3
"""
src/train.py
============

Two-phase transfer-learning trainer for the 15-class plant-leaf task.

Phase 1 - frozen backbone
    The ImageNet backbone is frozen; only the new head (GAP -> Dropout ->
    softmax) is trained with a normal learning rate (default 1e-3).

Phase 2 - fine-tuning
    The top ``--unfreeze-layers`` backbone layers are unfrozen (BatchNorm stays
    frozen) and trained with a much smaller learning rate (default 1e-4) so the
    high-level features adapt gently to leaf photos.

Usage
-----
    python src/train.py --data-dir data/prepared
    python src/train.py --data-dir data/prepared --epochs 20 --finetune-epochs 15 \
        --batch-size 64 --lr 1e-3 --finetune-lr 1e-4

Everything important is configurable through argparse (see ``--help``).
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List

# make `import src....` work whether we run `python src/train.py` or `-m src.train`
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import tensorflow as tf
from tensorflow import keras

from src.config import (CLASS_NAMES, DEFAULT_IMG_SIZE, NUM_CLASSES,
                        save_class_names)
from src import dataset as ds
from src import model as model_utils
from src import plots


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
def set_seed(seed: int, deterministic: bool = False) -> None:
    """Seed python / numpy / tensorflow so runs are repeatable."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    keras.utils.set_random_seed(seed)
    if deterministic:
        # Forces deterministic kernels. Can be slower and a few ops have no
        # deterministic implementation, so it is opt-in via --deterministic.
        tf.config.experimental.enable_op_determinism()


# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------
def build_callbacks(args: argparse.Namespace, run_dir: Path, tag: str,
                    monitor: str, mode: str
                    ) -> tuple[List[keras.callbacks.Callback], Path]:
    """EarlyStopping + ReduceLROnPlateau + ModelCheckpoint (+ CSV log)."""
    ckpt_path = run_dir / f"{tag}_best.keras"
    callbacks: List[keras.callbacks.Callback] = [
        keras.callbacks.ModelCheckpoint(
            filepath=str(ckpt_path),
            monitor=monitor, mode=mode,
            save_best_only=True, verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor=monitor, mode=mode,
            patience=args.patience, restore_best_weights=True,
            min_delta=args.min_delta, verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", mode="min",
            factor=args.lr_factor, patience=args.lr_patience,
            min_lr=args.min_lr, verbose=1,
        ),
    ]
    if args.csv_log:
        callbacks.append(keras.callbacks.CSVLogger(str(run_dir / f"{tag}_log.csv"),
                                                   append=False))
    return callbacks, ckpt_path


def merge_history(*histories: keras.callbacks.History) -> Dict[str, List[float]]:
    """Concatenate the per-epoch metric lists of several fit() calls."""
    merged: Dict[str, List[float]] = {}
    for h in histories:
        for k, v in h.history.items():
            merged.setdefault(k, []).extend([float(x) for x in v])
    return merged


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train the 15-class plant-leaf-disease classifier.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # data / split
    p.add_argument("--data-dir", default=str(_PROJECT_ROOT / "data" / "prepared"),
                   help="folder produced by data/download_data.py")
    p.add_argument("--output-dir", default=str(_PROJECT_ROOT / "outputs"),
                   help="where models, logs and plots are written")
    p.add_argument("--train-ratio", type=float, default=0.70)
    p.add_argument("--val-ratio", type=float, default=0.15)
    p.add_argument("--test-ratio", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42, help="split + init seed")
    p.add_argument("--max-per-class", type=int, default=0,
                   help="cap images per class (0 = all) for quick smoke tests")

    # model
    p.add_argument("--img-size", type=int, default=DEFAULT_IMG_SIZE)
    p.add_argument("--dropout", type=float, default=0.30)
    p.add_argument("--dense-units", type=int, default=0,
                   help="optional extra hidden Dense in the head (0 = none)")
    p.add_argument("--weights", choices=["imagenet", "none"], default="imagenet",
                   help="'none' trains the backbone from scratch (offline/smoke)")
    p.add_argument("--mixed-precision", action="store_true",
                   help="use float16 compute on GPU (ignored on CPU)")

    # optimisation
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=15, help="phase-1 epochs (frozen)")
    p.add_argument("--finetune-epochs", type=int, default=10,
                   help="phase-2 epochs (fine-tuning)")
    p.add_argument("--lr", type=float, default=1e-3, help="phase-1 learning rate")
    p.add_argument("--finetune-lr", type=float, default=1e-4,
                   help="phase-2 learning rate (much smaller!)")
    p.add_argument("--unfreeze-layers", type=int, default=40,
                   help="number of top backbone layers to fine-tune (<0 = all)")
    p.add_argument("--no-freeze-bn", action="store_true",
                   help="also let BatchNorm layers update during fine-tuning")
    p.add_argument("--label-smoothing", type=float, default=0.05)

    # augmentation
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--rotation", type=float, default=0.05, help="fraction of 2*pi")
    p.add_argument("--zoom", type=float, default=0.10)
    p.add_argument("--brightness", type=float, default=0.20)
    p.add_argument("--contrast", type=float, default=0.20)
    p.add_argument("--vertical-flip", action="store_true")

    # imbalance + callbacks
    p.add_argument("--no-class-weights", action="store_true",
                   help="disable inverse-frequency class weighting")
    p.add_argument("--monitor", default="val_accuracy",
                   help="quantity for checkpoint/early-stopping")
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--min-delta", type=float, default=1e-4)
    p.add_argument("--lr-patience", type=int, default=3)
    p.add_argument("--lr-factor", type=float, default=0.5)
    p.add_argument("--min-lr", type=float, default=1e-6)
    p.add_argument("--csv-log", action="store_true", default=True)
    p.add_argument("--no-csv-log", dest="csv_log", action="store_false")

    # pipeline
    p.add_argument("--cache", action="store_true",
                   help="cache decoded images in RAM (small datasets only)")
    p.add_argument("--num-workers", type=int, default=0,
                   help="reserved: tf.data handles parallelism internally")
    p.add_argument("--deterministic", action="store_true",
                   help="force deterministic ops (slower, for exact reproducibility)")
    return p.parse_args(argv)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(argv: List[str] | None = None) -> None:
    args = parse_args(argv)
    set_seed(args.seed, deterministic=args.deterministic)

    if args.mixed_precision:
        keras.mixed_precision.set_global_policy("mixed_float16")
        print("[setup] mixed precision enabled (effective on GPU)")

    run_dir = Path(args.output_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    # ---- data ----
    print(f"[data] scanning {args.data_dir}")
    splits, class_names = ds.make_splits(
        args.data_dir, args.train_ratio, args.val_ratio, args.test_ratio,
        seed=args.seed, max_per_class=args.max_per_class,
    )
    num_classes = len(class_names)

    for name in ("train", "val", "test"):
        p, y = splits[name]
        print(f"[data] {name:<5}: {len(p):>7,} images "
              f"({len(np.unique(y))} classes present)")

    # persist the exact split so runs are auditable
    (run_dir / "splits.json").write_text(json.dumps(
        {k: {"paths": v[0], "labels": [int(x) for x in v[1]]}
         for k, v in splits.items()}, indent=2), encoding="utf-8")
    save_class_names(class_names, run_dir / "class_names.json")

    train_paths, train_labels = splits["train"]
    val_paths, val_labels = splits["val"]

    # ---- class weights (imbalance) ----
    class_weights = None
    if not args.no_class_weights:
        class_weights = ds.compute_class_weights(train_labels, num_classes)
        print("[data] class weights:",
              {class_names[k]: round(v, 3) for k, v in sorted(class_weights.items())})

    # ---- pipelines ----
    augmenter = ds.build_augmentation(
        rotation=args.rotation, zoom=args.zoom, brightness=args.brightness,
        contrast=args.contrast, vertical_flip=args.vertical_flip,
        seed=args.seed, augment=not args.no_augment,
    )
    train_ds = ds.build_dataset(
        train_paths, train_labels, args.img_size, args.batch_size,
        training=True, shuffle=True, augmenter=augmenter, cache=args.cache,
        seed=args.seed, class_weights=class_weights,
    )
    val_ds = ds.build_dataset(
        val_paths, val_labels, args.img_size, args.batch_size,
        training=False, shuffle=False, augmenter=None, cache=args.cache,
        seed=args.seed,
    )

    # ---- model ----
    model, base = model_utils.build_model(
        img_size=args.img_size, num_classes=num_classes, dropout=args.dropout,
        dense_units=args.dense_units,
        weights=None if args.weights == "none" else "imagenet",
    )
    trainable, total = model_utils.count_trainable(model)
    print(f"[model] EfficientNetB2 + head | trainable {trainable:,} / total {total:,}")
    model_utils.compile_model(model, learning_rate=args.lr,
                              label_smoothing=args.label_smoothing)

    mode = "min" if "loss" in args.monitor else "max"

    # ================= PHASE 1 : frozen backbone =================
    print("\n" + "=" * 70)
    print(f"PHASE 1 - training the head (frozen backbone), lr={args.lr}")
    print("=" * 70)
    phase1_callbacks, phase1_ckpt = build_callbacks(
        args, run_dir, "phase1", args.monitor, mode)
    t0 = time.time()
    history1 = model.fit(
        train_ds, validation_data=val_ds,
        epochs=args.epochs, callbacks=phase1_callbacks, verbose=1,
        shuffle=False,   # the tf.data pipeline already shuffles; silences a Keras warning
    )
    phase1_time = time.time() - t0
    print(f"[phase1] done in {phase1_time/60:.1f} min")

    # ================= PHASE 2 : fine-tuning =================
    print("\n" + "=" * 70)
    print(f"PHASE 2 - fine-tuning top layers, lr={args.finetune_lr}")
    print("=" * 70)
    model_utils.set_fine_tuning(
        base, num_unfreeze=args.unfreeze_layers,
        freeze_batchnorm=not args.no_freeze_bn,
    )
    trainable, total = model_utils.count_trainable(model)
    print(f"[model] trainable now {trainable:,} / total {total:,}")
    model_utils.compile_model(model, learning_rate=args.finetune_lr,
                              label_smoothing=args.label_smoothing)

    phase2_callbacks, phase2_ckpt = build_callbacks(
        args, run_dir, "phase2", args.monitor, mode)
    t1 = time.time()
    history2 = model.fit(
        train_ds, validation_data=val_ds,
        epochs=args.finetune_epochs, callbacks=phase2_callbacks, verbose=1,
        shuffle=False,
    )
    phase2_time = time.time() - t1
    print(f"[phase2] done in {phase2_time/60:.1f} min")

    # ---- keep whichever phase ended up best ----
    def _best(history: keras.callbacks.History) -> float:
        vals = history.history.get(args.monitor, [])
        return (min(vals) if mode == "min" else max(vals)) if vals else float("-inf")

    best1, best2 = _best(history1), _best(history2)
    final_path = run_dir / "best_model.keras"
    if phase1_ckpt.exists() and best1 >= best2:
        shutil.copy2(phase1_ckpt, final_path)
        print(f"[save] phase 1 was best ({args.monitor}={best1:.4f}) -> {final_path}")
    elif phase2_ckpt.exists():
        shutil.copy2(phase2_ckpt, final_path)
        print(f"[save] phase 2 was best ({args.monitor}={best2:.4f}) -> {final_path}")
    else:
        model.save(final_path)
        print(f"[save] fallback: saved current model -> {final_path}")

    # ---- history + plots + config ----
    history = merge_history(history1, history2)
    (run_dir / "history.json").write_text(json.dumps(history, indent=2),
                                          encoding="utf-8")
    plots.plot_training_history(history, run_dir / "training_curves.png",
                                phase1_epochs=len(history1.epoch))

    config = vars(args).copy()
    config.update({
        "num_classes": num_classes,
        "class_names": class_names,
        "train_size": len(train_paths),
        "val_size": len(val_paths),
        "test_size": len(splits["test"][0]),
        "phase1_seconds": round(phase1_time, 1),
        "phase2_seconds": round(phase2_time, 1),
        "best_phase1": best1,
        "best_phase2": best2,
        "class_weights": class_weights,
    })
    (run_dir / "train_config.json").write_text(json.dumps(config, indent=2),
                                               encoding="utf-8")

    print("\n[done] artifacts in", run_dir.resolve())
    print(f"  model      : {final_path}")
    print(f"  curves     : {run_dir / 'training_curves.png'}")
    print(f"  classes    : {run_dir / 'class_names.json'}")
    print(f"  next step  : python src/evaluate.py --data-dir {args.data_dir}")


if __name__ == "__main__":
    main()

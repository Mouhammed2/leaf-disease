#!/usr/bin/env python3
"""
src/evaluate.py
===============

Evaluate a trained model on the held-out **test** split and produce the
artifacts a report needs:

    * overall accuracy and top-3 accuracy
    * per-class precision / recall / F1  (text + JSON + bar chart)
    * confusion matrix (counts and row-normalised) as PNGs
    * training curves (redrawn from outputs/history.json, if present)
    * a per-image predictions CSV

The test split is rebuilt with the exact same ratios and seed that training
used, so it is guaranteed to be the data the model never saw.

Usage
-----
    python src/evaluate.py --data-dir data/prepared
    python src/evaluate.py --model outputs/best_model.keras --split test
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, top_k_accuracy_score)

from src.config import CLASS_NAMES, DEFAULT_IMG_SIZE, load_class_names
from src import dataset as ds
from src import model as model_utils
from src import plots


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Evaluate the plant-leaf-disease model on a data split.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--model", default=str(_PROJECT_ROOT / "outputs" / "best_model.keras"))
    p.add_argument("--class-names", default=None,
                   help="JSON class order (default: next to the model)")
    p.add_argument("--data-dir", default=str(_PROJECT_ROOT / "data" / "prepared"))
    p.add_argument("--split", choices=["train", "val", "test"], default="test")
    p.add_argument("--output-dir", default=None,
                   help="default: <model dir>/evaluation")
    p.add_argument("--img-size", type=int, default=None,
                   help="override; default taken from the model input shape")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--train-ratio", type=float, default=0.70)
    p.add_argument("--val-ratio", type=float, default=0.15)
    p.add_argument("--test-ratio", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-per-class", type=int, default=0)
    p.add_argument("--ignore-saved-splits", action="store_true",
                   help="rebuild the split from ratios/seed even if the model "
                        "folder contains splits.json from training")
    p.add_argument("--save-predictions", action="store_true", default=True)
    p.add_argument("--no-save-predictions", dest="save_predictions",
                   action="store_false")
    return p.parse_args(argv)


def _predict(model: tf.keras.Model, test_ds: tf.data.Dataset
             ) -> tuple[np.ndarray, np.ndarray]:
    """Return (y_true, probabilities) with order preserved."""
    probs = model.predict(test_ds, verbose=1)
    y_true = np.concatenate([y.numpy() for _, y in test_ds], axis=0)
    # the dataset must not drop/duplicate rows
    n = min(len(y_true), len(probs))
    return y_true[:n].astype(np.int32), np.asarray(probs[:n])


def main(argv: List[str] | None = None) -> None:
    args = parse_args(argv)

    model_path = Path(args.model)
    out_dir = Path(args.output_dir) if args.output_dir else model_path.parent / "evaluation"
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- class order ----
    cn_path = Path(args.class_names) if args.class_names else model_path.parent / "class_names.json"
    class_names = load_class_names(cn_path) if cn_path.exists() else list(CLASS_NAMES)
    print(f"[eval] {len(class_names)} classes from {cn_path if cn_path.exists() else 'config default'}")

    # ---- model ----
    model = model_utils.load_trained_model(str(model_path))
    img_size = args.img_size or int(model.input_shape[1]) or DEFAULT_IMG_SIZE
    print(f"[eval] loaded {model_path} (input {img_size}x{img_size})")

    # ---- data ----
    # Prefer the EXACT split written by train.py.  Rebuilding it from
    # ratios/seed is only equivalent when the same --max-per-class was used,
    # so using the saved file removes a whole class of "wrong test set" bugs.
    splits_path = model_path.parent / "splits.json"
    if splits_path.exists() and not args.ignore_saved_splits:
        saved = json.loads(splits_path.read_text(encoding="utf-8"))
        if args.split not in saved:
            raise SystemExit(f"'{args.split}' not in {splits_path}")
        paths = saved[args.split]["paths"]
        labels = np.asarray(saved[args.split]["labels"], dtype=np.int32)
        print(f"[eval] using the exact split saved at training time ({splits_path})")
    else:
        splits, _ = ds.make_splits(
            args.data_dir, args.train_ratio, args.val_ratio, args.test_ratio,
            seed=args.seed, class_names=class_names, max_per_class=args.max_per_class,
        )
        paths, labels = splits[args.split]
        print(f"[eval] rebuilt split from ratios/seed "
              f"(max_per_class={args.max_per_class})")

    print(f"[eval] split='{args.split}' with {len(paths):,} images")
    if len(paths) == 0:
        raise SystemExit(f"The '{args.split}' split is empty - check your ratios.")

    test_ds = ds.build_dataset(
        paths, labels, img_size, args.batch_size,
        training=False, shuffle=False, augmenter=None, seed=args.seed,
    )

    # ---- predictions ----
    y_true, probs = _predict(model, test_ds)
    y_pred = np.argmax(probs, axis=1)

    acc = float(accuracy_score(y_true, y_pred))
    try:
        top3 = float(top_k_accuracy_score(y_true, probs, k=3,
                                          labels=list(range(len(class_names)))))
    except Exception:
        top3 = float("nan")

    print("\n" + "=" * 60)
    print(f"Accuracy      : {acc:.4f}")
    print(f"Top-3 accuracy: {top3:.4f}")
    print("=" * 60)

    # ---- per-class report ----
    report_str = classification_report(
        y_true, y_pred, labels=list(range(len(class_names))),
        target_names=class_names, digits=4, zero_division=0,
    )
    report_dict = classification_report(
        y_true, y_pred, labels=list(range(len(class_names))),
        target_names=class_names, output_dict=True, zero_division=0,
    )
    print("\n" + report_str)
    (out_dir / "classification_report.txt").write_text(report_str, encoding="utf-8")
    (out_dir / "classification_report.json").write_text(
        json.dumps(report_dict, indent=2), encoding="utf-8")

    # ---- confusion matrices ----
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    plots.plot_confusion_matrix(cm, class_names, out_dir / "confusion_matrix.png",
                                normalize=False)
    plots.plot_confusion_matrix(cm, class_names,
                                out_dir / "confusion_matrix_normalized.png",
                                normalize=True)
    plots.plot_per_class_metrics(report_dict, out_dir / "per_class_metrics.png")

    # ---- training curves (if history.json is available) ----
    hist_path = model_path.parent / "history.json"
    if hist_path.exists():
        history = json.loads(hist_path.read_text(encoding="utf-8"))
        p1 = json.loads((model_path.parent / "train_config.json").read_text(
            encoding="utf-8")).get("epochs") if (model_path.parent / "train_config.json").exists() else None
        plots.plot_training_history(history, out_dir / "training_curves.png",
                                    phase1_epochs=p1)
    else:
        print(f"[eval] no history.json next to the model, skipping training curves")

    # ---- per-image predictions ----
    if args.save_predictions:
        top_idx = np.argsort(-probs, axis=1)[:, :3]
        df = pd.DataFrame({
            "path": paths[:len(y_true)],
            "true_index": y_true,
            "true_label": [class_names[i] for i in y_true],
            "pred_index": y_pred,
            "pred_label": [class_names[i] for i in y_pred],
            "confidence": probs[np.arange(len(y_pred)), y_pred],
            "correct": (y_pred == y_true),
            "top1": [class_names[i] for i in top_idx[:, 0]],
            "top2": [class_names[i] for i in top_idx[:, 1]],
            "top3": [class_names[i] for i in top_idx[:, 2]],
        })
        csv_path = out_dir / "predictions.csv"
        df.to_csv(csv_path, index=False)
        print(f"[eval] per-image predictions -> {csv_path}")

    metrics = {
        "model": str(model_path),
        "split": args.split,
        "n_samples": int(len(y_true)),
        "accuracy": acc,
        "top3_accuracy": top3,
        "macro_f1": float(report_dict["macro avg"]["f1-score"]),
        "weighted_f1": float(report_dict["weighted avg"]["f1-score"]),
        "per_class": {c: report_dict[c] for c in class_names},
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2),
                                          encoding="utf-8")
    print(f"[eval] summary -> {out_dir / 'metrics.json'}")
    print(f"[eval] artifacts in {out_dir.resolve()}")


if __name__ == "__main__":
    main()

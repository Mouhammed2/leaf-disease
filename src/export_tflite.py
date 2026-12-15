#!/usr/bin/env python3
"""
src/export_tflite.py
====================

Convert the trained Keras model to TensorFlow Lite so it can run on a phone
or a Raspberry Pi.

Modes
-----
    float16    half-precision weights, dynamic range quantisation.
               ~2x smaller, tiny accuracy loss.  Good default.
    dynamic    full-precision weights, dynamic-range quantisation.
               Smallest accuracy loss, modest size saving.
    int8       full integer quantisation.  ~4x smaller and fastest on CPU,
               but needs a *representative dataset* (a few hundred training
               images) to calibrate the activation ranges.

Usage
-----
    python src/export_tflite.py --model outputs/best_model.keras
    python src/export_tflite.py --model outputs/best_model.keras --mode int8 \
        --data-dir data/prepared --num-calibration 300
"""
from __future__ import annotations

import argparse
import contextlib
import io
import sys
from pathlib import Path
from typing import List

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import tensorflow as tf

from src.config import DEFAULT_IMG_SIZE
from src import dataset as ds
from src import model as model_utils


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Export the trained model to TFLite.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--model", default=str(_PROJECT_ROOT / "outputs" / "best_model.keras"))
    p.add_argument("--output", default=None,
                   help="output .tflite path (default: alongside the model)")
    p.add_argument("--mode", choices=["float16", "dynamic", "int8"], default="float16")
    p.add_argument("--data-dir", default=str(_PROJECT_ROOT / "data" / "prepared"),
                   help="needed for int8 representative calibration")
    p.add_argument("--num-calibration", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--noisy", dest="quiet", action="store_false", default=True,
                   help="show the converter's SavedModel signature dump")
    return p.parse_args(argv)


def _representative_dataset(data_dir: str, img_size: int, n: int, seed: int):
    """Yield batches of real training images for int8 calibration."""
    splits, _ = ds.make_splits(data_dir, 0.7, 0.15, 0.15, seed=seed)
    paths = splits["train"][0]
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(paths), size=min(n, len(paths)), replace=False)

    def gen():
        for p in (paths[i] for i in pick):
            img = ds.load_image(tf.constant(p), img_size).numpy()
            yield [img[np.newaxis, ...].astype(np.float32)]

    return gen


def main(argv: List[str] | None = None) -> None:
    args = parse_args(argv)
    model_path = Path(args.model)
    out_path = Path(args.output) if args.output else model_path.with_suffix(".tflite")

    model = model_utils.load_trained_model(str(model_path))
    img_size = int(model.input_shape[1]) or DEFAULT_IMG_SIZE
    converter = tf.lite.TFLiteConverter.from_keras_model(model)

    if args.mode == "float16":
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float16]
    elif args.mode == "dynamic":
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
    elif args.mode == "int8":
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.representative_dataset = _representative_dataset(
            args.data_dir, img_size, args.num_calibration, args.seed)
        # keep float I/O so callers can pass [0,255] photos and read softmax
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type = tf.float32
        converter.inference_output_type = tf.float32

    print(f"[tflite] converting ({args.mode}) ...")
    # The converter prints a huge SavedModel signature dump; keep it quiet
    # unless the user explicitly wants it.
    if args.quiet:
        with contextlib.redirect_stdout(io.StringIO()):
            tflite_model = converter.convert()
    else:
        tflite_model = converter.convert()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(tflite_model)

    size_mb = out_path.stat().st_size / 1e6
    print(f"[tflite] wrote {out_path}  ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
src/predict.py
==============

Classify a single leaf photo and print the top-k predictions with confidence
and the inference time.

Usage
-----
    python src/predict.py path/to/leaf.jpg
    python src/predict.py leaf.jpg --model outputs/best_model.keras --top-k 3
    python src/predict.py leaf.jpg --json          # machine-readable output
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
from PIL import Image

from src.config import CLASS_NAMES, DEFAULT_IMG_SIZE, display_name, load_class_names
from src import model as model_utils


def load_and_preprocess(image_path: str | Path, img_size: int) -> np.ndarray:
    """
    Load an image and turn it into a model-ready batch.

    IMPORTANT: pixels stay in ``[0, 255]`` as float32 - EfficientNetB2 applies
    its own normalisation internally.  Resizing with PIL's LANCZOS gives a
    cleaner result than the nearest-neighbour default.
    """
    img = Image.open(image_path).convert("RGB")
    img = img.resize((img_size, img_size), Image.Resampling.LANCZOS)
    arr = np.asarray(img, dtype=np.float32)      # (H, W, 3) in [0, 255]
    return np.expand_dims(arr, axis=0)           # add the batch dimension


def predict_topk(model, img_batch: np.ndarray, class_names: List[str], top_k: int
                 ) -> List[Tuple[str, float]]:
    """Run the model and return [(label, probability), ...] sorted descending."""
    probs = model.predict(img_batch, verbose=0)[0]
    order = np.argsort(-probs)[:top_k]
    return [(class_names[int(i)], float(probs[int(i)])) for i in order]


def resolve_class_names(args: argparse.Namespace) -> List[str]:
    path = Path(args.class_names) if args.class_names else Path(args.model).parent / "class_names.json"
    if path.exists():
        return load_class_names(path)
    print(f"[predict][warn] class_names.json not found at {path}; "
          f"using the built-in 15-class order", file=sys.stderr)
    return list(CLASS_NAMES)


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Predict the disease of a single leaf image.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("image", help="path to the leaf photo (jpg/png/...)")
    p.add_argument("--model", default=str(_PROJECT_ROOT / "outputs" / "best_model.keras"))
    p.add_argument("--class-names", default=None)
    p.add_argument("--img-size", type=int, default=None)
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--runs", type=int, default=5,
                   help="timed repeats (the first run is a warm-up, not counted)")
    p.add_argument("--json", action="store_true", help="print JSON only")
    return p.parse_args(argv)


def main(argv: List[str] | None = None) -> None:
    args = parse_args(argv)

    if not Path(args.image).is_file():
        raise SystemExit(f"Image not found: {args.image}")

    class_names = resolve_class_names(args)
    model = model_utils.load_trained_model(args.model)
    img_size = args.img_size or int(model.input_shape[1]) or DEFAULT_IMG_SIZE

    batch = load_and_preprocess(args.image, img_size)

    # warm-up (first call includes graph tracing / lazy allocations)
    _ = model.predict(batch, verbose=0)

    times: List[float] = []
    top: List[Tuple[str, float]] = []
    for _ in range(max(1, args.runs)):
        t0 = time.perf_counter()
        top = predict_topk(model, batch, class_names, args.top_k)
        times.append((time.perf_counter() - t0) * 1000.0)   # ms

    mean_ms = float(np.mean(times))
    result = {
        "image": str(Path(args.image).resolve()),
        "model": str(Path(args.model).resolve()),
        "img_size": img_size,
        "inference_ms_mean": round(mean_ms, 2),
        "inference_ms_min": round(float(np.min(times)), 2),
        "fps": round(1000.0 / mean_ms, 1) if mean_ms > 0 else None,
        "predictions": [
            {"label": label, "display": display_name(label),
             "confidence": round(conf, 4)}
            for label, conf in top
        ],
    }

    if args.json:
        print(json.dumps(result, indent=2))
        return

    print("=" * 58)
    print(f"Image      : {result['image']}")
    print(f"Model      : {Path(args.model).name}  ({img_size}x{img_size})")
    print(f"Inference  : {mean_ms:.1f} ms/image  (~{result['fps']} img/s)")
    print("-" * 58)
    for rank, (label, conf) in enumerate(top, 1):
        bar = "#" * int(round(conf * 30))
        print(f"  {rank}. {display_name(label):<28} {conf * 100:5.1f}%  {bar}")
    print("=" * 58)
    print(f"Prediction : {display_name(top[0][0])}  ({top[0][1] * 100:.1f}% confident)")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
scripts/make_fake_dataset.py
============================

Generate a tiny *synthetic* dataset that mimics the PlantVillage folder layout
(including the messy folder names, the grayscale variant and one out-of-scope
crop).  It exists only to smoke-test the pipeline end to end without
downloading ~2 GB:

    python scripts/make_fake_dataset.py --out-dir data/raw_smoke --per-class 24

The images are simple garbage (random blobs tinted per class) - they are NOT
meant to produce a good model, only to prove that every script runs.
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

from PIL import Image

_PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Raw folder names exactly as they appear in the PlantVillage download, plus
# two folders we expect the prepare step to skip.
FAKE_FOLDERS = {
    # tomato (10)
    "Tomato___Bacterial_spot": (200, 60, 60),
    "Tomato___Early_blight": (60, 200, 60),
    "Tomato___Late_blight": (60, 60, 200),
    "Tomato___Leaf_Mold": (200, 200, 60),
    "Tomato___Septoria_leaf_spot": (200, 60, 200),
    "Tomato___Spider_mites Two-spotted_spider_mite": (60, 200, 200),
    "Tomato___Target_Spot": (150, 100, 50),
    "Tomato___Tomato_mosaic_virus": (100, 150, 50),
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": (220, 220, 100),
    "Tomato___healthy": (50, 120, 50),
    # potato (3)
    "Potato___Early_blight": (120, 60, 30),
    "Potato___Late_blight": (30, 60, 120),
    "Potato___healthy": (60, 120, 60),
    # pepper (2)
    "Pepper__bell___Bacterial_spot": (180, 90, 90),
    "Pepper__bell___healthy": (90, 140, 90),
    # out of scope -> must be skipped
    "Corn_(maize)___Common_rust_": (255, 255, 0),
}


def make_image(base_color, size: int, rng: random.Random) -> Image.Image:
    """A noisy patch of colour so classes are (weakly) separable."""
    px = bytearray()
    r, g, b = base_color
    for _ in range(size * size):
        jitter = rng.randint(-40, 40)
        px += bytes((
            max(0, min(255, r + jitter)),
            max(0, min(255, g + jitter)),
            max(0, min(255, b + jitter)),
        ))
    return Image.frombytes("RGB", (size, size), bytes(px))


def main() -> None:
    ap = argparse.ArgumentParser(description="Create a tiny fake PlantVillage tree.")
    ap.add_argument("--out-dir", default=str(_PROJECT_ROOT / "data" / "raw_smoke"))
    ap.add_argument("--per-class", type=int, default=24)
    ap.add_argument("--size", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    color_root = Path(args.out_dir) / "PlantVillage" / "color"
    gray_root = Path(args.out_dir) / "PlantVillage" / "grayscale"

    for folder, color in FAKE_FOLDERS.items():
        cdir = color_root / folder
        cdir.mkdir(parents=True, exist_ok=True)
        for i in range(args.per_class):
            img = make_image(color, args.size, rng)
            img.save(cdir / f"leaf_{i:03d}.jpg", quality=85)
        # a grayscale copy that the prepare step should ignore
        gdir = gray_root / folder
        gdir.mkdir(parents=True, exist_ok=True)
        make_image(color, args.size, rng).convert("L").save(gdir / "leaf_000.jpg")

    print(f"[fake] wrote {len(FAKE_FOLDERS)} folders x {args.per_class} images "
          f"to {color_root.resolve()}")
    print(f"[fake] (plus {len(FAKE_FOLDERS)} grayscale folders that must be ignored)")


if __name__ == "__main__":
    main()

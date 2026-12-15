#!/usr/bin/env python3
"""
data/download_data.py
=====================

Download the PlantVillage dataset and build a clean, 15-class folder layout
that the rest of the project can consume.

The script does three things:

    1. GET the data  - from Kaggle, from a direct URL/ZIP, from the upstream
       GitHub mirror, or from a folder you already downloaded (`--source local`).
    2. PREPARE it    - walk the extracted tree, keep only the 15 classes we
       care about (mapping messy folder names to clean labels), and rebuild
       the images as ``data/prepared/<Clean_Label>/<image>.jpg``.
    3. REPORT        - print how many images each class has.

Examples
--------
    # Kaggle (needs the `kaggle` CLI + ~/.kaggle/kaggle.json)
    python data/download_data.py --source kaggle --dataset abdallahalidev/plantvillage-dataset

    # No account needed: the upstream GitHub mirror (~2 GB zip)
    python data/download_data.py --source github

    # You already have it unpacked somewhere
    python data/download_data.py --source local --root /data/PlantVillage

    # Small subset, useful for a quick smoke test
    python data/download_data.py --source local --root /data/PlantVillage --max-per-class 60

By default images are *symlinked* into ``data/prepared`` (instant, no extra
disk). Pass ``--copy`` if you need real files (e.g. to move the folder to
another machine or to a cloud bucket).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple
from urllib.request import urlretrieve

# make `from src.config import ...` work no matter where we run from
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import (  # noqa: E402  (import after sys.path tweak)
    CLASS_NAMES,
    IMAGE_EXTS,
    SKIP_DIR_KEYWORDS,
    map_folder_to_label,
)

# A couple of well-known mirrors of the colour PlantVillage images.
PLANTVILLAGE_KAGGLE_SLUG = "abdallahalidev/plantvillage-dataset"
PLANTVILLAGE_GITHUB_ZIP = (
    "https://github.com/spMohanty/PlantVillage-Dataset/archive/refs/heads/master.zip"
)


# ---------------------------------------------------------------------------
# 1. Download
# ---------------------------------------------------------------------------
def _download(url: str, dest: Path) -> Path:
    """Download ``url`` to ``dest`` with a simple percentage progress print."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[download] already present: {dest}")
        return dest

    def _hook(block_num: int, block_size: int, total_size: int) -> None:
        if total_size <= 0:
            return
        done = min(block_num * block_size, total_size)
        pct = 100.0 * done / total_size
        sys.stdout.write(f"\r[download] {dest.name}: {pct:5.1f}% "
                         f"({done / 1e6:,.0f}/{total_size / 1e6:,.0f} MB)")
        sys.stdout.flush()

    print(f"[download] {url}")
    urlretrieve(url, dest, reporthook=_hook)
    sys.stdout.write("\n")
    return dest


def _extract_zips(raw_dir: Path) -> None:
    """Unzip every .zip sitting directly inside ``raw_dir``."""
    for zf in sorted(raw_dir.glob("*.zip")):
        # sanity check: keep the archive only if it really looks like a zip
        if not zipfile.is_zipfile(zf):
            continue
        marker = raw_dir / f".extracted_{zf.stem}"
        if marker.exists():
            print(f"[extract] already extracted: {zf.name}")
            continue
        print(f"[extract] {zf.name} ...")
        with zipfile.ZipFile(zf) as z:
            z.extractall(raw_dir)
        marker.touch()


def fetch_data(args: argparse.Namespace) -> Path:
    """Return the folder that contains the raw PlantVillage images."""
    raw_dir = Path(args.raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    if args.source == "local":
        root = Path(args.root).expanduser().resolve()
        if not root.exists():
            raise SystemExit(f"--root does not exist: {root}")
        print(f"[source] using local folder: {root}")
        return root

    if args.source == "kaggle":
        slug = args.dataset
        # `kaggle` is an optional dependency; give a friendly message if missing.
        from shutil import which
        if which("kaggle") is None:
            raise SystemExit(
                "The `kaggle` CLI was not found.\n"
                "  pip install kaggle\n"
                "then create ~/.kaggle/kaggle.json with your API token.\n"
                "Or use `--source github` / `--source local` instead."
            )
        print(f"[source] downloading Kaggle dataset '{slug}' ...")
        rc = os.system(
            f'kaggle datasets download -d {slug} -p "{raw_dir}" --unzip'
        )
        if rc != 0:
            raise SystemExit("kaggle download failed (see message above).")
        return raw_dir

    if args.source == "github":
        zip_path = raw_dir / "plantvillage-github.zip"
        _download(args.url or PLANTVILLAGE_GITHUB_ZIP, zip_path)
        _extract_zips(raw_dir)
        return raw_dir

    if args.source == "url":
        if not args.url:
            raise SystemExit("--source url requires --url https://.../data.zip")
        zip_path = raw_dir / Path(args.url).name
        _download(args.url, zip_path)
        _extract_zips(raw_dir)
        return raw_dir

    raise SystemExit(f"unknown --source {args.source!r}")


# ---------------------------------------------------------------------------
# 2. Prepare (discover -> map -> link/copy)
# ---------------------------------------------------------------------------
def _is_skipped_dir(path_part: str, include_non_color: bool) -> bool:
    if include_non_color:
        return False
    low = path_part.lower()
    return any(k in low for k in SKIP_DIR_KEYWORDS)


def discover_images(raw_root: Path, include_non_color: bool = False
                    ) -> Tuple[Dict[str, List[Path]], Dict[str, int]]:
    """
    Walk ``raw_root`` and collect image files grouped by clean class label.

    Returns ``(label -> [paths], unmatched_folder_name -> image_count)``.
    """
    per_label: Dict[str, List[Path]] = defaultdict(list)
    unmatched: Dict[str, int] = defaultdict(int)

    for dirpath, dirnames, filenames in os.walk(raw_root):
        # prune variant folders (grayscale / segmented / ...) in place
        dirnames[:] = [d for d in dirnames
                       if not _is_skipped_dir(d, include_non_color)]

        current = Path(dirpath)
        if any(_is_skipped_dir(p, include_non_color) for p in current.parts):
            continue

        images = [f for f in filenames if Path(f).suffix.lower() in IMAGE_EXTS]
        if not images:
            continue

        label = map_folder_to_label(current.name)
        if label is None:
            unmatched[current.name] += len(images)
            continue
        for name in images:
            per_label[label].append(current / name)

    return per_label, unmatched


def materialize(per_label: Dict[str, List[Path]], out_dir: Path,
                copy: bool = False, overwrite: bool = False,
                max_per_class: int = 0, seed: int = 0) -> Dict[str, int]:
    """Create ``out_dir/<label>/...`` as symlinks (or copies) of the images."""
    out_dir = Path(out_dir)
    if overwrite and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    counts: Dict[str, int] = {}

    for label in CLASS_NAMES:
        files = sorted(per_label.get(label, []))
        if max_per_class and len(files) > max_per_class:
            files = rng.sample(files, max_per_class)
            files.sort()

        class_dir = out_dir / label
        class_dir.mkdir(parents=True, exist_ok=True)

        for i, src in enumerate(files):
            dest = class_dir / f"{i:06d}_{src.name}"
            if dest.exists() or dest.is_symlink():
                continue
            if copy:
                shutil.copy2(src, dest)
            else:
                os.symlink(src.resolve(), dest)

        counts[label] = len(files)

    return counts


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Download + prepare the 15-class PlantVillage subset.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--source", choices=["kaggle", "github", "url", "local"],
                   default="kaggle", help="where to get the data from")
    p.add_argument("--dataset", default=PLANTVILLAGE_KAGGLE_SLUG,
                   help="Kaggle dataset slug (only for --source kaggle)")
    p.add_argument("--url", default=None,
                   help="direct dataset ZIP url (only for --source url/github)")
    p.add_argument("--root", default=None,
                   help="existing dataset folder (only for --source local)")
    p.add_argument("--raw-dir", default=str(ROOT / "data" / "raw"),
                   help="where downloads / extraction happen")
    p.add_argument("--out-dir", default=str(ROOT / "data" / "prepared"),
                   help="where the clean 15-class layout is written")
    p.add_argument("--copy", action="store_true",
                   help="copy images instead of symlinking them")
    p.add_argument("--overwrite", action="store_true",
                   help="wipe --out-dir before writing")
    p.add_argument("--include-non-color", action="store_true",
                   help="also use the grayscale/segmented variants")
    p.add_argument("--max-per-class", type=int, default=0,
                   help="keep at most N images per class (0 = all); handy for smoke tests")
    p.add_argument("--seed", type=int, default=0, help="RNG seed for --max-per-class sampling")
    return p.parse_args(argv)


def main(argv: List[str] | None = None) -> None:
    args = parse_args(argv)
    raw_root = fetch_data(args)

    print(f"[scan] looking for images under {raw_root} ...")
    per_label, unmatched = discover_images(raw_root, args.include_non_color)

    total_found = sum(len(v) for v in per_label.values())
    if total_found == 0:
        raise SystemExit(
            "No matching images found.\n"
            "Check that the dataset actually contains the PlantVillage "
            "'Tomato___...' style folders, and try --include-non-color."
        )

    counts = materialize(
        per_label,
        out_dir=Path(args.out_dir),
        copy=args.copy,
        overwrite=args.overwrite,
        max_per_class=args.max_per_class,
        seed=args.seed,
    )

    # ---- report ----
    print("\n[prepared] images per class")
    print("-" * 44)
    for label in CLASS_NAMES:
        print(f"  {label:<28} {counts.get(label, 0):>8,}")
    print("-" * 44)
    print(f"  {'TOTAL':<28} {sum(counts.values()):>8,}")
    print(f"  output folder: {Path(args.out_dir).resolve()}")

    if unmatched:
        print("\n[skipped] folders outside our 15 classes")
        for name, n in sorted(unmatched.items(), key=lambda kv: -kv[1])[:20]:
            print(f"  {name:<40} {n:>8,}")

    info = {
        "source": args.source,
        "raw_root": str(raw_root),
        "out_dir": str(Path(args.out_dir).resolve()),
        "class_names": CLASS_NAMES,
        "counts": counts,
        "total": int(sum(counts.values())),
        "skipped_folders": {k: int(v) for k, v in unmatched.items()},
    }
    (Path(args.out_dir) / "dataset_info.json").write_text(
        json.dumps(info, indent=2), encoding="utf-8"
    )
    print(f"\n[done] wrote {Path(args.out_dir) / 'dataset_info.json'}")

    missing = [c for c in CLASS_NAMES if counts.get(c, 0) == 0]
    if missing:
        print("\n[warn] these classes have ZERO images: " + ", ".join(missing))


if __name__ == "__main__":
    main()

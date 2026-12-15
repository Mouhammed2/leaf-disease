"""
src/dataset.py
==============

Everything that turns a folder of JPEGs into ready-to-train ``tf.data``
pipelines:

    list_dataset        scan ``data/prepared`` -> (paths, int labels, class names)
    stratified_split    seed-fixed train/val/test split that keeps class ratios
    build_dataset       tf.data pipeline: decode -> resize -> [augment] -> batch
    compute_class_weights  inverse-frequency weights for imbalanced classes

Concept refresher for students
-----------------------------
* A **dataset** is just a list of ``(image_path, label)`` pairs.  We split that
  list ourselves (instead of letting Keras do it) so the exact same split can
  be reproduced later by ``evaluate.py`` from the same seed.
* **Stratified** means every split keeps the same *proportion* of each class as
  the full dataset.  Without it, a small class could end up with almost no
  examples in the validation set.
* The images are fed to the network as plain ``float32`` pixels in ``[0, 255]``.
  EfficientNetB2 already contains its own normalisation layer, so we must NOT
  apply ``preprocess_input`` ourselves (that would normalise twice).
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from .config import IMAGE_EXTS

AUTOTUNE = tf.data.AUTOTUNE


# ---------------------------------------------------------------------------
# Scanning the prepared folder
# ---------------------------------------------------------------------------
def list_dataset(data_dir: str | Path,
                 class_names: Optional[Sequence[str]] = None
                 ) -> Tuple[List[str], np.ndarray, List[str]]:
    """
    Collect every image under ``data_dir``.

    The label of an image is the *index* of its class folder.  Class folders
    are read in sorted order (or in the explicit order of ``class_names`` when
    given), which is what keeps training and inference consistent.
    """
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise FileNotFoundError(
            f"Dataset folder not found: {data_dir}\n"
            "Run `python data/download_data.py ...` first."
        )

    if class_names is None:
        class_names = sorted(d.name for d in data_dir.iterdir() if d.is_dir())
    class_names = list(class_names)

    paths: List[str] = []
    labels: List[int] = []
    for idx, name in enumerate(class_names):
        class_dir = data_dir / name
        if not class_dir.is_dir():
            continue
        for f in sorted(class_dir.iterdir()):
            if f.suffix.lower() in IMAGE_EXTS and f.is_file():
                paths.append(str(f))
                labels.append(idx)

    if not paths:
        raise RuntimeError(f"No images found inside {data_dir}")

    return paths, np.asarray(labels, dtype=np.int32), class_names


def dataset_counts(labels: Sequence[int], class_names: Sequence[str]) -> Dict[str, int]:
    """Human-readable count of images per class."""
    labels = np.asarray(labels)
    return {name: int((labels == i).sum()) for i, name in enumerate(class_names)}


# ---------------------------------------------------------------------------
# Stratified splitting
# ---------------------------------------------------------------------------
def stratified_split(paths: Sequence[str], labels: np.ndarray,
                     train_ratio: float = 0.70, val_ratio: float = 0.15,
                     test_ratio: float = 0.15, seed: int = 42
                     ) -> Dict[str, Tuple[List[str], np.ndarray]]:
    """
    Split ``paths``/``labels`` into train/val/test while preserving the class
    distribution, using a fixed ``seed`` so the split is reproducible.

    Works by splitting off the test set first, then carving the validation set
    out of what remains (that is why ``val_ratio`` is converted to a fraction
    *of the remainder*).
    """
    total = train_ratio + val_ratio + test_ratio
    if not math.isclose(total, 1.0, abs_tol=1e-6):
        # silently re-normalise so the caller can pass e.g. 7/1.5/1.5
        train_ratio, val_ratio, test_ratio = (
            train_ratio / total, val_ratio / total, test_ratio / total,
        )

    paths = np.asarray(paths)
    labels = np.asarray(labels)

    # stratify needs at least 2 samples of every class
    min_count = int(np.bincount(labels).min()) if len(labels) else 0
    strat_a = labels if min_count >= 2 else None
    if strat_a is None:
        print("[split][warn] a class has <2 images -> falling back to a "
              "non-stratified split")

    x_tmp, x_test, y_tmp, y_test = train_test_split(
        paths, labels, test_size=test_ratio, random_state=seed,
        stratify=strat_a, shuffle=True,
    )

    val_fraction_of_remainder = val_ratio / (train_ratio + val_ratio)
    min_count_tmp = int(np.bincount(y_tmp).min()) if len(y_tmp) else 0
    strat_b = y_tmp if min_count_tmp >= 2 else None

    x_train, x_val, y_train, y_val = train_test_split(
        x_tmp, y_tmp, test_size=val_fraction_of_remainder, random_state=seed,
        stratify=strat_b, shuffle=True,
    )

    return {
        "train": (list(x_train), y_train.astype(np.int32)),
        "val": (list(x_val), y_val.astype(np.int32)),
        "test": (list(x_test), y_test.astype(np.int32)),
    }


# ---------------------------------------------------------------------------
# tf.data pipeline
# ---------------------------------------------------------------------------
def load_image(path: tf.Tensor, img_size: int) -> tf.Tensor:
    """Read + decode + resize -> float32 tensor in [0, 255]."""
    raw = tf.io.read_file(path)
    # decode_image handles jpg/png/bmp/gif; expand_animations=False -> single frame
    img = tf.io.decode_image(raw, channels=3, expand_animations=False)
    img = tf.image.resize(img, [img_size, img_size], method="bilinear")
    img = tf.cast(img, tf.float32)
    img.set_shape([img_size, img_size, 3])
    return img


def build_augmentation(rotation: float = 0.05, zoom: float = 0.10,
                       brightness: float = 0.20, contrast: float = 0.20,
                       horizontal_flip: bool = True, vertical_flip: bool = False,
                       seed: Optional[int] = None,
                       augment: bool = True) -> Optional[tf.keras.Sequential]:
    """
    Build the augmentation stack.

    These Keras layers are *identity* at inference time (``training=False``),
    so they are only ever placed on the training pipeline.

    Parameters carry the same meaning as the Keras docs:
        rotation    fraction of 2*pi (0.05 -> +-18 degrees)
        zoom        fraction (0.10 -> up to 10% zoom)
        brightness  fraction of the 0-255 range
        contrast    fraction (>0)
    """
    if not augment:
        return None

    layers: List[tf.keras.layers.Layer] = []
    if horizontal_flip:
        layers.append(tf.keras.layers.RandomFlip("horizontal", seed=seed))
    if vertical_flip:
        layers.append(tf.keras.layers.RandomFlip("vertical", seed=seed))
    if rotation and rotation > 0:
        # fill_mode="reflect" avoids the black corners a plain zero-fill would add
        layers.append(tf.keras.layers.RandomRotation(rotation, fill_mode="reflect", seed=seed))
    if zoom and zoom > 0:
        layers.append(tf.keras.layers.RandomZoom(zoom, fill_mode="reflect", seed=seed))
    if brightness and brightness > 0:
        layers.append(tf.keras.layers.RandomBrightness(brightness, seed=seed))
    if contrast and contrast > 0:
        layers.append(tf.keras.layers.RandomContrast(contrast, seed=seed))

    if not layers:
        return None
    return tf.keras.Sequential(layers, name="augmentation")


def build_dataset(paths: Sequence[str], labels: Sequence[int], img_size: int,
                  batch_size: int, training: bool = False, shuffle: bool = False,
                  augmenter: Optional[tf.keras.Sequential] = None,
                  cache: bool = False, seed: int = 42,
                  drop_remainder: bool = False,
                  class_weights: Optional[Dict[int, float]] = None
                  ) -> tf.data.Dataset:
    """
    Wrap a list of images into a batched ``tf.data.Dataset``.

    Yields ``(images, labels)``, or ``(images, labels, sample_weights)`` when
    ``class_weights`` is given.  Attaching a per-sample weight lets us handle
    class imbalance even though Keras' ``class_weight`` argument is not
    supported for ``tf.data`` inputs in every version - we just fold the weight
    into the pipeline instead.

    ``shuffle`` is only True for training.  ``augmenter`` (if given) is applied
    *after* the optional cache, so random transforms happen every epoch while
    the (expensive) JPEG decode happens only once.
    """
    labels = [int(v) for v in labels]
    ds = tf.data.Dataset.from_tensor_slices((list(paths), labels))

    if shuffle:
        buffer = min(len(paths), 8192)
        ds = ds.shuffle(buffer_size=buffer, seed=seed, reshuffle_each_iteration=True)

    ds = ds.map(lambda p, y: (load_image(p, img_size), y),
                num_parallel_calls=AUTOTUNE)

    if cache:
        ds = ds.cache()

    if augmenter is not None:
        # `training=True` activates the random transforms
        ds = ds.map(lambda x, y: (augmenter(x, training=True), y),
                    num_parallel_calls=AUTOTUNE)

    ds = ds.batch(batch_size, drop_remainder=drop_remainder)

    if class_weights:
        ds = ds.map(_attach_sample_weights(class_weights),
                    num_parallel_calls=AUTOTUNE, deterministic=False)

    ds = ds.prefetch(AUTOTUNE)
    return ds


def _attach_sample_weights(class_weights: Dict[int, float]):
    """Return a map fn that appends ``weight(class)`` to each ``(x, y)`` batch."""
    keys = np.asarray(sorted(class_weights.keys()), dtype=np.int64)
    values = np.asarray([class_weights[int(k)] for k in keys], dtype=np.float32)
    table = tf.lookup.StaticHashTable(
        tf.lookup.KeyValueTensorInitializer(tf.constant(keys), tf.constant(values)),
        default_value=1.0,
    )

    def _add(x, y):
        w = table.lookup(tf.cast(y, tf.int64))
        return x, y, w

    return _add


# ---------------------------------------------------------------------------
# Class weights (imbalance handling)
# ---------------------------------------------------------------------------
def compute_class_weights(labels: Sequence[int], num_classes: int
                          ) -> Dict[int, float]:
    """
    Inverse-frequency class weights:

        weight_c = total / (num_classes * count_c)

    A rare class gets a larger weight, so its contribution to the loss is not
    drowned out by the big classes.  We turn these into per-sample weights in
    ``build_dataset`` (see ``_attach_sample_weights``).
    """
    labels = np.asarray(labels)
    present = np.unique(labels)
    weights = compute_class_weight("balanced", classes=present, y=labels)
    return {int(c): float(w) for c, w in zip(present, weights)}


def subsample_per_class(paths: Sequence[str], labels: np.ndarray,
                        max_per_class: int, seed: int = 42
                        ) -> Tuple[List[str], np.ndarray]:
    """
    Keep at most ``max_per_class`` images per class (stratified subsample).

    Used by ``--max-per-class`` to make fast smoke tests.  ``max_per_class <= 0``
    returns the input unchanged.
    """
    if not max_per_class or max_per_class <= 0:
        return list(paths), np.asarray(labels)

    paths = np.asarray(paths)
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)

    keep_idx: List[int] = []
    for cls in np.unique(labels):
        idx = np.flatnonzero(labels == cls)
        if len(idx) > max_per_class:
            idx = rng.choice(idx, size=max_per_class, replace=False)
        keep_idx.extend(sorted(int(i) for i in idx))

    keep_idx = np.asarray(sorted(keep_idx))
    return list(paths[keep_idx]), labels[keep_idx].astype(np.int32)


def make_splits(data_dir: str | Path, train_ratio: float, val_ratio: float,
                test_ratio: float, seed: int = 42,
                class_names: Optional[Sequence[str]] = None,
                max_per_class: int = 0
                ) -> Tuple[Dict[str, Tuple[List[str], np.ndarray]], List[str]]:
    """
    One-call helper that ``train.py``, ``evaluate.py`` and ``export_tflite.py``
    all use, so they are guaranteed to rebuild the *same* split from the same
    seed.  Returns ``(splits, class_names)``.
    """
    paths, labels, found_names = list_dataset(data_dir, class_names)
    if class_names is not None and list(found_names) != list(class_names):
        raise ValueError(
            f"Class folders in {data_dir} do not match the expected list.\n"
            f"  expected: {list(class_names)}\n  found:    {found_names}"
        )

    splits = stratified_split(paths, labels, train_ratio, val_ratio,
                              test_ratio, seed=seed)

    if max_per_class and max_per_class > 0:
        for i, key in enumerate(["train", "val", "test"]):
            p, y = splits[key]
            splits[key] = subsample_per_class(p, y, max_per_class, seed=seed + i)

    return splits, list(found_names)

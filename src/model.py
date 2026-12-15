"""
src/model.py
============

Build the transfer-learning model: a frozen ImageNet EfficientNetB2 backbone
plus a small classification head.

Transfer learning in one paragraph
----------------------------------
EfficientNetB2, trained on 1.2M ImageNet photos, has already learned to detect
edges, textures and object parts.  Leaf diseases are exactly that kind of
low-level pattern, so instead of training a CNN from scratch we *reuse* those
filters:

    Phase 1  - keep the whole backbone frozen and only train the new head.
               This lets the head adapt to 15 classes without destroying the
               pretrained features.
    Phase 2  - unfreeze the top few backbone blocks and fine-tune them with a
               much smaller learning rate, so the high-level features specialise
               to leaves without forgetting what they knew.

Note on preprocessing: ``keras.applications.EfficientNetB2`` ships with its own
normalisation (``include_preprocessing=True``) and expects raw pixels in
``[0, 255]``.  We therefore feed it un-normalised images and do NOT call
``preprocess_input``.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import tensorflow as tf
from tensorflow import keras

from .config import DEFAULT_IMG_SIZE, NUM_CLASSES


def build_model(img_size: int = DEFAULT_IMG_SIZE,
                num_classes: int = NUM_CLASSES,
                dropout: float = 0.30,
                dense_units: int = 0,
                weights: Optional[str] = "imagenet",
                name: str = "leaf_disease_effnetb2"
                ) -> Tuple[keras.Model, keras.Model]:
    """
    Create the model.

    Architecture (exactly the requested head):

        Input (260, 260, 3)  [0-255 float]
          -> EfficientNetB2 backbone (frozen, ImageNet weights)
          -> GlobalAveragePooling2D      # collapse HxW into one vector per channel
          -> Dropout(dropout)            # regularisation
          -> [optional Dense(dense_units, relu) + Dropout]
          -> Dense(num_classes, softmax) # 15 class probabilities

    Returns
    -------
    (model, base) - ``base`` is the backbone sub-model, needed later to
    unfreeze its top layers for phase-2 fine-tuning.
    """
    inputs = keras.Input(shape=(img_size, img_size, 3), name="image", dtype="float32")

    base = keras.applications.EfficientNetB2(
        include_top=False,
        weights=weights,
        input_shape=(img_size, img_size, 3),
    )
    base.trainable = False            # phase 1: backbone is frozen

    # training=False keeps BatchNorm in inference mode while the backbone is frozen
    x = base(inputs, training=False)

    x = keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = keras.layers.Dropout(dropout, name="dropout")(x)

    if dense_units and dense_units > 0:
        x = keras.layers.Dense(dense_units, activation="relu", name="head_dense")(x)
        x = keras.layers.Dropout(dropout, name="head_dropout")(x)

    # float32 output keeps softmax numerically stable if mixed precision is on
    outputs = keras.layers.Dense(num_classes, activation="softmax",
                                 name="predictions", dtype="float32")(x)

    model = keras.Model(inputs, outputs, name=name)
    return model, base


def count_trainable(model: keras.Model) -> Tuple[int, int]:
    """Return (trainable_params, total_params)."""
    trainable = int(sum(tf.size(w).numpy() for w in model.trainable_weights))
    total = int(sum(tf.size(w).numpy() for w in model.weights))
    return trainable, total


def set_fine_tuning(base: keras.Model, num_unfreeze: int,
                    freeze_batchnorm: bool = True,
                    verbose: bool = True) -> int:
    """
    Unfreeze the **top** ``num_unfreeze`` layers of the backbone.

    Two subtleties that matter a lot in practice:

    * We only unfreeze from the top (the layers closest to the output).  Early
      convolutional blocks learn generic edges/textures that we want to keep;
      the later blocks learn task-specific features that benefit from tuning.
    * We keep every ``BatchNormalization`` layer frozen.  Letting BN update its
      running statistics on a small dataset is the classic cause of
      fine-tuning collapse, especially with a tiny batch size.

    Returns the number of unfrozen layers.
    """
    base.trainable = True
    total = len(base.layers)

    if num_unfreeze is None or num_unfreeze <= 0:
        start = 0                                  # unfreeze everything
    elif num_unfreeze >= total:
        start = 0
    else:
        start = total - num_unfreeze

    for i, layer in enumerate(base.layers):
        layer.trainable = i >= start

    if freeze_batchnorm:
        for layer in base.layers:
            if isinstance(layer, keras.layers.BatchNormalization):
                layer.trainable = False

    unfrozen = sum(1 for l in base.layers if l.trainable)
    if verbose:
        print(f"[finetune] unfroze {unfrozen}/{total} backbone layers "
              f"(freeze_batchnorm={freeze_batchnorm})")
    return unfrozen


def compile_model(model: keras.Model, learning_rate: float = 1e-3,
                  label_smoothing: float = 0.0,
                  metrics: Optional[List[str]] = None) -> keras.Model:
    """
    Compile with sparse categorical cross-entropy (labels are plain integers)
    and a top-3 accuracy metric so we can watch "close" predictions too.
    """
    if metrics is None:
        metrics = [
            keras.metrics.SparseCategoricalAccuracy(name="accuracy"),
            keras.metrics.SparseTopKCategoricalAccuracy(k=3, name="top3_accuracy"),
        ]

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss=keras.losses.SparseCategoricalCrossentropy(
            label_smoothing=label_smoothing
        ),
        metrics=metrics,
    )
    return model


def load_trained_model(path: str) -> keras.Model:
    """Load a saved ``.keras`` model (thin wrapper for a friendlier error)."""
    try:
        return keras.models.load_model(path)
    except Exception as exc:  # pragma: no cover - depends on user files
        raise SystemExit(
            f"Could not load model '{path}'. Train one first:\n"
            f"  python src/train.py --data-dir data/prepared\nOriginal error: {exc}"
        ) from exc

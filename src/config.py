"""
Shared configuration for the plant-leaf-disease project.

Everything that must stay consistent between `data/`, `src/` and `app.py`
lives here: the canonical list of the 15 classes, the image size, and the
function that turns a raw PlantVillage folder name (e.g. ``Tomato___Late_blight``)
into one of our clean labels (``Tomato_Late_blight``).

Why a single source of truth matters
------------------------------------
The model outputs probabilities in a *fixed* order. If training used one order
and inference another, every prediction would be silently wrong. By importing
``CLASS_NAMES`` everywhere we guarantee the order never drifts.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence

# ---------------------------------------------------------------------------
# The 15 classes we keep, in the canonical order used for model outputs.
# Order is grouped by plant, then alphabetical inside each plant, so it is
# easy to read.  DO NOT reorder without retraining.
# ---------------------------------------------------------------------------
CLASS_NAMES: List[str] = [
    # Pepper (2)
    "Pepper_Bacterial_spot",
    "Pepper_healthy",
    # Potato (3)
    "Potato_Early_blight",
    "Potato_Late_blight",
    "Potato_healthy",
    # Tomato (10)
    "Tomato_Bacterial_spot",
    "Tomato_Early_blight",
    "Tomato_Late_blight",
    "Tomato_Leaf_Mold",
    "Tomato_Mosaic_virus",
    "Tomato_Septoria_leaf_spot",
    "Tomato_Spider_mites",
    "Tomato_Target_Spot",
    "Tomato_YellowLeaf_Curl",
    "Tomato_healthy",
]

NUM_CLASSES: int = len(CLASS_NAMES)          # == 15
DEFAULT_IMG_SIZE: int = 260                  # EfficientNetB2 native resolution
DEFAULT_SEED: int = 42

# Image file extensions we accept while scanning a dataset folder.
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")

# Folder-name fragments that indicate a *variant* of the dataset we do NOT
# want (the classic PlantVillage download ships color / grayscale / segmented
# copies of every leaf - we only train on the color photos).
SKIP_DIR_KEYWORDS = ("grayscale", "grey", "segmented", "mask", "__macosx")


# ---------------------------------------------------------------------------
# Folder-name -> clean label mapping
# ---------------------------------------------------------------------------
def normalize_folder_name(name: str) -> str:
    """
    Lower-case a folder name and strip everything that is not a letter or a
    digit.  This makes the mapping robust to the small formatting differences
    between PlantVillage mirrors:

        "Tomato___Late_blight"                     -> "tomatolateblight"
        "Tomato,_Late_blight"                      -> "tomatolateblight"
        "Pepper__bell___Bacterial_spot"            -> "pepperbellbacterialspot"
        "Tomato___Spider_mites Two-spotted_spider_mite"
                                                    -> "tomatospidermitestwospottedspidermite"
    """
    return re.sub(r"[^a-z0-9]+", "", name.lower())


def detect_plant(slug: str) -> Optional[str]:
    """Return 'Tomato' / 'Potato' / 'Pepper' for a normalised slug, else None."""
    if "pepper" in slug:
        return "Pepper"
    if "potato" in slug:
        return "Potato"
    if "tomato" in slug:
        return "Tomato"
    return None


def map_folder_to_label(folder_name: str) -> Optional[str]:
    """
    Map a raw dataset folder name to one of the 15 clean labels.

    Returns ``None`` when the folder does not belong to our 15-class subset
    (e.g. ``Corn_(maize)___Common_rust``), so the download script can simply
    skip it.
    """
    slug = normalize_folder_name(folder_name)
    if not slug:
        return None

    plant = detect_plant(slug)
    if plant is None:
        return None

    if plant == "Pepper":
        if "bacterial" in slug:
            return "Pepper_Bacterial_spot"
        if "healthy" in slug:
            return "Pepper_healthy"
        return None

    if plant == "Potato":
        # check "early" before a generic "blight" test so they never collide
        if "earlyblight" in slug or ("early" in slug and "blight" in slug):
            return "Potato_Early_blight"
        if "lateblight" in slug or ("late" in slug and "blight" in slug):
            return "Potato_Late_blight"
        if "healthy" in slug:
            return "Potato_healthy"
        return None

    # ---- tomato (10 classes) ----
    if "bacterial" in slug:
        return "Tomato_Bacterial_spot"
    if "earlyblight" in slug or ("early" in slug and "blight" in slug):
        return "Tomato_Early_blight"
    if "lateblight" in slug or ("late" in slug and "blight" in slug):
        return "Tomato_Late_blight"
    if "leafmold" in slug or "leafmould" in slug:
        return "Tomato_Leaf_Mold"
    if "septoria" in slug:
        return "Tomato_Septoria_leaf_spot"
    if "spidermite" in slug:
        return "Tomato_Spider_mites"
    if "target" in slug:                      # "Target_Spot"
        return "Tomato_Target_Spot"
    if "mosaic" in slug:                      # "Tomato_mosaic_virus"
        return "Tomato_Mosaic_virus"
    if ("yellowleafcurl" in slug or "tylcv" in slug
            or ("yellow" in slug and "curl" in slug)):
        return "Tomato_YellowLeaf_Curl"
    if "healthy" in slug:
        return "Tomato_healthy"
    return None


def plant_of(label: str) -> str:
    """'Tomato_Late_blight' -> 'Tomato'."""
    return label.split("_", 1)[0]


def display_name(label: str) -> str:
    """'Tomato_Late_blight' -> 'Tomato - Late blight' (nice for the UI)."""
    return label.replace("_", " - ", 1).replace("_", " ")


# ---------------------------------------------------------------------------
# (De)serialisation helpers - class order travels with the saved model.
# ---------------------------------------------------------------------------
def save_class_names(class_names: Sequence[str], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(list(class_names), fh, indent=2)


def load_class_names(path: str | Path) -> List[str]:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def labels_from_indices(indices: Sequence[int],
                        class_names: Optional[Sequence[str]] = None) -> List[str]:
    names = list(class_names) if class_names is not None else CLASS_NAMES
    return [names[int(i)] for i in indices]


def class_index_map(class_names: Optional[Sequence[str]] = None) -> Dict[str, int]:
    names = list(class_names) if class_names is not None else CLASS_NAMES
    return {name: i for i, name in enumerate(names)}

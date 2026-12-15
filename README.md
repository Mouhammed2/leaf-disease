# 🍃 Plant Leaf Disease Classifier (EfficientNetB2 + PlantVillage)

Classify a leaf photo into **15 plant-disease classes** in a fraction of a
second, using **transfer learning** with an ImageNet-pretrained
**EfficientNetB2** backbone.

This is a complete, runnable project written to be readable by someone
learning convolutional networks: every script is commented, and the key ideas
(transfer learning, stratified splits, augmentation, class weights, callbacks,
fine-tuning) are explained as they appear.

---

## What it classifies (15 classes)

| Plant | Classes |
|-------|---------|
| **Tomato** (10) | Bacterial_spot, Early_blight, Late_blight, Leaf_Mold, Septoria_leaf_spot, Spider_mites, Target_Spot, Mosaic_virus, YellowLeaf_Curl, healthy |
| **Potato** (3) | Early_blight, Late_blight, healthy |
| **Pepper** (2) | Bacterial_spot, healthy |

Clean labels look like `Tomato_Late_blight`, `Potato_healthy`,
`Pepper_Bacterial_spot`, etc. The download script maps the messy PlantVillage
folder names (e.g. `Tomato___Late_blight`,
`Pepper__bell___Bacterial_spot`) onto these automatically.

---

## Project structure

```
leaf-disease/
├── data/
│   └── download_data.py      # download + prepare (folder mapping, 15-class subset)
├── src/
│   ├── config.py             # the 15 class names + folder-name → label mapping
│   ├── dataset.py            # scanning, stratified split, tf.data, class weights
│   ├── model.py              # EfficientNetB2 + custom head, fine-tuning helpers
│   ├── plots.py              # training curves + confusion-matrix plots
│   ├── train.py              # 2-phase training entry point
│   ├── evaluate.py           # accuracy, per-class P/R/F1, confusion matrix
│   ├── predict.py            # single-image top-k prediction + inference time
│   └── export_tflite.py      # optional TFLite export (float16 / dynamic / int8)
├── scripts/
│   ├── make_fake_dataset.py  # synthetic data for a fast smoke test
│   └── smoke_test.sh         # runs the whole pipeline on that fake data
├── app.py                    # Gradio web demo
├── requirements.txt
└── README.md
```

---

## ⚡ Run in Google Colab (fastest path — use a free GPU)

No GPU locally? Open **`PlantLeafDisease_Colab.ipynb`** in Google Colab:

1. Go to <https://colab.research.google.com> → **File → Upload notebook** → pick
   `PlantLeafDisease_Colab.ipynb` (or **File → Open → Upload**).
2. **Runtime → Change runtime type → Hardware accelerator: T4 GPU**.
3. **Runtime → Run all**.

The notebook recreates this exact project (it writes every source file), then
runs the whole pipeline: dataset download → train (15 + 10 epochs, ~15–25 min on
a T4) → evaluate → predict → TFLite export → optional Gradio demo → optional save
to Drive. Results land in `/content/leaf-disease/outputs/`.

There is also a quicker cell inside the notebook (~6–8 min) if you want a faster
first pass.

---

## 1. Install

TensorFlow currently ships wheels for **Python 3.10–3.12** (not 3.13/3.14), so
create the environment with a supported interpreter.

```bash
cd leaf-disease

# Option A - with uv (fast, installs Python 3.12 for you)
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt

# Option B - with plain venv (requires a python3.12 on your PATH)
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# the Gradio demo is an optional extra
pip install gradio          # already listed in requirements.txt, commented out
```

If you plan to use CUDA, install the GPU build after the base install:

```bash
pip install "tensorflow[and-cuda]"
```

---

## 2. Get the data

The download script can pull PlantVillage from several places and rebuild it as
`data/prepared/<Clean_Label>/...`. Images are **symlinked** by default (instant,
no extra disk); add `--copy` for real files.

```bash
# (a) Kaggle — needs the `kaggle` CLI + ~/.kaggle/kaggle.json
pip install kaggle
python data/download_data.py --source kaggle --dataset abdallahalidev/plantvillage-dataset

# (b) GitHub mirror — no account needed (~2 GB)
python data/download_data.py --source github

# (c) your own downloaded copy
python data/download_data.py --source local --root /path/to/PlantVillage

# (d) any direct zip URL
python data/download_data.py --source url --url https://example.com/plantvillage.zip

# sanity: only a small subset (great for a first run)
python data/download_data.py --source local --root /path/to/PlantVillage --max-per-class 100
```

Typical output:

```
[prepared] images per class
--------------------------------------------
  Pepper_Bacterial_spot              997
  Potato_Late_blight                1000
  Tomato_Late_blight                1909
  Tomato_healthy                    1591
  ...
--------------------------------------------
  TOTAL                            20,6xx
```

> The classic PlantVillage download also contains `grayscale/` and
> `segmented/` copies; these are skipped automatically so each leaf is counted
> once.

---

## 3. Train

```bash
python src/train.py --data-dir data/prepared
```

Defaults match the project brief: **batch size 32**, **15 epochs (frozen)** +
**10 epochs (fine-tune)**, Adam `1e-3` → `1e-4`, input **260×260**.

Everything is configurable:

```bash
python src/train.py \
  --data-dir data/prepared \
  --batch-size 32 \
  --epochs 15 --finetune-epochs 10 \
  --lr 1e-3 --finetune-lr 1e-4 \
  --unfreeze-layers 40 \
  --dropout 0.30 \
  --train-ratio 0.70 --val-ratio 0.15 --test-ratio 0.15 \
  --seed 42 \
  --output-dir outputs
```

Useful flags:

| Flag | Meaning |
|------|---------|
| `--max-per-class N` | cap images per class (fast smoke runs) |
| `--no-class-weights` | disable inverse-frequency weighting |
| `--mixed-precision` | fp16 compute (GPU) |
| `--weights none` | skip ImageNet weights (offline tests) |
| `--no-augment` | turn augmentation off |
| `--unfreeze-layers N` | how many top backbone layers to fine-tune |
| `--cache` | cache decoded images in RAM (small datasets) |

**What training does**

1. **Phase 1 — frozen backbone.** Only the head (`GlobalAveragePooling2D →
   Dropout → Dense(15, softmax)`) trains. This adapts the classifier to leaves
   without disturbing the pretrained features.
2. **Phase 2 — fine-tuning.** The top `--unfreeze-layers` backbone layers are
   unfrozen and trained at a **10× smaller** learning rate. BatchNorm layers
   stay frozen (updating them on a small dataset is a classic way to break
   fine-tuning).

Handled automatically: **stratified** train/val/test split with a fixed seed,
**augmentation** (flip, rotation, zoom, brightness, contrast), **class
weights** for imbalance, and the callbacks **EarlyStopping**,
**ReduceLROnPlateau** and **ModelCheckpoint**.

Artifacts written to `outputs/`:

```
outputs/
├── best_model.keras          # best of the two phases
├── phase1_best.keras         # best during frozen phase
├── phase2_best.keras         # best during fine-tuning
├── history.json              # per-epoch metrics (both phases)
├── train_config.json         # every hyperparameter used
├── class_names.json          # the classic 15 labels, in output order
├── splits.json               # exact train/val/test file lists (auditable)
└── training_curves.png
```

---

### Training time (CPU vs GPU)

EfficientNetB2 at 260px is heavy. Measured on an **Intel i5-8265U (no GPU)**:
~6–7 images/s, i.e. roughly **25–40 min per epoch** on the full 15-class subset.
The default 15 + 10 schedule is therefore effectively a *GPU* schedule (tens of
minutes on a modern GPU, but ~17 h on that laptop CPU).

For a **CPU-only, time-boxed** run that still reaches ~97 % accuracy:

```bash
# ~3-4 h on a 4-core laptop CPU: 800 images/class, 5 frozen + 4 fine-tune epochs
python src/train.py \
  --data-dir data/prepared --output-dir outputs \
  --max-per-class 800 \
  --epochs 5 --finetune-epochs 4 \
  --batch-size 32 --img-size 260 \
  --unfreeze-layers 40 --patience 3 --lr-patience 2
```

`scripts/train_cpu.sh` wraps exactly this command.

---

## 4. Evaluate

```bash
python src/evaluate.py --model outputs/best_model.keras --data-dir data/prepared
```

The test split is taken from the exact `splits.json` that training wrote next to
the model, so the evaluation always uses data the model never saw — even when
training used `--max-per-class`. Pass `--ignore-saved-splits` to instead rebuild
the split from the ratios/seed arguments (e.g. for a model trained elsewhere).
Outputs land in `outputs/evaluation/`:

```
evaluation/
├── metrics.json                    # accuracy, top-3, macro/weighted F1
├── classification_report.txt/json  # per-class precision / recall / F1
├── confusion_matrix.png            # raw counts
├── confusion_matrix_normalized.png  # row-normalised
├── per_class_metrics.png           # P/R/F1 bar chart
├── training_curves.png
└── predictions.csv                 # per-image top-3 + confidence
```

Console shows overall accuracy, top-3 accuracy and the full per-class report.

---

## 5. Predict a single image

```bash
python src/predict.py path/to/leaf.jpg
```

```
==========================================================
Image      : /home/me/leaf.jpg
Model      : best_model.keras  (260x260)
Inference  : 41.7 ms/image  (~24.0 img/s)
----------------------------------------------------------
  1. Tomato - Late blight          94.3%  ############################
  2. Tomato - Early blight          3.1%  #
  3. Tomato - Leaf Mold             1.4%
==========================================================
Prediction : Tomato - Late blight  (94.3% confident)
```

Options: `--top-k 3`, `--model ...`, `--json` (machine-readable), `--runs`
(number of timed repeats).

---

## 6. Gradio demo (optional)

```bash
pip install gradio
python app.py
# open http://127.0.0.1:7860
```

Upload a leaf photo and get the top-3 predictions with confidences and the
inference time. `--share` creates a temporary public link.

---

## 7. TFLite export (optional)

```bash
# small + accurate (recommended default)
python src/export_tflite.py --model outputs/best_model.keras --mode float16

# full integer quantisation (~4x smaller, needs calibration images)
python src/export_tflite.py --model outputs/best_model.keras \
    --mode int8 --data-dir data/prepared --num-calibration 300
```

Produces `outputs/best_model.tflite`. Input/output are `float32` in the same
`[0, 255]` pixel range the Keras model expects, so the preprocessing code
(`src/predict.py`) works unchanged.

---

## 7b. Android app (optional, offline APK)

A ready-to-build Android project lives in **`mobile/`**. It bundles
`best_model.tflite` and runs inference **on the phone with no internet**.

```bash
# open mobile/ in Android Studio (free), then Run ▶
# or build the APK:  Build → Build APK(s)
# output: mobile/app/build/outputs/apk/debug/app-debug.apk
```

Everything is free (Android Studio, Gradle, TFLite). Only publishing to Google
Play costs $25 (one-time, optional). See `mobile/README.md` for details.

---

## 8. Fast smoke test (no download)

Verify the whole thing works on synthetic data in ~1 minute:

```bash
bash scripts/smoke_test.sh
```

This generates fake PlantVillage-style folders, prepares them, trains a tiny
model for 2+2 epochs, evaluates, predicts and exports TFLite.

---

## How it works (the short course)

- **Transfer learning.** EfficientNetB2 was trained on 1.2 M ImageNet photos
  and already detects edges and textures — exactly the low-level features leaf
  disease recognition needs. We reuse those filters instead of learning from
  scratch (which would need far more data than we have).
- **Two-phase training.** Freeze → train the head → unfreeze the top blocks →
  fine-tune gently. This avoids (a) destroying pretrained features early and
  (b) overfitting a randomly-initialised head.
- **Stratified split.** Each split keeps the class proportions, so rare
  diseases still appear in validation/test.
- **Augmentation.** Flip/rotate/zoom/brightness/contrast means the network
  sees many plausible variations of each leaf, which reduces overfitting — the
  transforms are active only during training.
- **Class weights.** Inverse-frequency weights stop the big classes from
  dominating the loss.
- **Callbacks.** `EarlyStopping` stops when validation stops improving,
  `ReduceLROnPlateau` shrinks the LR when it plateaus, `ModelCheckpoint` keeps
  the best weights.
- **Preprocessing detail.** EfficientNetB2 contains its own normalisation layer
  and expects pixels in `[0, 255]`. That is why the pipeline feeds raw pixels
  and never calls `preprocess_input` (doing so would normalise twice).

---

## Expected results

With the full PlantVillage subset and the default settings you should reach
roughly **97–99 % test accuracy** (tomato `Late_blight` vs `Early_blight`, and
`Spider_mites` vs `Septoria`, are the usual confusions). Exact numbers depend
on the split seed and how many epochs you run.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `No module named tensorflow` | Python is too new; recreate the venv with 3.12 (see Install). |
| `Dataset folder not found` | Run `data/download_data.py` first. |
| `kaggle: command not found` | `pip install kaggle` and add `~/.kaggle/kaggle.json`, or use `--source github`. |
| A class shows 0 images | The raw folder name was not recognised — open an issue with the folder name (mapping lives in `src/config.py`). |
| Training very slow | You are on CPU. Lower `--img-size` (e.g. 224), `--batch-size`, or use `--max-per-class` to subset. |
| CUDA `cuInit ... failed` at start-up | Harmless — no GPU found, TensorFlow falls back to CPU. |
| Out-of-memory | Reduce `--batch-size`. |

---

## License / data credit

PlantVillage (Hughes & Salathé, 2015) is distributed for research use; check
the terms of the mirror you download from. This project is a teaching example.

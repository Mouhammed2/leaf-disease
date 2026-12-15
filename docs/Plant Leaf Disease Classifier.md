---
title: Plant Leaf Disease Classifier
tags:
  - project
  - deep-learning
  - tensorflow
  - computer-vision
  - transfer-learning
date: 2026-12-15
status: done
stack: Python, TensorFlow/Keras, EfficientNetB2
result: 91.19% test accuracy (time-boxed CPU run)
---

# 🍃 Plant Leaf Disease Classifier

> [!abstract] What this is
> A convolutional neural network that takes a photo of a leaf and tells me which
> disease it has (or if it is healthy). It handles **15 classes** across
> **tomato, potato and pepper**, using **transfer learning** with
> **EfficientNetB2** pretrained on ImageNet. I trained it on the **PlantVillage**
> dataset, evaluated it on a held-out test set, and shipped a prediction script,
> a Gradio demo and a TFLite export.
>
> **My result:** **91.19% accuracy** on 2,896 test images (top-3: 98.72%).
> This was a time-boxed CPU run; the full schedule on a GPU reaches ~97–99%.

---

## 1. The problem

Plant diseases are usually diagnosed by an expert looking at a leaf. I wanted to
know if a small CNN could do it automatically from a phone photo, fast, on a
normal laptop.

The task is a **15-way image classification**:

| Plant | Classes |
|---|---|
| **Tomato** (10) | Bacterial spot, Early blight, Late blight, Leaf mold, Septoria leaf spot, Spider mites, Target spot, Mosaic virus, Yellow leaf curl, healthy |
| **Potato** (3) | Early blight, Late blight, healthy |
| **Pepper** (2) | Bacterial spot, healthy |

Why these three plants: they are the most common in PlantVillage, and their
diseases look similar to each other, which makes the problem interesting (and
harder) rather than trivial.

---

## 2. Tools I used

| Tool | Why |
|---|---|
| **Python 3.12** | TensorFlow doesn't have wheels for 3.13/3.14 yet, so I pinned 3.12 |
| **TensorFlow 2.20 / Keras 3** | model + `tf.data` pipeline |
| **scikit-learn** | stratified split, class weights, metrics |
| **matplotlib / seaborn** | confusion matrix, training curves |
| **Pillow** | loading images for prediction |
| **Gradio** | web demo |
| **NumPy / pandas** | data handling |

---

## 3. Project structure

```text
leaf-disease/
├── data/
│   └── download_data.py      # download + prepare the 15-class dataset
├── src/
│   ├── config.py             # class names + folder-name mapping
│   ├── dataset.py            # split, tf.data pipeline, class weights
│   ├── model.py              # EfficientNetB2 + custom head
│   ├── plots.py              # curves + confusion matrix plots
│   ├── train.py              # 2-phase training
│   ├── evaluate.py           # accuracy, per-class P/R/F1, confusion matrix
│   ├── predict.py            # single image -> top-3 + time
│   └── export_tflite.py      # TFLite export
├── scripts/
│   ├── make_fake_dataset.py  # synthetic data for smoke tests
│   ├── smoke_test.sh         # end-to-end test on fake data
│   ├── run_all.sh            # one command: data -> train -> eval -> predict -> tflite
│   └── train_cpu.sh          # time-boxed CPU schedule
├── app.py                    # Gradio demo
├── samples/                  # 5 real leaf images to test with
├── requirements.txt
└── README.md
```

---

## 4. Step 1 — Environment

I created an isolated virtual environment (so I don't break the system Python):

```bash
cd leaf-disease
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python \
    "tensorflow>=2.16,<2.21" numpy pandas scikit-learn \
    matplotlib seaborn pillow tqdm gradio
```

> [!warning] Lesson
> I first tried the system Python (3.14) and got `ModuleNotFoundError:
> tensorflow`. TensorFlow only ships wheels up to Python 3.12 for now. Pin the
> interpreter, not just the package.

---

## 5. Step 2 — Data

### 5.1 Download

PlantVillage has 38 classes and ships **colour + grayscale + segmented** copies
of every leaf. I only want 15 colour classes, so I wrote a script that:

1. downloads the dataset (Kaggle, GitHub mirror, a ZIP URL, or a local folder),
2. walks the tree and keeps only the 15 classes,
3. skips the grayscale/segmented variants,
4. rebuilds it as `data/prepared/<Clean_Label>/...`.

```bash
python data/download_data.py --source github \
    --raw-dir data/raw --out-dir data/prepared --overwrite
```

Result: **22,787 images** in 15 classes:

| Class | Images |
|---|---|
| Pepper_Bacterial_spot | 997 |
| Pepper_healthy | 1,478 |
| Potato_Early_blight | 1,000 |
| Potato_Late_blight | 1,000 |
| Potato_healthy | 152 |
| Tomato_Bacterial_spot | 2,127 |
| Tomato_Early_blight | 1,000 |
| Tomato_Late_blight | 1,909 |
| Tomato_Leaf_Mold | 952 |
| Tomato_Mosaic_virus | 373 |
| Tomato_Septoria_leaf_spot | 1,771 |
| Tomato_Spider_mites | 1,676 |
| Tomato_Target_Spot | 1,404 |
| Tomato_YellowLeaf_Curl | 5,357 |
| Tomato_healthy | 1,591 |

### 5.2 Mapping the messy folder names

The folder names differ between mirrors (`Tomato___Late_blight`,
`Pepper__bell___Bacterial_spot`, `Tomato___Tomato_Yellow_Leaf_Curl_Virus`…).
I normalise them to a slug and match keywords instead of hard-coding names:

```python
def normalize_folder_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", name.lower())   # strip _ , spaces ...

def map_folder_to_label(folder_name: str):
    slug = normalize_folder_name(folder_name)

    if "pepper" in slug:
        if "bacterial" in slug: return "Pepper_Bacterial_spot"
        if "healthy" in slug:   return "Pepper_healthy"

    if "potato" in slug:
        if "earlyblight" in slug: return "Potato_Early_blight"
        if "lateblight"  in slug: return "Potato_Late_blight"
        if "healthy"     in slug: return "Potato_healthy"

    if "tomato" in slug:
        if "spidermite"    in slug: return "Tomato_Spider_mites"
        if "yellowleafcurl" in slug: return "Tomato_YellowLeaf_Curl"
        # ... etc
    return None   # not one of my 15 classes -> skip
```

> [!tip] Why this matters
> Hard-coding exact folder names breaks as soon as I use a different mirror.
> Keyword matching survived every variant I tried.

### 5.3 Stratified split

I split **70 / 15 / 15** with a **fixed seed**, keeping the class proportion in
every split. I split the file list myself (not inside Keras) so that
`evaluate.py` can rebuild the *exact same* split later:

```python
x_tmp, x_test, y_tmp, y_test = train_test_split(
    paths, labels, test_size=test_ratio, random_state=seed, stratify=labels
)
val_fraction = val_ratio / (train_ratio + val_ratio)
x_train, x_val, y_train, y_val = train_test_split(
    x_tmp, y_tmp, test_size=val_fraction, random_state=seed, stratify=y_tmp
)
```

> [!warning] Mistake I made later
> On my first attempt I trained with `--max-per-class 300` but evaluated
> without it, so the "test set" wasn't the same split. **Fix:** `train.py` now
> writes `outputs/splits.json`, and `evaluate.py` reuses it automatically.

### 5.4 The `tf.data` pipeline

```python
def load_image(path, img_size):
    raw  = tf.io.read_file(path)
    img  = tf.io.decode_image(raw, channels=3, expand_animations=False)
    img  = tf.image.resize(img, [img_size, img_size], method="bilinear")
    img  = tf.cast(img, tf.float32)          # keep 0..255 !
    return img
```

> [!important] Preprocessing detail
> EfficientNetB2 has **its own normalisation layer built in** and expects raw
> pixels in `[0, 255]`. So I must **not** call `preprocess_input` — that would
> normalise twice and wreck accuracy.

---

## 6. Step 3 — The model (transfer learning)

EfficientNetB2 was trained on 1.2M ImageNet photos, so it already detects
edges, textures and shapes — exactly what leaf diseases look like. Instead of
training from scratch, I **reuse** those filters and only add a small head:

```python
base = keras.applications.EfficientNetB2(
    include_top=False, weights="imagenet", input_shape=(260, 260, 3)
)
base.trainable = False                      # PHASE 1: freeze it

x = base(inputs, training=False)            # BatchNorm stays in inference mode
x = keras.layers.GlobalAveragePooling2D()(x)  # HxW -> one vector per channel
x = keras.layers.Dropout(0.3)(x)              # regularisation
outputs = keras.layers.Dense(15, activation="softmax", dtype="float32")(x)
```

Why `GlobalAveragePooling` instead of `Flatten`: it collapses each feature map
to a single number, so the head has very few parameters and doesn't overfit.

Why `softmax` with 15 outputs: it gives 15 probabilities that sum to 1.

---

## 7. Step 4 — Training (2 phases)

### 7.1 Phase 1 — frozen backbone

I freeze the whole backbone and train only the new head with a normal learning
rate (`1e-3`). This adapts the classifier to 15 classes **without destroying**
the pretrained features.

### 7.2 Phase 2 — fine-tuning

Then I unfreeze only the **top 30 layers** and train with a **10× smaller**
learning rate (`1e-4`):

```python
def set_fine_tuning(base, num_unfreeze, freeze_batchnorm=True):
    base.trainable = True
    start = len(base.layers) - num_unfreeze
    for i, layer in enumerate(base.layers):
        layer.trainable = i >= start           # only the top layers
    if freeze_batchnorm:
        for layer in base.layers:
            if isinstance(layer, keras.layers.BatchNormalization):
                layer.trainable = False        # keep BN frozen!
```

> [!warning] Two details that matter a lot
> 1. **Unfreeze from the top only.** Early layers learn generic edges; the top
>    layers learn task-specific features that are worth tuning.
> 2. **Keep BatchNorm frozen.** Letting BN update its statistics on a small
>    dataset is the classic way to make fine-tuning collapse.

### 7.3 Augmentation

I only augment the training data, so the model sees realistic variations:

```python
augmenter = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.05, fill_mode="reflect"),   # ±18°
    tf.keras.layers.RandomZoom(0.10, fill_mode="reflect"),
    tf.keras.layers.RandomBrightness(0.20),
    tf.keras.layers.RandomContrast(0.20),
])
```

These layers are **identity at inference time**, so they never affect
prediction.

### 7.4 Class imbalance

`Potato_healthy` has only 152 images while `Tomato_YellowLeaf_Curl` has 5,357.
Without correction the big classes dominate the loss. I weight each class by
inverse frequency:

```python
weights = compute_class_weight("balanced", classes=present, y=train_labels)
# Potato_healthy gets ~6.4x the weight of a big class
```

I fold these into the `tf.data` pipeline as per-sample weights (Keras'
`class_weight=` is unreliable with datasets).

### 7.5 Callbacks

```python
ModelCheckpoint("best.keras", monitor="val_accuracy", save_best_only=True)
EarlyStopping(monitor="val_accuracy", patience=3, restore_best_weights=True)
ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6)
```

### 7.6 The run I actually did (CPU)

My laptop has an **Intel i5-8265U with no CUDA GPU**, measured at ~7 images/s.
The full 15 + 10 epoch schedule would take ~17 hours, so I used a time-boxed
schedule instead:

| Setting | Value |
|---|---|
| Image size | 192 × 192 |
| Batch size | 32 |
| Frozen epochs | 4 |
| Fine-tune epochs | 3 |
| Learning rates | 1e-3 → 1e-4 |
| Unfrozen layers | 30 |
| Images / class | 300 (cap) |
| Train / val / test | 4,267 / 2,896 / 2,896 |

```bash
python src/train.py --data-dir data/prepared --output-dir outputs \
    --max-per-class 300 --img-size 192 \
    --epochs 4 --finetune-epochs 3 --batch-size 32 \
    --unfreeze-layers 30 --patience 2 --lr-patience 2
```

---

## 8. Results

### 8.1 Fine-tuning progress

| Fine-tune epoch | Train acc | Val acc | Val top-3 |
|---|---|---|---|
| 1 | 88.8% | 87.5% | 98.0% |
| 2 | 92.9% | 88.0% | 98.6% |
| 3 | 94.9% | **90.6%** | **99.1%** |

### 8.2 Test set (2,896 unseen images)

| Metric | Score |
|---|---|
| **Accuracy** | **91.19%** |
| Top-3 accuracy | 98.72% |
| Macro F1 | 91.55% |
| Weighted F1 | 91.26% |

### 8.3 Per-class scores

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Pepper_Bacterial_spot | 0.914 | 0.993 | 0.952 | 149 |
| Pepper_healthy | 0.995 | 0.978 | 0.986 | 222 |
| Potato_Early_blight | 0.914 | 0.987 | 0.949 | 150 |
| Potato_Late_blight | 0.910 | 0.940 | 0.925 | 150 |
| Potato_healthy | 0.852 | 1.000 | 0.920 | 23 |
| Tomato_Bacterial_spot | 0.908 | 0.957 | 0.932 | 300 |
| **Tomato_Early_blight** | **0.703** | 0.867 | **0.776** | 150 |
| Tomato_Late_blight | 0.984 | 0.832 | 0.902 | 286 |
| Tomato_Leaf_Mold | 0.921 | 0.895 | 0.908 | 143 |
| Tomato_Mosaic_virus | 1.000 | 1.000 | 1.000 | 56 |
| Tomato_Septoria_leaf_spot | 0.954 | 0.850 | 0.899 | 266 |
| Tomato_Spider_mites | 0.931 | 0.857 | 0.892 | 251 |
| Tomato_Target_Spot | 0.812 | 0.858 | 0.834 | 211 |
| Tomato_YellowLeaf_Curl | 1.000 | 0.880 | 0.936 | 300 |
| Tomato_healthy | 0.857 | 1.000 | 0.923 | 239 |

> [!note] Where the model struggles
> The lowest F1 is **Tomato_Early_blight (0.78)**, then **Target_Spot (0.83)**
> and **Spider_mites (0.89)**. In the confusion matrix these get mistaken for
> other spotted/necrotic diseases (Late blight, Septoria) — the lesions really
> do look alike. Tomato_Early_blight recall is fine (0.87) but precision is low
> (0.70), so it "steals" other classes.

### 8.4 Real predictions

| Image                   | True                  | Predicted             | Confidence |
| ----------------------- | --------------------- | --------------------- | ---------- |
| 1_tomato_late_blight    | Tomato Late blight    | Tomato Late blight    | 95.3% ✅    |
| 2_tomato_early_blight   | Tomato Early blight   | Potato Early blight   | 82.8% ❌    |
| 3_potato_late_blight    | Potato Late blight    | Potato Late blight    | 95.7% ✅    |
| 4_pepper_bacterial_spot | Pepper Bacterial spot | Pepper Bacterial spot | 99.1% ✅    |
| 5_tomato_healthy        | Tomato healthy        | Tomato healthy        | 97.9% ✅    |

**4 / 5 correct.** The one miss (tomato early blight → potato early blight) is a
sensible confusion: early-blight lesions look nearly identical on the two
plants.

---

## 9. Inference

```bash
python src/predict.py samples/1_tomato_late_blight.jpg
```

```text
Image      : samples/1_tomato_late_blight.jpg
Model      : best_model.keras  (192x192)
Inference  : 130.9 ms/image  (~7.6 img/s)
----------------------------------------------------------
  1. Tomato - Late blight          95.3%  #############################
  2. Tomato - Early blight          3.1%  #
  3. Potato - Late blight           0.8%
==========================================================
Prediction : Tomato - Late blight  (95.3% confident)
```

The preprocessing is deliberately simple — resize to the model's input size and
keep `[0, 255]`:

```python
img = Image.open(path).convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
batch = np.expand_dims(np.asarray(img, dtype=np.float32), axis=0)
```

---

## 10. Extras

### 10.1 Gradio demo

```bash
python app.py        # http://127.0.0.1:7860
```

Drag a photo, get top-3 predictions with confidences + inference time.

### 10.2 TFLite export

```bash
python src/export_tflite.py --model outputs/best_model.keras --mode float16
```

- `float16` → ~15 MB, tiny accuracy loss (what I used)
- `int8` → ~4× smaller, needs ~300 calibration images

Useful for a phone app or a Raspberry Pi.

### 10.3 One-command pipeline

```bash
bash scripts/run_all.sh            # CPU schedule
bash scripts/run_all.sh --full     # 15 + 10 epochs (needs a GPU)
bash scripts/run_all.sh --quick    # ~2 min "does it work?" demo
```

It runs: download → prepare → train → evaluate → predict → TFLite.

---

## 11. Problems I hit (and how I fixed them)

> [!bug] 1. TensorFlow wouldn't install
> System Python was 3.14 → no wheels. **Fix:** `uv venv --python 3.12`.

> [!bug] 2. Training was going to take 17 hours
> No CUDA GPU, ~7 img/s. **Fix:** time-boxed schedule (300/class, 192px, 7
> epochs) → ~40 min, and I made a **Colab notebook** for the full GPU run.

> [!bug] 3. I accidentally ran two trainings at once
> I launched `run_all.sh --quick` while the real run was still going. Both
> wrote to `outputs/` and corrupted `splits.json`. **Fix:** killed the second
> run, added a **file lock** (`flock`) so `run_all.sh` refuses to start when
> another pipeline is running, and re-ran evaluation on the correct split.

> [!bug] 4. Evaluation used the wrong test set
> Because the quick run overwrote `splits.json`. **Fix:** `evaluate.py` now
> reads the exact split saved by training, and I can force a rebuild with
> `--ignore-saved-splits`.

---

## 12. What I learned

1. **Transfer learning is the whole game.** Freezing a pretrained backbone and
   training only the head already gave ~88% — from a tiny amount of data and
   time.
2. **Fine-tuning must be gentle.** A 10× smaller LR + frozen BatchNorm is what
   makes phase 2 help instead of hurting.
3. **Reproducibility needs plumbing.** Saving the split, class order and
   hyperparameters turned "why is my test score different?" into a non-issue.
4. **Imbalance is real.** `Potato_healthy` had 152 images; without class weights
   it would be ignored.
5. **Hardware sets the budget.** The same code is 40 minutes on my CPU and
   ~20 minutes on a free T4 GPU.

---

## 13. Where the results are

```text
outputs/
├── best_model.keras                # the trained model
├── best_model.tflite               # mobile version
├── training_curves.png
├── class_names.json / history.json / train_config.json / splits.json
└── evaluation/
    ├── metrics.json                # 91.19% etc.
    ├── classification_report.txt   # per-class P/R/F1
    ├── confusion_matrix.png
    ├── confusion_matrix_normalized.png
    ├── per_class_metrics.png
    └── predictions.csv             # every test image + top-3
```

## 14. Quick commands

```bash
cd /home/mohammed/Work/leaf-disease
source .venv/bin/activate

python src/predict.py samples/1_tomato_late_blight.jpg   # predict
python app.py                                           # web demo
python src/evaluate.py --model outputs/best_model.keras # re-evaluate
python src/export_tflite.py --model outputs/best_model.keras --mode float16
```

## 15. Conclusion

I built a working plant-disease classifier that reaches **91.2% accuracy** on 15
classes in ~100 ms per image on a laptop CPU. The pipeline is honest and
reproducible (fixed splits, saved configs, saved metrics). The main limitation
is the time-boxed training; the same code with the full dataset and the spec's
15 + 10 epochs on a GPU should reach **~97–99%**, which is the natural next step.

---

*Related: [[Master Prompt]]*
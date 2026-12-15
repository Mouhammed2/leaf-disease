# 📱 Leaf Doctor — Android app (offline APK)

A tiny Android app that bundles the trained model and classifies a leaf photo
**on the phone, with no internet**. The model is `best_model.tflite` (15.5 MB)
already copied into `app/src/main/assets/leaf_model.tflite`, and the 15 class
names into `assets/labels.txt`.

```
mobile/
├── settings.gradle.kts
├── build.gradle.kts
├── gradle.properties
└── app/
    ├── build.gradle.kts
    ├── proguard-rules.pro
    └── src/main/
        ├── AndroidManifest.xml
        ├── assets/
        │   ├── leaf_model.tflite     ← the trained model
        │   └── labels.txt            ← 15 class names, model order
        ├── java/com/example/leafdisease/MainActivity.kt
        └── res/layout/activity_main.xml
            res/values/strings.xml, themes.xml
```

---

## Is it free?

**Yes — building and using the APK is 100% free.**

| Thing | Cost |
|---|---|
| Android Studio + Android SDK | free |
| Gradle + Kotlin | free |
| TensorFlow Lite runtime | free (Apache-2.0) |
| Your trained model | free (already done) |
| Building the APK / installing on your phone | free |
| Publishing on Google Play | optional, **$25 one-time** |

You only pay if you want it on the Play Store. For a project/demo you can just
install the APK directly (sideload).

---

## How to build the APK

### Option A — Android Studio (easiest, recommended)

1. Download **Android Studio** (free): <https://developer.android.com/studio>
2. Install it and open **`mobile/`** as a project (File → Open).
3. Let it **sync** (it downloads Gradle + the SDK automatically). Accept any
   SDK prompts.
4. Connect your phone by USB (enable *Developer options → USB debugging*) — or
   just use the built-in emulator.
5. Press **Run ▶**. The app installs and opens on the phone.
6. To get a shareable file: **Build → Build Bundle(s)/APK(s) → Build APK(s)**.
   The APK appears in:
   ```
   mobile/app/build/outputs/apk/debug/app-debug.apk
   ```

### Option B — command line

```bash
cd mobile
# needs JDK 17 + Android SDK; if you have Gradle installed:
gradle wrapper            # creates ./gradlew (Android Studio does this too)
./gradlew assembleDebug
```

APK: `app/build/outputs/apk/debug/app-debug.apk`

### Install it on your phone

- Copy `app-debug.apk` to the phone and tap it (allow "install unknown apps"), or
- with USB: `adb install app/build/outputs/apk/debug/app-debug.apk`

APK size ≈ **20 MB**; inference on a mid-range phone ≈ **30–150 ms**.

---

## How the app works

1. You tap **Choose leaf photo** → Android's file picker (`GetContent`, so **no
   storage permission** is needed).
2. The bitmap is resized to **192×192** and packed as **float32 RGB in 0..255**
   — the same preprocessing as `src/predict.py`. It must **not** be divided by
   255, because EfficientNetB2 normalises internally.
3. `Interpreter.run(...)` produces 15 softmax probabilities.
4. The top-3 are shown with confidence and the inference time.

Everything is local — the model is inside the APK, so it works in airplane mode.

---

## Changing the model

The app expects the model input size to be **192**. If you retrain at 260:

1. Re-export:
   ```bash
   python src/export_tflite.py --model outputs/best_model.keras --mode float16
   cp outputs/best_model.tflite mobile/app/src/main/assets/leaf_model.tflite
   ```
2. Update `INPUT_SIZE` in `MainActivity.kt` (e.g. `260`).
3. Rebuild.

Keep `labels.txt` in the **same order** as `outputs/class_names.json`.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `Could not resolve org.tensorflow:tensorflow-lite:2.16.1` | change the version in `app/build.gradle.kts` to `2.14.0` |
| `openFd` / `FileNotFoundException` for the model | make sure `noCompress += "tflite"` stayed in `app/build.gradle.kts` (the model is memory-mapped, so it must not be compressed) |
| Gradle / JDK error | use JDK 17 (Android Studio bundles one) |
| App crashes on start | check `logcat`; usually a wrong `INPUT_SIZE` vs the exported model |

---

## Alternatives (also free)

- **Progressive Web App (no build):** run `python app.py --host 0.0.0.0` on your
  PC, open the shown URL on your phone, then *Add to Home Screen*. Instant, but
  the PC must stay on.
- **Client–server app:** host the Keras model behind a free FastAPI/Flask
  endpoint (Render, Hugging Face Spaces free tier) and call it from the app.
  More moving parts, and it needs internet — the offline TFLite version is
  better for a demo.
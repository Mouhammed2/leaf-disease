#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# scripts/smoke_test.sh
# ---------------------------------------------------------------------------
# End-to-end check of the whole pipeline on a tiny *synthetic* dataset, so you
# can verify your install works without downloading the real 2 GB PlantVillage.
#
#   bash scripts/smoke_test.sh            # uses ./.venv if present, else python3
#
# It exercises: fake-data generation -> prepare -> train (2 short phases) ->
# evaluate -> predict -> TFLite export.
# ---------------------------------------------------------------------------
set -euo pipefail

cd "$(dirname "$0")/.."                     # project root
ROOT="$(pwd)"

if [[ -x "$ROOT/.venv/bin/python" ]]; then
  PY="$ROOT/.venv/bin/python"
else
  PY="$(command -v python3)"
fi
echo ">> using python: $PY"
"$PY" --version

export TF_CPP_MIN_LOG_LEVEL=2

echo; echo "== 1/6  generate synthetic PlantVillage-style data =="
"$PY" scripts/make_fake_dataset.py --out-dir data/raw_smoke --per-class 30 --seed 0

echo; echo "== 2/6  prepare (folder-name mapping + subsetting) =="
"$PY" data/download_data.py --source local --root data/raw_smoke \
      --out-dir data/prepared_smoke --overwrite --max-per-class 24

echo; echo "== 3/6  train (2 + 2 epochs, tiny) =="
"$PY" src/train.py \
      --data-dir data/prepared_smoke \
      --output-dir outputs_smoke \
      --epochs 2 --finetune-epochs 2 \
      --batch-size 16 --img-size 224 \
      --unfreeze-layers 20 --patience 5 \
      --weights none

echo; echo "== 4/6  evaluate on the test split =="
"$PY" src/evaluate.py \
      --model outputs_smoke/best_model.keras \
      --data-dir data/prepared_smoke \
      --output-dir outputs_smoke/evaluation

echo; echo "== 5/6  predict one image =="
# prepared images are symlinks, so tell find to follow them (-L)
SAMPLE="$(find -L data/prepared_smoke/Tomato_Late_blight -type f | head -n 1)"
"$PY" src/predict.py "$SAMPLE" --model outputs_smoke/best_model.keras --top-k 3

echo; echo "== 6/6  export TFLite =="
"$PY" src/export_tflite.py --model outputs_smoke/best_model.keras --mode float16

echo; echo "SMOKE TEST PASSED ✅"
echo "Artifacts are in: $ROOT/outputs_smoke"

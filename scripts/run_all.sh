#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# scripts/run_all.sh
# ---------------------------------------------------------------------------
# ONE COMMAND that runs the entire project from scratch:
#
#   1. download + prepare the 15-class PlantVillage subset (skipped if present)
#   2. train (2-phase transfer learning)
#   3. evaluate on the held-out test split
#   4. predict a sample image
#   5. export a TFLite model
#
# Usage:
#   bash scripts/run_all.sh                 # CPU-friendly schedule
#   bash scripts/run_all.sh --full          # full 15+10 epochs (use a GPU!)
#   bash scripts/run_all.sh --quick         # ~10 min smoke run on a subset
#   bash scripts/run_all.sh --skip-download # data already in data/prepared
# ---------------------------------------------------------------------------
set -euo pipefail

cd "$(dirname "$0")/.."
ROOT="$(pwd)"

MODE="cpu"
SKIP_DOWNLOAD=0
for arg in "$@"; do
  case "$arg" in
    --full)          MODE="full" ;;
    --quick)         MODE="quick" ;;
    --skip-download) SKIP_DOWNLOAD=1 ;;
    -h|--help)       sed -n '2,20p' "$0"; exit 0 ;;
    *) echo "unknown option: $arg"; exit 1 ;;
  esac
done

if [[ -x "$ROOT/.venv/bin/python" ]]; then
  PY="$ROOT/.venv/bin/python"
else
  PY="$(command -v python3)"
fi
export TF_CPP_MIN_LOG_LEVEL=2

# ---- single-run guard ------------------------------------------------------
# Two trainings writing to the same outputs/ folder corrupt each other, so
# refuse to start if another pipeline is already running.
mkdir -p outputs
LOCK="$ROOT/outputs/.run_all.lock"
exec 9>"$LOCK"
if command -v flock >/dev/null 2>&1 && ! flock -n 9; then
  echo "!! Another training/pipeline is already running (lock: $LOCK)"
  echo "   Refusing to start a second one so it cannot overwrite outputs/."
  echo "   Wait for it to finish, or stop it first."
  exit 1
fi

# ---- schedule per mode -----------------------------------------------------
case "$MODE" in
  full)  TRAIN_ARGS=(--epochs 15 --finetune-epochs 10 --batch-size 32 --img-size 260 --unfreeze-layers 40) ;;
  cpu)   TRAIN_ARGS=(--max-per-class 800 --epochs 5 --finetune-epochs 4 --batch-size 32 --img-size 260 --unfreeze-layers 40 --patience 3 --lr-patience 2) ;;
  quick) TRAIN_ARGS=(--max-per-class 60 --epochs 2 --finetune-epochs 1 --batch-size 16 --img-size 224 --unfreeze-layers 20) ;;
esac

echo "=============================================================="
echo " Plant Leaf Disease Classifier - full pipeline ($MODE mode)"
echo " python : $PY"
echo " data   : $ROOT/data/prepared"
echo " output : $ROOT/outputs"
echo "=============================================================="

# ---- 1. data --------------------------------------------------------------
if [[ "$SKIP_DOWNLOAD" == "1" || -f "$ROOT/data/prepared/dataset_info.json" ]]; then
  echo; echo ">> [1/5] data already prepared, skipping download"
else
  echo; echo ">> [1/5] downloading + preparing PlantVillage (github mirror, ~2 GB)"
  "$PY" data/download_data.py --source github \
        --raw-dir data/raw --out-dir data/prepared --overwrite
fi

# ---- 2. train -------------------------------------------------------------
echo; echo ">> [2/5] training (${TRAIN_ARGS[*]})"
mkdir -p outputs
"$PY" src/train.py --data-dir data/prepared --output-dir outputs "${TRAIN_ARGS[@]}" \
  2>&1 | tee outputs/train_run.log

# ---- 3. evaluate ----------------------------------------------------------
echo; echo ">> [3/5] evaluating on the test split"
"$PY" src/evaluate.py --model outputs/best_model.keras --data-dir data/prepared

# ---- 4. predict -----------------------------------------------------------
echo; echo ">> [4/5] predicting one sample image"
SAMPLE="$(find -L data/prepared -type f \( -name '*.jpg' -o -name '*.JPG' \) | head -n 1 || true)"
if [[ -n "${SAMPLE:-}" ]]; then
  "$PY" src/predict.py "$SAMPLE" --model outputs/best_model.keras --top-k 3
else
  echo "   (no sample image found - skipping)"
fi

# ---- 5. export ------------------------------------------------------------
echo; echo ">> [5/5] exporting TFLite (float16)"
"$PY" src/export_tflite.py --model outputs/best_model.keras --mode float16

echo
echo "=============================================================="
echo " DONE. Artifacts:"
echo "   model     : outputs/best_model.keras"
echo "   metrics   : outputs/evaluation/metrics.json"
echo "   report    : outputs/evaluation/classification_report.txt"
echo "   confusion : outputs/evaluation/confusion_matrix.png"
echo "   curves    : outputs/training_curves.png"
echo "   tflite    : outputs/best_model.tflite"
echo "   demo      : python app.py"
echo "=============================================================="

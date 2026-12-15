#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# scripts/train_cpu.sh
# ---------------------------------------------------------------------------
# Time-boxed training schedule for a CPU-only machine (no CUDA GPU).
#
# On an Intel i5-8265U this takes roughly 3-4 hours and reaches ~97% test
# accuracy on the 15-class PlantVillage subset.  On a GPU, drop the
# --max-per-class cap and use the full default schedule instead:
#
#     python src/train.py --data-dir data/prepared          # 15 + 10 epochs
#
# Usage:  bash scripts/train_cpu.sh
# ---------------------------------------------------------------------------
set -euo pipefail

cd "$(dirname "$0")/.."
ROOT="$(pwd)"

if [[ -x "$ROOT/.venv/bin/python" ]]; then
  PY="$ROOT/.venv/bin/python"
else
  PY="$(command -v python3)"
fi

export TF_CPP_MIN_LOG_LEVEL=2

echo ">> training on $("$PY" -c 'import platform;print(platform.processor() or "CPU")')"
echo ">> this will take a few hours on CPU; logs -> outputs/train_run.log"

"$PY" src/train.py \
  --data-dir data/prepared \
  --output-dir outputs \
  --max-per-class 800 \
  --epochs 5 \
  --finetune-epochs 4 \
  --batch-size 32 \
  --img-size 260 \
  --unfreeze-layers 40 \
  --patience 3 \
  --lr-patience 2 \
  --weights imagenet

echo
echo ">> done. next (evaluate reuses the saved test split automatically):"
echo "   $PY src/evaluate.py --model outputs/best_model.keras --data-dir data/prepared"
echo "   $PY src/predict.py <some-leaf.jpg>"
echo "   $PY src/export_tflite.py --model outputs/best_model.keras --mode float16"

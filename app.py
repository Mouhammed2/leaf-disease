#!/usr/bin/env python3
"""
app.py - interactive Gradio demo
================================

Upload (or drag) a leaf photo and see the top-3 predictions with confidences,
plus the inference time.  Runs entirely locally.

Usage
-----
    python app.py
    python app.py --model outputs/best_model.keras --port 7860
    python app.py --share        # public Gradio link (temporary)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
from PIL import Image

from src.config import CLASS_NAMES, DEFAULT_IMG_SIZE, display_name, load_class_names
from src import model as model_utils

_MODEL_CACHE = {}


def get_model(model_path: str):
    """Load the model once and cache it across requests."""
    if model_path not in _MODEL_CACHE:
        model = model_utils.load_trained_model(model_path)
        cn_path = Path(model_path).parent / "class_names.json"
        names = load_class_names(cn_path) if cn_path.exists() else list(CLASS_NAMES)
        _MODEL_CACHE[model_path] = (model, names)
    return _MODEL_CACHE[model_path]


def classify(image: Image.Image, model_path: str, top_k: int = 3):
    """Gradio handler: PIL image -> (label_dict, status_text)."""
    if image is None:
        return {}, "Please upload a leaf image."

    model, class_names = get_model(model_path)
    img_size = int(model.input_shape[1]) or DEFAULT_IMG_SIZE

    # same preprocessing as src/predict.py: RGB, keep [0, 255]
    img = image.convert("RGB").resize((img_size, img_size), Image.Resampling.LANCZOS)
    batch = np.expand_dims(np.asarray(img, dtype=np.float32), axis=0)

    t0 = time.perf_counter()
    probs = model.predict(batch, verbose=0)[0]
    dt_ms = (time.perf_counter() - t0) * 1000.0

    order = np.argsort(-probs)[:top_k]
    label_dict = {display_name(class_names[int(i)]): float(probs[int(i)])
                  for i in order}
    top = order[0]
    status = (f"**{display_name(class_names[int(top)])}** "
              f"({probs[int(top)] * 100:.1f}% confident)  -  "
              f"inference {dt_ms:.1f} ms")
    return label_dict, status


EXAMPLES = (
    "This model recognises 15 classes across tomato (10), potato (3) and "
    "pepper (2). Upload a single leaf photo for best results - a plain "
    "background helps a lot."
)


def build_demo(model_path: str, top_k: int):
    import gradio as gr

    def _fn(image):
        return classify(image, model_path, top_k)

    with gr.Blocks(title="Plant Leaf Disease Classifier") as demo:
        gr.Markdown("# 🍃 Plant Leaf Disease Classifier\n"
                    "EfficientNetB2 transfer learning on PlantVillage (15 classes).")
        with gr.Row():
            with gr.Column():
                image_in = gr.Image(type="pil", label="Leaf photo")
                btn = gr.Button("Diagnose", variant="primary")
                gr.Markdown(EXAMPLES)
            with gr.Column():
                label_out = gr.Label(num_top_classes=top_k, label="Top predictions")
                text_out = gr.Markdown()
        btn.click(_fn, inputs=image_in, outputs=[label_out, text_out])
        image_in.change(_fn, inputs=image_in, outputs=[label_out, text_out])
        gr.Markdown("_Not a substitute for professional agronomic advice._")
    return demo


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Gradio demo for the leaf classifier.")
    p.add_argument("--model", default=str(_PROJECT_ROOT / "outputs" / "best_model.keras"))
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--share", action="store_true", help="create a public link")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not Path(args.model).exists():
        raise SystemExit(
            f"Model not found: {args.model}\n"
            "Train one first:  python src/train.py --data-dir data/prepared"
        )
    demo = build_demo(args.model, args.top_k)
    demo.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()

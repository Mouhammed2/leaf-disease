"""
Plant Leaf Disease Classifier - source package.

Modules:
    config          shared constants: the 15 class names and folder-name mapping
    dataset         loading, stratified splitting and tf.data pipelines
    model           EfficientNetB2 transfer-learning model builder
    plots           small matplotlib helpers (curves, confusion matrix)
    train           two-phase training entry point
    evaluate        test-set metrics, confusion matrix, classification report
    predict         single-image inference (top-k predictions)
    export_tflite   convert the trained Keras model to TFLite
"""

__version__ = "1.0.0"

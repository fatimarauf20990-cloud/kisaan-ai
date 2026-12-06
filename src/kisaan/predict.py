"""Single-image inference for the app. Models take raw RGB 0..255 images resized to config img_size."""
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps

from kisaan import models

log = logging.getLogger(__name__)

MIN_SIDE = 64
MIN_STD = 5.0
MAX_ASPECT = 4.0
DEFAULT_THRESHOLD = 0.6


def to_rgb(image):
    """Apply EXIF orientation and convert RGBA/grayscale/palette to RGB."""
    image = ImageOps.exif_transpose(image)
    if image.mode in ("RGBA", "LA", "P"):
        rgba = image.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[-1])
        return bg
    return image.convert("RGB")


def preprocess_pil(image, img_size):
    """PIL image -> float32 (img_size, img_size, 3) in 0..255.

    Uses tf.image.resize on a uint8 array, exactly like data.load_and_resize, because PIL's
    (antialiased) bilinear differs from TF's on large downscales (see tests/test_predict.py).
    """
    arr = np.asarray(to_rgb(image), dtype=np.uint8)
    return tf.image.resize(arr, [img_size, img_size], method="bilinear").numpy().astype(np.float32)


def validate_image(image):
    """Return a list of human-readable problems (empty list = looks fine)."""
    problems = []
    w, h = image.size
    if min(w, h) < MIN_SIDE:
        problems.append(f"Image is too small ({w}x{h}); at least {MIN_SIDE}x{MIN_SIDE} pixels are needed.")
    if max(w, h) / max(1, min(w, h)) > MAX_ASPECT:
        problems.append("Image has an extreme aspect ratio; please crop to the leaf.")
    if float(np.asarray(to_rgb(image).convert("L"), dtype=np.float32).std()) < MIN_STD:
        problems.append("Image is almost uniform; it does not look like a leaf photo.")
    return problems


def load_model(model_dir, config=None):
    """Load model.keras; if that fails (e.g. saved by a newer Keras on Colab), rebuild the
    architecture from config and load model.weights.h5 instead."""
    model_dir = Path(model_dir)
    if config is None:
        config = json.loads((model_dir / "config.json").read_text())
    try:
        return keras.models.load_model(model_dir / "model.keras", compile=False)
    except Exception as e:  # any failure: corrupt file, missing file, Keras version mismatch
        log.warning("Could not load %s (%s: %s); rebuilding the architecture and loading "
                    "model.weights.h5 instead. Saved with keras %s / tf %s; running keras %s / tf %s.",
                    model_dir / "model.keras", type(e).__name__, e, config.get("keras_version"),
                    config.get("tf_version", config.get("tensorflow_version")), keras.__version__, tf.__version__)
    num_classes, img_size = len(config["class_ids"]), config["img_size"]
    if config["model"] == "cnn":
        model = models.build_baseline_cnn(num_classes, img_size)
    elif config["model"] == "mobilenetv2":
        model = models.build_mobilenetv2(num_classes, img_size, weights=None)
    else:
        raise ValueError(f"Unknown model type in config: {config['model']!r}")
    model.load_weights(model_dir / "model.weights.h5")
    return model


@dataclass
class PredictionResult:
    top_k: list  # [(class_id, probability), ...] best first
    is_confident: bool
    problems: list = field(default_factory=list)
    threshold: float = DEFAULT_THRESHOLD


class KisaanPredictor:
    def __init__(self, model_dir):
        model_dir = Path(model_dir)
        self.config = json.loads((model_dir / "config.json").read_text())
        self.model = load_model(model_dir, self.config)
        self.class_ids = self.config["class_ids"]
        self.img_size = self.config["img_size"]
        self.threshold = self.config.get("confidence_threshold", DEFAULT_THRESHOLD)

    def validate_image(self, image):
        return validate_image(image)

    def predict(self, image, top_k=3):
        problems = validate_image(image)
        x = preprocess_pil(image, self.img_size)[None]
        probs = self.model(x, training=False).numpy()[0]
        order = np.argsort(probs)[::-1][:top_k]
        top = [(self.class_ids[i], float(probs[i])) for i in order]
        return PredictionResult(top_k=top, is_confident=bool(top[0][1] >= self.threshold and not problems),
                                problems=problems, threshold=self.threshold)

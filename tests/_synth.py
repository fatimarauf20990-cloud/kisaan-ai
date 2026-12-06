"""Helpers for tests: synthetic dataset + cached tiny trained model (shared across test files)."""
import sys
from pathlib import Path

SRC = str(Path(__file__).resolve().parents[1] / "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import numpy as np
import pandas as pd
from PIL import Image

CLASSES = ["crop_a__healthy", "crop_b__blight", "crop_c__rust"]
COLORS = [(40, 180, 60), (200, 60, 40), (60, 70, 200)]
_cache = {}


def make_dataset(root, per_class=12, size=(96, 80)):
    """Writes colored noisy JPEGs and a manifest; returns (manifest_path, images_dir)."""
    root = Path(root)
    images = root / "images"
    rng = np.random.default_rng(0)
    rows = []
    for ci, (cls, color) in enumerate(zip(CLASSES, COLORS)):
        (images / cls).mkdir(parents=True, exist_ok=True)
        for i in range(per_class):
            arr = np.clip(np.array(color) + rng.normal(0, 25, (size[1], size[0], 3)), 0, 255).astype(np.uint8)
            rel = f"{cls}/img_{i:02d}.jpg"
            Image.fromarray(arr).save(images / rel, quality=90)
            split = "train" if i < 8 else "val" if i < 10 else "test"
            rows.append({"filepath": rel, "raw_class": cls, "label": cls, "label_index": ci,
                         "split": split, "group_id": f"{cls}_{i}", "phash": f"{ci:04x}{i:012x}"})
    manifest = root / "manifest.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)
    return manifest, images


def trained_cnn(tmp_path_factory):
    """Dataset + 1-epoch CNN, built once per session. Returns dict(manifest, images, model_dir)."""
    if "cnn" not in _cache:
        from kisaan import train
        root = tmp_path_factory.mktemp("synth")
        manifest, images = make_dataset(root)
        model_dir = root / "cnn"
        train.main(["--model", "cnn", "--manifest", str(manifest), "--images-dir", str(images),
                    "--out", str(model_dir), "--epochs", "1", "--img-size", "32", "--batch-size", "8"])
        _cache["cnn"] = {"manifest": manifest, "images": images, "model_dir": model_dir}
    return _cache["cnn"]

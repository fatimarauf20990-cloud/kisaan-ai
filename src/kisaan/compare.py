"""Compare trained models: python -m kisaan.compare outputs/models/cnn outputs/models/mobilenetv2"""
import argparse
import json
import os
import time
from pathlib import Path

# Inference timing is batch-1, which is pathological with oneDNN on some CPUs; set before importing TensorFlow.
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import pandas as pd
import tensorflow as tf

from kisaan import data, predict


def mean_inference_ms(model, df, images_dir, img_size, n=20):
    """Mean latency per image on the default device (batch of 1, after a warm-up call)."""
    paths = [Path(images_dir) / p for p in df["filepath"].head(n)]
    xs = [data.load_and_resize(str(p), img_size).numpy()[None] for p in paths]
    model(xs[0], training=False)
    start = time.perf_counter()
    for x in xs:
        model(x, training=False)
    return (time.perf_counter() - start) / len(xs) * 1000


def detect_device():
    """'GPU' if TensorFlow sees a GPU (where the model runs), else 'CPU'."""
    return "GPU" if tf.config.list_physical_devices("GPU") else "CPU"


def compare(model_dirs, manifest, images_dir, split="test", out_dir="outputs"):
    df = data.read_manifest(manifest)
    sample = df[df.split == split]
    rows = []
    device = detect_device()
    for d in map(Path, model_dirs):
        config = json.loads((d / "config.json").read_text())
        metrics = json.loads((d / f"eval_{split}" / "metrics.json").read_text())
        model = predict.load_model(d, config)
        rows.append({
            "model": config["model"], "params": model.count_params(),
            "accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"],
            "top3_accuracy": metrics["top3_accuracy"],
            "train_time_s": config.get("training_time_seconds"),
            "model_size_mb": round((d / "model.keras").stat().st_size / 1e6, 2),
            "ms_per_image": round(mean_inference_ms(model, sample, images_dir, config["img_size"]), 1),
            "device": device,
        })
    table = pd.DataFrame(rows)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "model_comparison.csv", index=False)
    fmt = table.copy()
    for c in ("accuracy", "macro_f1", "top3_accuracy"):
        fmt[c] = fmt[c].map(lambda v: f"{v:.4f}")
    lines = ["| " + " | ".join(fmt.columns) + " |", "|" + "---|" * len(fmt.columns)]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in fmt.itertuples(index=False)]
    (out_dir / "model_comparison.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return table


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model_dirs", nargs="+")
    p.add_argument("--manifest", default=data.DEFAULT_MANIFEST)
    p.add_argument("--images-dir", default=data.DEFAULT_IMAGES_DIR)
    p.add_argument("--split", default="test")
    p.add_argument("--out-dir", default="outputs")
    a = p.parse_args(argv)
    return compare(a.model_dirs, a.manifest, a.images_dir, a.split, a.out_dir)


if __name__ == "__main__":
    main()

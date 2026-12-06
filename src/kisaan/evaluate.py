"""Evaluate a trained model on a split (default: test) and calibrate the confidence threshold on val.

    python -m kisaan.evaluate --model-dir outputs/models/mobilenetv2 [--split test]
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import keras
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix

from kisaan import data, predict

TARGET_ACCURACY = 0.95
MIN_COVERAGE = 0.5
MIN_CONFIDENCE_THRESHOLD = 0.5  # floor: the app's 'uncertain' path must be able to fire


def predict_probs(model, df, images_dir, img_size, batch_size=32):
    ds = data.make_dataset(df, images_dir, img_size, batch_size, training=False)
    return model.predict(ds, verbose=0)


def threshold_sweep(probs, y_true):
    """Accuracy-on-accepted and coverage for thresholds 0.00..0.99."""
    conf = probs.max(axis=1)
    correct = probs.argmax(axis=1) == y_true
    rows = []
    for t in np.round(np.arange(0, 1.0, 0.01), 2):
        acc_mask = conf >= t
        n = int(acc_mask.sum())
        rows.append({"threshold": float(t), "coverage": n / len(conf),
                     "accuracy": float(correct[acc_mask].mean()) if n else float("nan")})
    return pd.DataFrame(rows)


def choose_threshold(sweep):
    """Rule threshold, floored at MIN_CONFIDENCE_THRESHOLD.

    Rule: lowest threshold with accuracy-on-accepted >= 0.95; else best accuracy among thresholds
    with coverage >= 0.5. Returns (final_threshold, human-readable rule description).
    """
    ok = sweep[sweep.accuracy >= TARGET_ACCURACY]
    if len(ok):
        raw = float(ok.iloc[0].threshold)
        desc = f"val_acc>={TARGET_ACCURACY}"
    else:
        cand = sweep[sweep.coverage >= MIN_COVERAGE]
        raw = float(cand.loc[cand.accuracy.idxmax()].threshold)  # first max = lowest threshold
        desc = f"max_val_acc_with_coverage>={MIN_COVERAGE}"
    final = max(raw, MIN_CONFIDENCE_THRESHOLD)
    if final > raw:
        return final, f"{desc} (raw {raw:.2f}), floored at {MIN_CONFIDENCE_THRESHOLD:.2f}"
    return final, f"{desc} (raw {raw:.2f})"


def plot_threshold_curve(sweep, threshold, path):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(sweep.threshold, sweep.accuracy, label="accuracy on accepted")
    ax.plot(sweep.threshold, sweep.coverage, label="coverage")
    ax.axvline(threshold, color="red", linestyle="--", label=f"chosen = {threshold:.2f}")
    ax.set_xlabel("confidence threshold (val split)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_confusion(cm, class_ids, path):
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    n = len(class_ids)
    size = max(6, n * 0.28)
    fig, ax = plt.subplots(figsize=(size, size))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(class_ids, rotation=90, fontsize=5)
    ax.set_yticklabels(class_ids, fontsize=5)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("Confusion matrix (row-normalized)")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def top_confused_pairs(cm, class_ids, k=20):
    support = cm.sum(axis=1)
    rows = [{"true": class_ids[i], "predicted": class_ids[j], "count": int(cm[i, j]),
             "rate_of_true_class": float(cm[i, j] / support[i])}
            for i in range(len(cm)) for j in range(len(cm)) if i != j and cm[i, j] > 0]
    rows.sort(key=lambda r: -r["count"])
    return pd.DataFrame(rows[:k], columns=["true", "predicted", "count", "rate_of_true_class"])


def plot_misclassified(df, images_dir, y_true, y_pred, conf, class_ids, path, max_images=24):
    wrong = np.where(y_true != y_pred)[0][:max_images]
    if len(wrong) == 0:
        return False
    cols = 6
    rows = int(np.ceil(len(wrong) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.6, rows * 2.9), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, i in zip(axes.ravel(), wrong):
        img = Image.open(Path(images_dir) / df.iloc[i]["filepath"]).convert("RGB")
        img.thumbnail((256, 256))
        ax.imshow(img)
        ax.set_title(f"T: {class_ids[y_true[i]]}\nP: {class_ids[y_pred[i]]} ({conf[i]:.2f})", fontsize=6)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return True


def evaluate(model_dir, manifest, images_dir, split="test", batch_size=32):
    model_dir = Path(model_dir)
    config = json.loads((model_dir / "config.json").read_text())
    class_ids, img_size = config["class_ids"], config["img_size"]
    n = len(class_ids)
    model = predict.load_model(model_dir, config)

    df = data.read_manifest(manifest)
    assert data.class_ids_from_manifest(df) == class_ids, "manifest classes differ from model config"
    out = model_dir / f"eval_{split}"
    out.mkdir(parents=True, exist_ok=True)

    # --- metrics on the requested split
    sdf = df[df.split == split].reset_index(drop=True)
    probs = predict_probs(model, sdf, images_dir, img_size, batch_size)
    y_true = sdf["label_index"].to_numpy()
    y_pred = probs.argmax(axis=1)
    conf = probs.max(axis=1)
    k = min(3, n)
    topk = np.argsort(probs, axis=1)[:, -k:]
    top3 = float(np.mean([t in row for t, row in zip(y_true, topk)]))
    report = classification_report(y_true, y_pred, labels=list(range(n)), target_names=class_ids,
                                   output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(n)))
    pd.DataFrame(cm, index=class_ids, columns=class_ids).to_csv(out / "confusion_matrix.csv")
    plot_confusion(cm, class_ids, out / "confusion_matrix.png")
    top_confused_pairs(cm, class_ids).to_csv(out / "top_confused_pairs.csv", index=False)
    plot_misclassified(sdf, images_dir, y_true, y_pred, conf, class_ids, out / "misclassified.png")

    # --- confidence threshold, always from val
    if split == "val":
        vprobs, vy = probs, y_true
    else:
        vdf = df[df.split == "val"].reset_index(drop=True)
        vprobs, vy = predict_probs(model, vdf, images_dir, img_size, batch_size), vdf["label_index"].to_numpy()
    sweep = threshold_sweep(vprobs, vy)
    threshold, rule = choose_threshold(sweep)
    sweep.to_csv(out / "threshold_curve.csv", index=False)
    plot_threshold_curve(sweep, threshold, out / "threshold_curve.png")
    config["confidence_threshold"] = threshold
    config["confidence_threshold_rule"] = rule
    (model_dir / "config.json").write_text(json.dumps(config, indent=2))

    accepted = conf >= threshold
    metrics = {
        "split": split, "num_samples": int(len(sdf)),
        "accuracy": float((y_true == y_pred).mean()), "top3_accuracy": top3,
        "macro_avg": report["macro avg"], "weighted_avg": report["weighted avg"],
        "macro_precision": report["macro avg"]["precision"], "macro_recall": report["macro avg"]["recall"],
        "macro_f1": report["macro avg"]["f1-score"],
        "weighted_precision": report["weighted avg"]["precision"],
        "weighted_recall": report["weighted avg"]["recall"], "weighted_f1": report["weighted avg"]["f1-score"],
        "per_class": {c: report[c] for c in class_ids},
        "confidence_threshold": threshold, "confidence_threshold_rule": rule,
        "coverage_at_threshold": float(accepted.mean()),
        "accuracy_at_threshold": float((y_true == y_pred)[accepted].mean()) if accepted.any() else None,
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"{split}: acc={metrics['accuracy']:.4f} top3={top3:.4f} macroF1={metrics['macro_f1']:.4f} "
          f"threshold={threshold:.2f} ({rule})")
    return metrics


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-dir", required=True)
    p.add_argument("--manifest", default=data.DEFAULT_MANIFEST)
    p.add_argument("--images-dir", default=data.DEFAULT_IMAGES_DIR)
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--batch-size", type=int, default=32)
    a = p.parse_args(argv)
    return evaluate(a.model_dir, a.manifest, a.images_dir, a.split, a.batch_size)


if __name__ == "__main__":
    main()

"""Train a model. Uses the train split for fitting and the val split for validation ONLY (never test).

    python -m kisaan.train --model mobilenetv2 --epochs 10 --fine-tune-epochs 10 --fine-tune-layers 40 \
        --out outputs/models/mobilenetv2
"""
import argparse
import json
import os
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
import keras

from kisaan import data, models

DEFAULT_IMG_SIZE = {"cnn": 160, "mobilenetv2": 224}


def set_seeds(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    keras.utils.set_random_seed(seed)


def compile_model(model, lr):
    model.compile(
        optimizer=keras.optimizers.Adam(lr),
        loss="sparse_categorical_crossentropy",
        metrics=[keras.metrics.SparseCategoricalAccuracy(name="accuracy"),
                 keras.metrics.SparseTopKCategoricalAccuracy(k=3, name="top3_accuracy")])


def fit_stage(model, train_ds, val_ds, epochs, class_weight, ckpt_path, initial_best=None):
    """Fit one stage and return its history (floats).

    initial_best: val_loss a checkpoint must beat to be written (None = no bar). A stale checkpoint
    file from an earlier run is removed first, so the file exists afterwards only if this stage
    produced a best model. The caller decides which weights to load back (see select_final_stage).
    """
    ckpt_path = Path(ckpt_path)
    if ckpt_path.exists():
        ckpt_path.unlink()
    es_kwargs = {} if initial_best is None else {"baseline": float(initial_best)}
    ck_kwargs = {} if initial_best is None else {"initial_value_threshold": float(initial_best)}
    callbacks = [
        keras.callbacks.EarlyStopping("val_loss", patience=5, restore_best_weights=True, **es_kwargs),
        keras.callbacks.ReduceLROnPlateau("val_loss", factor=0.5, patience=2, min_lr=1e-7),
        keras.callbacks.ModelCheckpoint(str(ckpt_path), monitor="val_loss", save_best_only=True,
                                        save_weights_only=True, **ck_kwargs),
    ]
    h = model.fit(train_ds, validation_data=val_ds, epochs=epochs, class_weight=class_weight,
                  callbacks=callbacks, verbose=2)
    return {k: [float(v) for v in vals] for k, vals in h.history.items()}


def select_final_stage(stage1_best, stage2_best=None):
    """Which stage's best-val_loss weights to keep: returns (stage, best_val_loss).

    Stage 2 is kept only if it strictly beats stage 1 (ties go to stage 1).
    """
    if stage2_best is not None and stage2_best < stage1_best:
        return 2, float(stage2_best)
    return 1, float(stage1_best)


def plot_curves(history, boundaries, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, title in zip(axes, ("loss", "accuracy"), ("Loss", "Accuracy")):
        ax.plot(history[key], label="train")
        ax.plot(history["val_" + key], label="val")
        for b in boundaries:
            ax.axvline(b - 0.5, color="gray", linestyle="--", label="fine-tune start")
        ax.set_title(title)
        ax.set_xlabel("epoch")
        handles, labels = ax.get_legend_handles_labels()
        uniq = dict(zip(labels, handles))
        ax.legend(uniq.values(), uniq.keys())
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=["cnn", "mobilenetv2"], required=True)
    p.add_argument("--manifest", default=data.DEFAULT_MANIFEST)
    p.add_argument("--images-dir", default=data.DEFAULT_IMAGES_DIR)
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--fine-tune-epochs", type=int, default=0)
    p.add_argument("--fine-tune-layers", type=int, default=40)
    p.add_argument("--img-size", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-per-class", type=int, default=None, help="subsample per class (smoke tests)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--weights", choices=["imagenet", "none"], default="imagenet",
                   help="MobileNetV2 initial weights (none = random, for tests)")
    p.add_argument("--cache", action="store_true", help="cache decoded images in RAM")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    set_seeds(args.seed)
    img_size = args.img_size or DEFAULT_IMG_SIZE[args.model]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df = data.read_manifest(args.manifest)
    class_ids = data.class_ids_from_manifest(df)
    train_df = data.subsample_per_class(df[df.split == "train"], args.max_per_class, args.seed)
    val_df = data.subsample_per_class(df[df.split == "val"], args.max_per_class, args.seed)
    num_classes = len(class_ids)

    aug = models.build_augmentation(args.seed)
    train_ds = data.make_dataset(train_df, args.images_dir, img_size, args.batch_size, training=True,
                                 seed=args.seed, augmentation=aug, cache=args.cache)
    val_ds = data.make_dataset(val_df, args.images_dir, img_size, args.batch_size, cache=args.cache)
    class_weight = data.compute_class_weights(train_df, num_classes)

    start = time.time()
    boundaries = []
    if args.model == "cnn":
        model = models.build_baseline_cnn(num_classes, img_size)
    else:
        model = models.build_mobilenetv2(num_classes, img_size,
                                         None if args.weights == "none" else args.weights)
    compile_model(model, 1e-3)
    ckpt1, ckpt2 = out / "best_stage1.weights.h5", out / "best_stage2.weights.h5"
    history = fit_stage(model, train_ds, val_ds, args.epochs, class_weight, ckpt1)
    if ckpt1.exists():
        model.load_weights(ckpt1)
    stage1_best = min(history["val_loss"])
    stage2_best = None
    stages = [{"name": "frozen_base" if args.model == "mobilenetv2" else "train",
               "epochs": len(history["loss"])}]

    if args.model == "mobilenetv2" and args.fine_tune_epochs > 0:
        n = models.unfreeze_top_layers(model, args.fine_tune_layers)
        print(f"Fine-tuning: {n} trainable base layers")
        compile_model(model, 1e-5)  # must recompile after changing trainable flags
        boundaries.append(len(history["loss"]))
        h2 = fit_stage(model, train_ds, val_ds, args.fine_tune_epochs, class_weight, ckpt2,
                       initial_best=stage1_best)
        stage2_best = min(h2["val_loss"])
        for k, v in h2.items():
            history.setdefault(k, []).extend(v)
        stages.append({"name": "fine_tune", "epochs": len(h2["loss"])})
    train_seconds = time.time() - start

    final_stage, final_val_loss = select_final_stage(stage1_best, stage2_best)
    final_ckpt = ckpt2 if final_stage == 2 else ckpt1
    if final_ckpt.exists():
        model.load_weights(final_ckpt)
    print(f"Final weights from stage {final_stage} (val_loss {final_val_loss:.4f})")
    model.save(out / "model.keras")
    model.save_weights(out / "model.weights.h5")  # fallback if model.keras can't load in another Keras
    (out / "history.json").write_text(json.dumps(
        {"history": history, "stages": stages, "fine_tune_start_epoch": boundaries[0] if boundaries else None},
        indent=2))
    plot_curves(history, boundaries, out / "training_curves.png")
    config = {
        "model": args.model, "img_size": img_size, "class_ids": class_ids,
        "epochs_run": len(history["loss"]), "seed": args.seed, "batch_size": args.batch_size,
        "tensorflow_version": tf.__version__, "tf_version": tf.__version__,
        "keras_version": keras.__version__, "num_classes": num_classes,
        "builder": {"model": args.model, "img_size": img_size, "num_classes": num_classes},
        "final_weights_from_stage": final_stage,
        "best_val_loss_stage1": stage1_best, "best_val_loss_stage2": stage2_best,
        "best_val_loss_final": final_val_loss,
        "train_count": len(train_df), "val_count": len(val_df),
        "training_time_seconds": round(train_seconds, 1),
    }
    (out / "config.json").write_text(json.dumps(config, indent=2))
    print(f"Saved model and artifacts to {out}")
    return config


if __name__ == "__main__":
    main()

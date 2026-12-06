"""tf.data pipelines built from the manifest CSV."""
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight

DEFAULT_MANIFEST = "data/splits/manifest.csv"
DEFAULT_IMAGES_DIR = "data/images"


def read_manifest(path=DEFAULT_MANIFEST):
    return pd.read_csv(path)


def class_ids_from_manifest(df):
    """Ordered class id slugs; asserts label_index is contiguous 0..N-1."""
    pairs = df[["label_index", "label"]].drop_duplicates().sort_values("label_index")
    idx = pairs["label_index"].tolist()
    assert idx == list(range(len(idx))), f"label_index not contiguous 0..N-1: {idx}"
    assert pairs["label"].is_unique, "label_index/label mapping is not one-to-one"
    return pairs["label"].tolist()


def subsample_per_class(df, max_per_class, seed=42):
    if not max_per_class:
        return df
    shuffled = df.sample(frac=1, random_state=seed)
    return shuffled.groupby("label_index").head(max_per_class).reset_index(drop=True)


def load_and_resize(path, img_size):
    """THE image loader used by training/eval: JPEG/PNG -> RGB float32 0..255, (img_size, img_size, 3)."""
    data = tf.io.read_file(path)
    img = tf.io.decode_image(data, channels=3, expand_animations=False)
    img = tf.image.resize(img, [img_size, img_size], method="bilinear")
    return tf.cast(img, tf.float32)


def make_dataset(df, images_dir, img_size, batch_size=32, training=False, seed=42,
                 augmentation=None, cache=False):
    """Dataset of (image, label_index) batches. Shuffles only when training=True."""
    paths = [str(Path(images_dir) / p) for p in df["filepath"]]
    labels = df["label_index"].to_numpy(dtype=np.int32)
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training and not cache:
        ds = ds.shuffle(len(paths), seed=seed, reshuffle_each_iteration=True)
    if cache:
        # Cache as uint8 (4x less RAM than float32; matters on Colab's ~12 GB). Rounding to 0..255 ints
        # changes pixel values by <= 0.5, which is negligible for training.
        ds = ds.map(lambda p, y: (tf.cast(tf.round(load_and_resize(p, img_size)), tf.uint8), y),
                    num_parallel_calls=tf.data.AUTOTUNE)
        ds = ds.cache()
        if training:  # shuffle AFTER cache (otherwise cached order repeats) and while still uint8 (RAM)
            ds = ds.shuffle(len(paths), seed=seed, reshuffle_each_iteration=True)
        ds = ds.map(lambda x, y: (tf.cast(x, tf.float32), y), num_parallel_calls=tf.data.AUTOTUNE)
    else:
        ds = ds.map(lambda p, y: (load_and_resize(p, img_size), y), num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size)
    if training and augmentation is not None:
        ds = ds.map(lambda x, y: (augmentation(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


def compute_class_weights(train_df, num_classes):
    """sklearn 'balanced' weights as {class_index: weight}; absent classes get 1.0."""
    y = train_df["label_index"].to_numpy()
    present = np.unique(y)
    w = compute_class_weight("balanced", classes=present, y=y)
    out = {i: 1.0 for i in range(num_classes)}
    out.update({int(c): float(v) for c, v in zip(present, w)})
    return out

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pytest
import keras

from kisaan import models


def _check(model, size, n):
    x = np.random.default_rng(0).uniform(0, 255, (2, size, size, 3)).astype("float32")
    p = model.predict(x, verbose=0)
    assert p.shape == (2, n)
    np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=1e-4)
    assert model.input_shape == (None, size, size, 3)


def test_cnn_shape_and_softmax():
    _check(models.build_baseline_cnn(5, 32), 32, 5)


def test_mobilenet_shape_and_softmax():
    _check(models.build_mobilenetv2(5, 64, weights=None), 64, 5)


def test_unfreeze_keeps_batchnorm_frozen():
    m = models.build_mobilenetv2(3, 64, weights=None)
    base = m.get_layer(models.BASE_NAME)
    assert not any(l.trainable for l in base.layers)
    n = models.unfreeze_top_layers(m, 30)
    assert n > 0
    assert all(not l.trainable for l in base.layers if isinstance(l, keras.layers.BatchNormalization))
    assert all(not l.trainable for l in base.layers[:-30])
    assert any(l.trainable for l in base.layers[-30:])


def test_augmentation_not_in_saved_model():
    m = models.build_baseline_cnn(3, 32)
    assert not any("random" in l.name for l in m.layers)
    aug = models.build_augmentation(1)
    x = np.random.default_rng(0).uniform(0, 255, (4, 32, 32, 3)).astype("float32")
    assert aug(x, training=True).shape == x.shape

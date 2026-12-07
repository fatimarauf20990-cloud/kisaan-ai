import os
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from _synth import trained_cnn

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


def _run(monkeypatch, root):
    monkeypatch.setenv("KISAAN_MODELS_DIR", str(root))
    at = AppTest.from_file(APP, default_timeout=120).run()
    return at


def test_app_no_models(monkeypatch, tmp_path):
    at = _run(monkeypatch, tmp_path / "none")
    assert not at.exception
    assert at.title[0].value == "Kisaan AI"
    assert any("No trained model" in i.value for i in at.info)
    assert any("educational prototype" in c.value for c in at.caption)


def test_app_with_model(monkeypatch, tmp_path, tmp_path_factory):
    t = trained_cnn(tmp_path_factory)
    root = tmp_path / "models"
    root.mkdir()
    import shutil
    shutil.copytree(t["model_dir"], root / "cnn")
    at = _run(monkeypatch, root)
    assert not at.exception
    assert at.selectbox[0].options == ["cnn"]
    assert any("Supported crops" in e.label for e in at.expander)


def test_prediction_through_helpers(tmp_path_factory):
    from PIL import Image
    from kisaan import app_helpers as H
    from kisaan.predict import KisaanPredictor
    t = trained_cnn(tmp_path_factory)
    pred = KisaanPredictor(t["model_dir"])
    img = Image.open(next(t["images"].rglob("*.jpg")))
    out = H.format_result(pred.predict(img, top_k=3), disease_info={})
    assert len(out["top3"]) == 3
    assert out["confident"] == (out["label"] is not None)
    assert abs(sum(x["probability"] for x in out["top3"]) - 1) < 1e-4  # 3 classes only


def test_cached_dataset_is_float32(tmp_path_factory):
    import tensorflow as tf
    from kisaan import data
    t = trained_cnn(tmp_path_factory)
    df = data.read_manifest(t["manifest"])
    ds = data.make_dataset(df[df.split == "train"], t["images"], 32, 8, training=True, cache=True)
    x, _ = next(iter(ds))
    assert x.dtype == tf.float32 and float(tf.reduce_max(x)) > 1.0


def test_onednn_disabled_before_kisaan_import():
    from pathlib import Path
    src = (Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py").read_text(encoding="utf8")
    assert src.index("TF_ENABLE_ONEDNN_OPTS") < src.index("from kisaan")


def test_app_metrics_without_macro_f1(monkeypatch, tmp_path, tmp_path_factory):
    import json
    import shutil
    t = trained_cnn(tmp_path_factory)
    root = tmp_path / "models"
    root.mkdir()
    shutil.copytree(t["model_dir"], root / "cnn")
    mdir = root / "cnn" / "eval_test"
    mdir.mkdir(exist_ok=True)
    (mdir / "metrics.json").write_text(json.dumps({"accuracy": 0.9}))
    at = _run(monkeypatch, root)
    assert not at.exception

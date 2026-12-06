import io
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pytest
from PIL import Image

import _synth
from kisaan import data, predict


@pytest.fixture(scope="module")
def cnn(tmp_path_factory):
    return _synth.trained_cnn(tmp_path_factory)


def test_tf_vs_predict_preprocessing_close(tmp_path):
    # smooth, photo-like 800x1000 image (gradients + soft blobs); sharp random noise would mostly
    # measure JPEG-decoder differences between TF and PIL
    yy, xx = np.mgrid[0:800, 0:1000].astype(np.float32)
    arr = np.stack([128 + 100 * np.sin(xx / 90 + c) * np.cos(yy / 70 - c) for c in range(3)], axis=-1)
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    # 1) lossless PNG isolates the resize step: must match TF essentially exactly
    png = tmp_path / "s.png"
    Image.fromarray(arr).save(png)
    ref = data.load_and_resize(str(png), 224).numpy()
    got = predict.preprocess_pil(Image.open(png), 224)
    assert got.shape == ref.shape == (224, 224, 3)
    assert np.abs(got - ref).max() < 3.0
    # 2) JPEG adds small decoder differences (TF vs PIL libjpeg); still near-identical
    jpg = tmp_path / "s.jpg"
    Image.fromarray(arr).save(jpg, quality=92)
    ref = data.load_and_resize(str(jpg), 224).numpy()
    got = predict.preprocess_pil(Image.open(jpg), 224)
    print("JPEG max/mean abs diff preprocess_pil vs TF:", np.abs(got - ref).max(), np.abs(got - ref).mean())
    assert np.abs(got - ref).max() < 6.0 and np.abs(got - ref).mean() < 1.5
    # informational: plain PIL bilinear (antialiased) on the same image
    pil = np.asarray(Image.open(jpg).convert("RGB").resize((224, 224), Image.BILINEAR), dtype=np.float32)
    print("JPEG max/mean abs diff PIL bilinear vs TF:", np.abs(pil - ref).max(), np.abs(pil - ref).mean())


def test_validate_image():
    assert predict.validate_image(Image.fromarray(np.random.randint(0, 255, (200, 200, 3), dtype=np.uint8))) == []
    assert predict.validate_image(Image.new("RGB", (30, 30), (10, 10, 10)))  # small + uniform
    noisy = Image.fromarray(np.random.randint(0, 255, (50, 400, 3), dtype=np.uint8))
    assert any("aspect" in p for p in predict.validate_image(noisy))
    assert any("uniform" in p for p in predict.validate_image(Image.new("RGB", (200, 200), (0, 128, 0))))


def test_preprocess_modes():
    ref = None
    for mode in ("RGB", "L", "RGBA", "P"):
        out = predict.preprocess_pil(Image.new(mode, (70, 90)), 32)
        assert out.shape == (32, 32, 3) and out.dtype == np.float32, mode
        assert out.min() >= 0.0 and out.max() <= 255.0, mode
        ref = ref if ref is not None else out.shape
        assert out.shape == ref
    # a real photo-like RGB image and its L / RGBA conversions stay in range and same shape/dtype
    rgb = Image.fromarray(np.random.RandomState(0).randint(0, 256, (90, 70, 3), dtype=np.uint8))
    outs = [predict.preprocess_pil(im, 32) for im in (rgb, rgb.convert("L"), rgb.convert("RGBA"))]
    for o in outs:
        assert o.shape == outs[0].shape == (32, 32, 3) and o.dtype == np.float32 == outs[0].dtype
        assert 0.0 <= o.min() and o.max() <= 255.0
    np.testing.assert_allclose(outs[0], outs[2], atol=1e-3)  # opaque RGBA == RGB


def test_exif_orientation():
    img = Image.new("RGB", (100, 60), (255, 0, 0))
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 CW on display
    buf = io.BytesIO()
    img.save(buf, "JPEG", exif=exif)
    buf.seek(0)
    assert predict.to_rgb(Image.open(buf)).size == (60, 100)


def test_predictor(cnn):
    from kisaan import evaluate
    evaluate.evaluate(cnn["model_dir"], cnn["manifest"], cnn["images"], "val", batch_size=8)
    p = predict.KisaanPredictor(cnn["model_dir"])
    img = Image.open(cnn["images"] / _synth.CLASSES[0] / "img_00.jpg")
    r = p.predict(img, top_k=3)
    assert len(r.top_k) == 3 and r.top_k[0][0] in _synth.CLASSES
    assert abs(sum(pr for _, pr in r.top_k) - 1.0) < 1e-3
    assert r.top_k[0][1] >= r.top_k[1][1]
    assert isinstance(r.is_confident, bool) and r.problems == []
    assert p.threshold == p.config["confidence_threshold"]


def test_not_confident_when_problems(cnn):
    p = predict.KisaanPredictor(cnn["model_dir"])
    p.threshold = 0.0  # any top1 passes the threshold, so only the problems can veto
    ok_img = Image.open(cnn["images"] / _synth.CLASSES[0] / "img_00.jpg")
    assert p.predict(ok_img).is_confident is True
    bad = Image.new("RGB", (30, 30), (10, 10, 10))  # too small and uniform
    r = p.predict(bad)
    assert r.problems and r.is_confident is False


def test_fallback_loads_weights_when_keras_file_unusable(cnn, tmp_path):
    import shutil
    src = cnn["model_dir"]
    assert (src / "model.weights.h5").exists()
    cfg = json.loads((src / "config.json").read_text())
    assert cfg["keras_version"] and cfg["tf_version"] and cfg["builder"]["model"] == "cnn"
    img = Image.open(cnn["images"] / _synth.CLASSES[1] / "img_00.jpg")
    expected = predict.KisaanPredictor(src).predict(img, top_k=3)
    for mode in ("missing", "corrupt"):
        d = tmp_path / mode
        shutil.copytree(src, d)
        if mode == "missing":
            (d / "model.keras").unlink()
        else:
            (d / "model.keras").write_bytes(b"not a keras file")
        got = predict.KisaanPredictor(d).predict(img, top_k=3)
        assert [c for c, _ in got.top_k] == [c for c, _ in expected.top_k]
        np.testing.assert_allclose([p for _, p in got.top_k], [p for _, p in expected.top_k], atol=1e-6)

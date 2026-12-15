import json

from kisaan import app_helpers as H
from kisaan.predict import PredictionResult


def test_find_models(tmp_path):
    assert H.find_models(tmp_path / "missing") == []
    for name, files in {"a": ["model.keras", "config.json"], "b": ["model.keras"], "c": []}.items():
        (tmp_path / name).mkdir()
        for f in files:
            (tmp_path / name / f).write_text("x")
    (tmp_path / "file.txt").write_text("x")
    assert H.find_models(tmp_path) == ["a"]


def test_default_model_index():
    assert H.default_model_index(["cnn", "mobilenetv2"]) == 1
    assert H.default_model_index(["cnn", "x"]) == 0


def test_models_root_env(monkeypatch, tmp_path):
    monkeypatch.setenv(H.MODELS_DIR_ENV, str(tmp_path))
    assert H.models_root() == tmp_path
    monkeypatch.delenv(H.MODELS_DIR_ENV)
    assert H.models_root() == H.DEFAULT_MODELS_DIR


def test_confident_result():
    r = PredictionResult(top_k=[("tomato__late_blight", 0.9), ("tomato__healthy", 0.06),
                                ("tomato__early_blight", 0.02)], is_confident=True, threshold=0.6)
    out = H.format_result(r)
    assert out["confident"] and out["label"] == "Tomato — Late blight"
    assert out["crop"] == "Tomato" and out["is_healthy"] is False
    assert out["confidence"] == 0.9 and len(out["top3"]) == 3
    assert out["info"]["summary"] and out["info"]["type"]


def test_healthy_result():
    r = PredictionResult(top_k=[("apple__healthy", 0.95)], is_confident=True)
    assert H.format_result(r)["is_healthy"] is True


def test_prevention_for_supported_classes():
    for entry in H.CLASSES:
        r = PredictionResult(top_k=[(entry.id, 0.95)], is_confident=True)
        tips = H.format_result(r)["prevention"]
        assert len(set(tips)) == 3 and all(tips)
    assert H.prevention_tips("spider_mites") != H.prevention_tips("brown_spot")
    unknown = PredictionResult(top_k=[("unknown", 0.95)], is_confident=True)
    assert not H.format_result(unknown)["prevention"]


def test_uncertain_result_has_no_label():
    r = PredictionResult(top_k=[("tomato__late_blight", 0.3), ("tomato__healthy", 0.2)],
                         is_confident=False, problems=["small"])
    out = H.format_result(r)
    assert not out["confident"]
    assert not out["prevention"]
    assert out["label"] is None and out["confidence"] is None and out["info"] is None
    assert out["message"] == H.UNCERTAIN_MESSAGE
    assert len(out["top3"]) == 2 and out["problems"] == ["small"]


def test_model_summary(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"img_size": 160, "confidence_threshold": 0.7}))
    s = H.model_summary(tmp_path)
    assert s["img_size"] == 160 and s["test_accuracy"] is None
    (tmp_path / "eval_test").mkdir()
    (tmp_path / "eval_test" / "metrics.json").write_text(json.dumps({"accuracy": 0.9, "macro_f1": 0.8}))
    s = H.model_summary(tmp_path)
    assert s["test_accuracy"] == 0.9 and s["test_macro_f1"] == 0.8


def test_crops_and_classes():
    d = H.crops_and_classes()
    assert len(d) == 12 and sum(len(v) for v in d.values()) == 52


def test_uncertain_valid_photo_has_per_match_prevention():
    r = PredictionResult(top_k=[("cherry__leaf_scorch", .734), ("pear__fire_blight", .213),
                                ("loquat__leaf_spot", .033)], is_confident=False, threshold=.76)
    out = H.format_result(r)
    assert out["label"] is None and out["message"]
    tips = [m["prevention"] for m in out["top3"]]
    assert len(set(tips)) == 3 and all(tips)
    r.problems = ["uniform image"]
    assert not any(m["prevention"] for m in H.format_result(r)["top3"])

import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import pytest

import _synth
from kisaan import compare, data, evaluate, train


@pytest.fixture(scope="module")
def cnn(tmp_path_factory):
    return _synth.trained_cnn(tmp_path_factory)


def test_class_ids_and_weights(cnn):
    df = data.read_manifest(cnn["manifest"])
    assert data.class_ids_from_manifest(df) == _synth.CLASSES
    w = data.compute_class_weights(df[df.split == "train"], 3)
    assert set(w) == {0, 1, 2} and all(abs(v - 1.0) < 1e-6 for v in w.values())


def test_train_outputs(cnn):
    d = cnn["model_dir"]
    for f in ("model.keras", "history.json", "training_curves.png", "config.json"):
        assert (d / f).exists(), f
    cfg = json.loads((d / "config.json").read_text())
    assert cfg["class_ids"] == _synth.CLASSES and cfg["train_count"] == 24 and cfg["val_count"] == 6
    for k in ("model", "img_size", "epochs_run", "seed", "batch_size", "tensorflow_version",
              "training_time_seconds", "keras_version", "tf_version", "builder",
              "final_weights_from_stage", "best_val_loss_stage1", "best_val_loss_stage2"):
        assert k in cfg
    assert cfg["final_weights_from_stage"] == 1 and cfg["best_val_loss_stage2"] is None
    assert (d / "model.weights.h5").exists()


def test_evaluate_and_predict(cnn):
    m = evaluate.evaluate(cnn["model_dir"], cnn["manifest"], cnn["images"], "test", batch_size=8)
    for k in ("accuracy", "top3_accuracy", "macro_f1", "weighted_f1", "macro_precision", "macro_recall",
              "per_class", "coverage_at_threshold", "accuracy_at_threshold", "confidence_threshold"):
        assert k in m
    assert set(m["per_class"]) == set(_synth.CLASSES)
    out = cnn["model_dir"] / "eval_test"
    for f in ("metrics.json", "confusion_matrix.png", "confusion_matrix.csv", "top_confused_pairs.csv",
              "threshold_curve.png"):
        assert (out / f).exists(), f
    cfg = json.loads((cnn["model_dir"] / "config.json").read_text())
    assert 0.5 <= cfg["confidence_threshold"] < 1.0 and "class_ids" in cfg
    assert "floored" in cfg["confidence_threshold_rule"] or "raw" in cfg["confidence_threshold_rule"]  # other keys kept


def test_compare(cnn, tmp_path):
    evaluate.evaluate(cnn["model_dir"], cnn["manifest"], cnn["images"], "test", batch_size=8)
    t = compare.compare([cnn["model_dir"]], cnn["manifest"], cnn["images"], out_dir=tmp_path)
    assert (tmp_path / "model_comparison.csv").exists() and (tmp_path / "model_comparison.md").exists()
    assert t.loc[0, "params"] > 0
    assert "cpu_ms_per_image" not in t.columns and t.loc[0, "ms_per_image"] > 0
    assert t.loc[0, "device"] in ("CPU", "GPU")
    metrics = json.loads((cnn["model_dir"] / "eval_test" / "metrics.json").read_text())
    assert t.loc[0, "accuracy"] == pytest.approx(metrics["accuracy"])
    assert t.loc[0, "macro_f1"] == pytest.approx(metrics["macro_f1"])
    assert t.loc[0, "top3_accuracy"] == pytest.approx(metrics["top3_accuracy"])
    saved = pd.read_csv(tmp_path / "model_comparison.csv")
    assert saved.loc[0, "accuracy"] == pytest.approx(metrics["accuracy"])
    assert saved.loc[0, "macro_f1"] == pytest.approx(metrics["macro_f1"])


def test_threshold_rules():
    # perfect predictions: raw rule threshold is 0.00, but the final one is floored at 0.50
    probs = np.array([[0.9, 0.1], [0.2, 0.8], [0.7, 0.3], [0.4, 0.6]])
    sweep = evaluate.threshold_sweep(probs, np.array([0, 1, 0, 1]))
    th, rule = evaluate.choose_threshold(sweep)
    assert th == evaluate.MIN_CONFIDENCE_THRESHOLD == 0.5
    assert "raw 0.00" in rule and "floored at 0.50" in rule
    # low-confidence wrong answers get filtered out by a higher threshold (above the floor)
    probs = np.array([[0.9, 0.1], [0.8, 0.2], [0.55, 0.45], [0.52, 0.48]])
    sweep = evaluate.threshold_sweep(probs, np.array([0, 0, 1, 1]))
    th, rule = evaluate.choose_threshold(sweep)
    assert th == 0.56 and rule.startswith("val_acc>=") and "floored" not in rule
    # fallback rule (target never reached) is floored too
    probs = np.array([[0.6, 0.4], [0.6, 0.4]])
    sweep = evaluate.threshold_sweep(probs, np.array([1, 0]))  # accuracy 0.5 everywhere
    th, rule = evaluate.choose_threshold(sweep)
    assert th == 0.5 and rule.startswith("max_val_acc") and "floored at 0.50" in rule


def test_mobilenet_with_finetune(tmp_path):
    manifest, images = _synth.make_dataset(tmp_path)
    out = tmp_path / "mnv2"
    cfg = train.main(["--model", "mobilenetv2", "--weights", "none", "--manifest", str(manifest),
                      "--images-dir", str(images), "--out", str(out), "--epochs", "1",
                      "--fine-tune-epochs", "1", "--fine-tune-layers", "10", "--img-size", "64",
                      "--batch-size", "8", "--max-per-class", "6"])
    assert cfg["epochs_run"] == 2
    h = json.loads((out / "history.json").read_text())
    assert h["fine_tune_start_epoch"] == 1 and len(h["history"]["val_loss"]) == 2
    assert (out / "model.keras").exists() and (out / "model.weights.h5").exists()
    cfg2 = json.loads((out / "config.json").read_text())
    assert cfg2["final_weights_from_stage"] in (1, 2)
    assert cfg2["best_val_loss_final"] == min(cfg2["best_val_loss_stage1"], cfg2["best_val_loss_stage2"])


def test_select_final_stage():
    assert train.select_final_stage(0.5, None) == (1, 0.5)
    assert train.select_final_stage(0.5, 0.4) == (2, 0.4)
    assert train.select_final_stage(0.5, 0.6) == (1, 0.5)  # worse fine-tune must not win
    assert train.select_final_stage(0.5, 0.5) == (1, 0.5)  # tie -> stage 1


def test_stage2_checkpoint_not_written_when_it_cannot_beat_stage1(tmp_path):
    from kisaan import models
    manifest, images = _synth.make_dataset(tmp_path)
    df = data.read_manifest(manifest)
    tr, va = df[df.split == "train"], df[df.split == "val"]
    ds_t = data.make_dataset(tr, images, 32, 8, training=True, seed=0)
    ds_v = data.make_dataset(va, images, 32, 8)
    model = models.build_baseline_cnn(3, 32)
    train.compile_model(model, 1e-3)
    ck = tmp_path / "ck.weights.h5"
    ck.write_bytes(b"stale")  # stale file from an earlier run must be removed
    train.fit_stage(model, ds_t, ds_v, 2, None, ck, initial_best=-1.0)  # impossible bar
    assert not ck.exists()
    train.fit_stage(model, ds_t, ds_v, 1, None, ck, initial_best=1e9)  # trivially beaten
    assert ck.exists()

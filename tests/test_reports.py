"""Tests for tools/build_report.py and tools/build_slides.py.

The synthetic outputs tree is produced by the real train/evaluate/compare code on the tiny model of
tests/_synth.py (so the JSON/CSV/PNG keys are the real ones); only the EDA files, which need the raw
dataset, are written by hand using the keys of data_prep.
"""
import json
import shutil
import sys
from pathlib import Path

import pytest
from docx import Document
from pptx import Presentation
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "src"))

import _synth  # noqa: E402
import build_report  # noqa: E402
import build_slides  # noqa: E402
import report_data  # noqa: E402


def _png(path, color=(200, 220, 220), size=(400, 300)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path)


def make_outputs(out, cnn):
    """Build a complete synthetic outputs/ tree under `out` from the tiny trained model `cnn`."""
    from kisaan import compare, evaluate
    evaluate.evaluate(cnn["model_dir"], cnn["manifest"], cnn["images"], "test", batch_size=8)
    out = Path(out)
    for name in ("cnn", "mobilenetv2"):
        dst = out / "models" / name
        shutil.copytree(cnn["model_dir"], dst, dirs_exist_ok=True)
        cfg = json.loads((dst / "config.json").read_text())
        cfg["model"] = name
        (dst / "config.json").write_text(json.dumps(cfg))
        if not (dst / "eval_test" / "misclassified.png").exists():  # written only when errors exist
            _png(dst / "eval_test" / "misclassified.png")
    compare.compare([out / "models" / "cnn", out / "models" / "mobilenetv2"], cnn["manifest"], cnn["images"],
                    out_dir=out)
    eda = out / "eda"
    eda.mkdir(parents=True, exist_ok=True)
    clusters = [[{"filepath": "A/1.jpg", "label": "crop_a__healthy", "raw_class": "A"},
                 {"filepath": "B/2.jpg", "label": "crop_b__blight", "raw_class": "B"}]]
    (eda / "official_split_audit.json").write_text(json.dumps({
        "n_sampled": 200, "seed": 0, "n_exact": 114, "n_within_confirm_threshold": 155, "confirm_threshold": 44,
        "pct_exact": 57.0, "pct_within_confirm_threshold": 77.5, "method": "m", "train_zip_url": "u"}))
    (eda / "split_summary.json").write_text(json.dumps({
        "n_conflict_candidate_pairs": 9, "n_conflict_confirmed_pairs": 5, "conflict_candidate_threshold": 10,
        "conflict_confirm_threshold": 20, "n_label_conflict_clusters": 1, "n_label_conflict_images": 2,
        "label_conflicts": clusters, "n_images": 36, "split_counts": {"train": 24, "val": 6, "test": 6},
        "n_classes": 3, "n_groups": 34, "n_duplicate_groups": 2, "n_images_in_duplicate_groups": 4,
        "n_corrupt": 0, "corrupt_files": [], "phash_hamming_threshold": 6, "seed": 42,
        "split_ratios": {"train": 0.7, "val": 0.15, "test": 0.15}, "smallest_test_class": "crop_a__healthy",
        "smallest_test_class_count": 2, "n_exact_duplicate_groups": 1, "n_images_in_exact_duplicate_groups": 2,
        "n_exact_duplicate_groups_across_classes": 1}))
    (eda / "class_counts.csv").write_text("class,total,train,val,test,n_groups\ncrop_a__healthy,12,8,2,2,12\n")
    (eda / "label_conflicts.csv").write_text(
        "cluster_id,filepath,raw_class,label\n0,A/1.jpg,A,crop_a__healthy\n0,B/2.jpg,B,crop_b__blight\n")
    (eda / "label_conflict_pairs.csv").write_text(
        "filepath_a,label_a,filepath_b,label_b,d64,d256,confirmed\nA/1.jpg,crop_a__healthy,B/2.jpg,crop_b__blight,0,3,True\n")
    for f in ("class_distribution.png", "sample_grid.png", "label_conflict_examples.png"):
        _png(eda / f)
    return out


def docx_text(path):
    d = Document(str(path))
    parts = [p.text for p in d.paragraphs]
    for t in d.tables:
        for row in t.rows:
            parts += [c.text for c in row.cells]
    for s in d.sections:
        parts += [p.text for p in s.header.paragraphs]
    return "\n".join(parts), d


def pptx_text(prs):
    parts = []
    for s in prs.slides:
        for sh in s.shapes:
            if sh.has_text_frame:
                parts.append(sh.text_frame.text)
            if getattr(sh, "has_table", False) and sh.has_table:
                parts += [c.text for r in sh.table.rows for c in r.cells]
    return "\n".join(parts)


@pytest.fixture(scope="module")
def outputs(tmp_path_factory):
    cnn = _synth.trained_cnn(tmp_path_factory)
    return make_outputs(tmp_path_factory.mktemp("outputs"), cnn)


def test_report_full(outputs, tmp_path):
    out, bundle = build_report.build_report(outputs, tmp_path / "r.docx")
    text, doc = docx_text(out)
    for h in ("Abstract", "1 Introduction", "2 Dataset", "3 Methodology", "4 Results", "5 Discussion",
              "6 Prototype application", "7 Limitations and ethical safeguards", "8 Conclusion and future work",
              "References", "Appendix: How to run", "Data audit findings"):
        assert h in text, h
    metrics = json.loads((outputs / "models" / "cnn" / "eval_test" / "metrics.json").read_text())
    assert f"{metrics['accuracy']:.4f}" in text  # number from metrics.json (metrics table)
    assert f"{metrics['accuracy'] * 100:.1f}%" in text  # abstract
    assert "Figure 1:" in text and "Table 1:" in text
    assert "Kisaan AI • Final Report" in text
    assert "[SCREENSHOT: app result page]" in text
    assert "[MISSING" not in text
    assert bundle.warnings == []
    assert "Khan, M. S." in text and "Pedregosa" in text
    assert len(doc.inline_shapes) >= 8
    assert all(s.width <= 6.3 * 914400 for s in doc.inline_shapes)


def test_report_missing_inputs_do_not_crash(tmp_path):
    empty = tmp_path / "empty_outputs"
    empty.mkdir()
    out, bundle = build_report.build_report(empty, tmp_path / "r.docx")
    text, _ = docx_text(out)
    assert "[MISSING: outputs/eda/split_summary.json]" in text
    assert "[MISSING: outputs/models/cnn/eval_test/metrics.json]" in text
    assert "[MISSING: outputs/model_comparison.csv]" in text
    assert bundle.warnings and "4 Results" in text


def test_report_partial_missing(outputs, tmp_path):
    part = tmp_path / "part"
    shutil.copytree(outputs, part)
    (part / "models" / "mobilenetv2" / "eval_test" / "metrics.json").unlink()
    (part / "eda" / "label_conflict_examples.png").unlink()
    (part / "eda" / "label_conflict_pairs.csv").unlink()
    out, bundle = build_report.build_report(part, tmp_path / "r.docx")
    text, _ = docx_text(out)
    assert "[MISSING: outputs/models/mobilenetv2/eval_test/metrics.json]" in text
    assert "[MISSING: outputs/eda/label_conflict_examples.png]" in text
    assert any("metrics.json" in w for w in bundle.warnings)
    # the model that still has metrics is the best model
    assert report_data.load(part).best_model().name == "cnn"


def test_report_cli(outputs, tmp_path, capsys):
    out = tmp_path / "sub" / "r.docx"
    build_report.main(["--outputs-dir", str(outputs), "--out", str(out)])
    assert out.exists() and "No missing inputs" in capsys.readouterr().out


def test_same_crop_error_share():
    import pandas as pd
    b = report_data.Bundle(outputs_dir=Path("."))
    m = report_data.ModelData("x", Path("."), b)
    ids = ["apple__a", "apple__b", "pear__a"]
    m.cm = pd.DataFrame([[5, 2, 1], [0, 4, 0], [3, 0, 6]], index=ids, columns=ids)
    s = m.same_crop_error_share()
    assert s == {"same": 2, "total": 6, "share": 2 / 6}


def test_slides_full(outputs, tmp_path):
    out, bundle = build_slides.build_slides(outputs, tmp_path / "s.pptx")
    prs = Presentation(str(out))
    assert len(prs.slides) == 12
    assert abs(prs.slide_width / prs.slide_height - 16 / 9) < 0.01
    for s in prs.slides:
        assert s.notes_slide.notes_text_frame.text.strip()
    text = pptx_text(prs)
    metrics = json.loads((outputs / "models" / "cnn" / "eval_test" / "metrics.json").read_text())
    assert f"{metrics['accuracy'] * 100:.1f}%" in text
    for word in ("Problem and aim", "Our pipeline", "Upload", "Expert confirmation", "Questions"):
        assert word in text
    assert "[MISSING" not in text and "[SCREENSHOT: app result page]" in text
    assert bundle.warnings == []


def test_core_properties(tmp_path):
    empty = tmp_path / "e"
    empty.mkdir()
    dpath, _ = build_report.build_report(empty, tmp_path / "r.docx")
    ppath, _ = build_slides.build_slides(empty, tmp_path / "s.pptx")
    for cp in (Document(str(dpath)).core_properties, Presentation(str(ppath)).core_properties):
        assert cp.author == "Muhammad Hassan, Fatima Rauf"
        assert cp.last_modified_by == "Fatima Rauf"
        assert cp.comments == ""
        assert cp.subject == "Crop-leaf disease screening with computer vision"


def test_slides_missing_inputs_do_not_crash(tmp_path):
    empty = tmp_path / "e"
    empty.mkdir()
    out, bundle = build_slides.build_slides(empty, tmp_path / "s.pptx")
    prs = Presentation(str(out))
    assert len(prs.slides) == 12
    assert "[MISSING: outputs/model_comparison.csv]" in pptx_text(prs)
    assert bundle.warnings


def test_missing_history_is_graceful(outputs, tmp_path):
    """Colab runs kept no history.json / training_curves.png: no placeholders, no under-trained claim."""
    part = tmp_path / "nohist"
    shutil.copytree(outputs, part)
    for name in ("cnn", "mobilenetv2"):
        (part / "models" / name / "history.json").unlink()
        (part / "models" / name / "training_curves.png").unlink()
    out, bundle = build_report.build_report(part, tmp_path / "r.docx")
    text, _ = docx_text(out)
    assert bundle.warnings == []
    assert "[MISSING" not in text
    assert "under-trained" not in text and "Training curves of" not in text
    assert text.count("Per-epoch training logs from the Google Colab runs were not kept") == 1
    sout, sb = build_slides.build_slides(part, tmp_path / "s.pptx")
    stext = pptx_text(Presentation(str(sout)))
    assert "[MISSING" not in stext and "under-trained" not in stext
    assert sb.warnings == []


def test_hardware_wording(outputs, tmp_path):
    out, _ = build_report.build_report(outputs, tmp_path / "r.docx")
    text, _ = docx_text(out)
    assert "trained on Google Colab" in text
    assert "Training time on Google Colab" in text
    assert "trained on a laptop CPU" not in text and "on this CPU" not in text
    assert "i7-7600U" in text  # inference timing hardware
    sout, _ = build_slides.build_slides(outputs, tmp_path / "s.pptx")
    stext = pptx_text(Presentation(str(sout)))
    assert "Trained on Google Colab" in stext and "Trained on a laptop CPU" not in stext

"""Build the presentation (.pptx) from the pipeline outputs.

    python tools/build_slides.py [--outputs-dir outputs] [--out reports/Kisaan_AI_Presentation.pptx]

Numbers come from outputs/ via report_data.py; missing inputs become red "[MISSING: ...]" text.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

import report_data as rd
from report_data import Missing, is_missing

NAVY = RGBColor.from_string(rd.NAVY)
TEAL = RGBColor.from_string(rd.TEAL)
WHITE = RGBColor(255, 255, 255)
RED = RGBColor(0xC0, 0, 0)
DARK = RGBColor(0x22, 0x2B, 0x33)
LIGHT = RGBColor(0xEA, 0xF4, 0xF4)
W, H = Inches(13.333), Inches(7.5)


def txt(v):
    return v.text if is_missing(v) else str(v)


class Deck:
    def __init__(self, bundle: rd.Bundle):
        self.b = bundle
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = W, H
        self.blank = self.prs.slide_layouts[6]
        self.n = 0

    # ---- primitives
    def slide(self, title, notes, dark=False):
        s = self.prs.slides.add_slide(self.blank)
        self.n += 1
        if dark:
            bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, W, H)
            bg.fill.solid()
            bg.fill.fore_color.rgb = NAVY
            bg.line.fill.background()
        else:
            bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, W, Inches(1.1))
            bar.fill.solid()
            bar.fill.fore_color.rgb = NAVY
            bar.line.fill.background()
            acc = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, Inches(1.1), W, Inches(0.07))
            acc.fill.solid()
            acc.fill.fore_color.rgb = TEAL
            acc.line.fill.background()
            self.text(s, title, 0.6, 0.12, 12.1, 0.86, size=34, bold=True, color=WHITE, anchor=MSO_ANCHOR.MIDDLE)
            self.text(s, f"Kisaan AI  |  {self.n}", 10.3, 7.05, 2.7, 0.35, size=11, color=TEAL, align=PP_ALIGN.RIGHT)
        if isinstance(notes, (list, tuple)):
            notes = "".join(txt(p) for p in notes)
        s.notes_slide.notes_text_frame.text = notes
        return s

    def text(self, s, content, x, y, w, h, size=20, bold=False, color=DARK, align=PP_ALIGN.LEFT,
             anchor=MSO_ANCHOR.TOP, italic=False):
        tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = anchor
        parts = content if isinstance(content, (list, tuple)) else [content]
        p = tf.paragraphs[0]
        p.alignment = align
        for part in parts:
            r = p.add_run()
            r.text = txt(part)
            r.font.size, r.font.bold, r.font.italic = Pt(size), bold or is_missing(part), italic
            r.font.color.rgb = RED if is_missing(part) else color
        return tb

    def bullets(self, s, items, x=0.7, y=1.6, w=12.0, h=5.2, size=26):
        tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        tf = tb.text_frame
        tf.word_wrap = True
        for i, item in enumerate(items[:5]):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.space_after = Pt(14)
            parts = item if isinstance(item, (list, tuple)) else [item]
            r0 = p.add_run()
            r0.text = "■  "
            r0.font.size, r0.font.color.rgb = Pt(size - 8), TEAL
            for part in parts:
                r = p.add_run()
                r.text = txt(part)
                r.font.size, r.font.bold = Pt(size), is_missing(part)
                r.font.color.rgb = RED if is_missing(part) else DARK
        return tb

    def picture(self, s, path, x, y, w, h):
        """Fit the picture into the box (keeping aspect ratio); placeholder text if missing."""
        if is_missing(path) or path is None:
            self.text(s, path if path is not None else Missing("figure"), x, y + h / 2 - 0.3, w, 0.6, size=22,
                      align=PP_ALIGN.CENTER)
            return
        from PIL import Image
        with Image.open(path) as im:
            iw, ih = im.size
        scale = min(w / iw, h / ih)
        pw, ph = iw * scale, ih * scale
        s.shapes.add_picture(str(path), Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2), Inches(pw), Inches(ph))

    def box(self, s, label, x, y, w, h, fill=TEAL, size=18):
        sh = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
        sh.fill.solid()
        sh.fill.fore_color.rgb = fill
        sh.line.fill.background()
        tf = sh.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = label
        r.font.size, r.font.bold = Pt(size), True
        r.font.color.rgb = WHITE
        return sh

    def arrow(self, s, x, y, w=0.4, h=0.4):
        a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(w), Inches(h))
        a.fill.solid()
        a.fill.fore_color.rgb = NAVY
        a.line.fill.background()

    def table(self, s, header, rows, x, y, w, row_h=0.6, size=16, col_w=None):
        gt = s.shapes.add_table(len(rows) + 1, len(header), Inches(x), Inches(y), Inches(w),
                                Inches(row_h * (len(rows) + 1)))
        t = gt.table
        for i, htxt in enumerate(header):
            c = t.cell(0, i)
            c.fill.solid()
            c.fill.fore_color.rgb = NAVY
            c.text_frame.text = htxt
            r = c.text_frame.paragraphs[0].runs[0]
            r.font.size, r.font.bold, r.font.color.rgb = Pt(size), True, WHITE
        for ri, row in enumerate(rows, start=1):
            for ci, v in enumerate(row):
                c = t.cell(ri, ci)
                c.fill.solid()
                c.fill.fore_color.rgb = LIGHT if ri % 2 else WHITE
                c.text_frame.text = txt(v)
                r = c.text_frame.paragraphs[0].runs[0]
                r.font.size, r.font.bold = Pt(size), is_missing(v)
                r.font.color.rgb = RED if is_missing(v) else DARK
        if col_w:
            for i, cw in enumerate(col_w):
                t.columns[i].width = Inches(cw)
        return t

    # ---- slides
    def build(self):
        b, s = self.b, self.b.summ
        best = b.best_model()

        # 1 title
        sl = self.slide("", "Good day. We are Muhammad Hassan and Fatima Rauf, BS Artificial Intelligence students at "
                            "NUST. This is Kisaan AI, a Pakistan-focused system that screens crop leaf images for disease. "
                            "We will cover the data audit, the models, the results and the prototype.", dark=True)
        self.text(sl, "Kisaan AI", 0.8, 1.7, 11.7, 1.3, size=64, bold=True, color=WHITE)
        self.text(sl, "Seeing Crop Health Before It Spreads", 0.8, 3.0, 11.7, 0.8, size=32, color=RGBColor(0x7F, 0xD8, 0xD8))
        self.text(sl, "A Pakistan-focused Computer Vision System for Multi-Crop Leaf Disease Screening",
                  0.8, 3.9, 11.7, 0.9, size=22, color=WHITE, italic=True)
        self.text(sl, "Muhammad Hassan  |  Fatima Rauf\nBS Artificial Intelligence, NUST  |  Course: Artificial Intelligence",
                  0.8, 5.5, 11.7, 1.0, size=20, color=WHITE)

        # 2 problem
        sl = self.slide("Problem and aim",
                        "Crop diseases can reduce productivity, and timely expert diagnosis is not always available. Leaf "
                        "symptoms are visible in a photograph, so our aim is a leakage-free, honestly evaluated "
                        "multi-crop classifier that can also say when it is uncertain.")
        self.bullets(sl, ["Crop diseases can reduce productivity; timely expert diagnosis is not always available",
                          "Leaf symptoms are visible in a smartphone photo",
                          "Aim: classify selected healthy and diseased crop leaves relevant to Pakistan",
                          "Honest evaluation: leakage-free split of the PlantCity data",
                          "Output: top-3 prediction or an explicit \"uncertain\""])

        # 3 dataset
        sl = self.slide("Dataset: PlantCity v4",
                        ["PlantCity v4 is a CC BY 4.0 dataset of leaf images from Charsadda and Chitral. After our audit ",
                         "we use ", rd.num(s("n_images")), " images in ", txt(s("n_classes")), " classes, split ",
                         txt(b.split_count("train")), " / ", txt(b.split_count("val")), " / ", txt(b.split_count("test")),
                         " for train, validation and test."])
        self.bullets(sl, ["Charsadda and Chitral, Pakistan; licence CC BY 4.0",
                          "12 crops, 52 classes (healthy and diseased)",
                          ["Used after audit: ", rd.num(s("n_images")), " original images"],
                          ["Split train / val / test: ", rd.num(b.split_count("train")), " / ",
                           rd.num(b.split_count("val")), " / ", rd.num(b.split_count("test"))],
                          ["Smallest test class: ", txt(s("smallest_test_class")), " (",
                           txt(s("smallest_test_class_count")), " images)"]], w=6.4, size=22)
        self.picture(sl, b.figs["class_distribution"], 7.2, 1.5, 5.8, 5.3)

        # 4 finding 1
        sl = self.slide("Audit finding 1: official split leaks",
                        ["Perceptual hashing: in a random sample of ", txt(b.aud("n_sampled")),
                         " official training images, ", txt(b.aud("n_exact")), " (",
                         txt(rd.leakage_pct(b.aud("pct_exact"))), ") were exact pHash matches of a test-archive original "
                         "and ", txt(b.aud("n_within_confirm_threshold")), " (",
                         txt(rd.leakage_pct(b.aud("pct_within_confirm_threshold"))), ") were within distance ",
                         txt(b.aud("confirm_threshold")), ". Evaluating on that split would risk measuring "
                         "memorisation, so we used only the originals and grouped near-duplicates (pHash distance at most ",
                         txt(s("phash_hamming_threshold")), ") so a group never crosses splits."])
        self.bullets(sl, ["official train.zip appears to contain augmented copies of the 10,667 originals in test.zip",
                          ["Sample of ", txt(b.aud("n_sampled")), ": ", txt(b.aud("n_exact")), " exact, ",
                           txt(b.aud("n_within_confirm_threshold")), " within distance ", txt(b.aud("confirm_threshold")),
                           " (256-bit pHash, rotations/mirrors)"],
                          "Official split would put copies of test images in training",
                          "Decision: use only the originals; own 70/15/15 split",
                          ["Near-duplicates grouped (pHash distance <= ", txt(s("phash_hamming_threshold")),
                           "); groups never cross splits"]], size=24)

        # 5 finding 2
        sl = self.slide("Audit finding 2: conflicting labels",
                        ["Some images appear under different class labels, so one label must be wrong. Two-stage hash "
                         "detection (thresholds ", txt(s("conflict_candidate_threshold")), " and ",
                         txt(s("conflict_confirm_threshold")), ") confirmed ", txt(s("n_label_conflict_clusters")),
                         " clusters with ", txt(s("n_label_conflict_images")), " images, which we excluded."])
        self.bullets(sl, ["Same leaf filed under different labels",
                          ["Two-stage detection: pHash <= ", txt(s("conflict_candidate_threshold")),
                           ", then confirmed <= ", txt(s("conflict_confirm_threshold"))],
                          [rd.num(s("n_label_conflict_clusters")), " clusters, ", rd.num(s("n_label_conflict_images")),
                           " images"],
                          "All excluded from training and testing"], w=6.2, size=22)
        self.picture(sl, b.figs["conflict_examples"], 6.9, 1.5, 6.1, 5.3)

        # 6 pipeline
        sl = self.slide("Our pipeline",
                        "A user uploads a leaf image, which is validated and resized. The model returns class "
                        "probabilities. If confidence is below the validation-chosen threshold, or the image fails the "
                        "checks, the result is shown as uncertain. Either way the user is asked to confirm with an expert.")
        labels = ["Upload", "Validate", "Preprocess", "Model", "Result +\nconfidence"]
        x = 0.5
        for i, lab in enumerate(labels):
            self.box(sl, lab, x, 2.4, 1.95, 1.3, fill=TEAL if i != 3 else NAVY, size=20)
            if i < len(labels) - 1:
                self.arrow(sl, x + 1.99, 2.85, 0.4, 0.4)
            x += 2.45
        self.arrow(sl, 11.55, 3.8, 0.4, 0.4)
        sl.shapes[-1].rotation = 90
        self.box(sl, "Expert confirmation", 9.9, 4.6, 3.0, 1.1, fill=NAVY, size=20)
        self.text(sl, "Below threshold or failed checks: shown as \"uncertain\"", 0.7, 4.8, 8.8, 0.8, size=20, italic=True)
        self.text(sl, "No treatment advice - educational prototype", 0.7, 5.6, 8.8, 0.6, size=18, color=TEAL)

        # 7 models
        mn = b.model("mobilenetv2")
        sl = self.slide("Models",
                        "We compare a small baseline CNN trained from scratch with MobileNetV2 transfer learning. "
                        "MobileNetV2 is trained in two stages: first with a frozen base, then with the top layers "
                        "fine-tuned and batch-norm layers kept frozen. Both use class weights and early stopping.")
        cnn_sz = b.model("cnn").cfg("img_size") if b.model("cnn") else Missing("outputs/models/cnn/config.json")
        mn_sz = mn.cfg("img_size") if mn else Missing("outputs/models/mobilenetv2/config.json")
        self.bullets(sl, [["Baseline CNN: 4 conv blocks (32-256 filters), input ", txt(cnn_sz), " px"],
                          ["MobileNetV2 (ImageNet weights), input ", txt(mn_sz), " px"],
                          "Stage 1: frozen base, train the head; Stage 2: fine-tune top layers (BatchNorm frozen)",
                          "Adam; class weights; early stopping on validation loss",
                          "Augmentation on the training set only"], size=24)

        # 8 results
        notes_best = ([f"{best.title} is best on test macro-F1: accuracy ", rd.pct(best.metric("accuracy")),
                       ", macro-F1 ", rd.f4(best.metric("macro_f1")), ", top-3 ", rd.pct(best.metric("top3_accuracy")),
                       ". The test split was used once, after the confidence threshold was set on validation."]
                      if best else ["Results are not available yet: ", Missing("outputs/models/<model>/eval_test/metrics.json")])
        sl = self.slide("Results: model comparison", notes_best)
        c = b.comparison
        if c is None:
            self.text(sl, Missing("outputs/model_comparison.csv"), 0.7, 3.0, 12, 1, size=26)
        else:
            rows = [[str(r.get("model", "")), f"{r['accuracy']:.4f}", f"{r['top3_accuracy']:.4f}",
                     f"{r['macro_f1']:.4f}", f"{int(r['params']):,}" if "params" in r else "",
                     f"{r['ms_per_image']:.1f} ({r.get('device', '?')})" if "ms_per_image" in r else ""]
                    for _, r in c.iterrows()]
            self.table(sl, ["Model", "Accuracy", "Top-3", "Macro-F1", "Parameters", "ms/image"], rows, 0.7, 1.7, 11.9,
                       row_h=0.75, size=20)
        if best:
            self.text(sl, [f"Best model: {best.title}.  Accuracy ", rd.pct(best.metric("accuracy")), "  |  Macro-F1 ",
                           rd.f4(best.metric("macro_f1"))], 0.7, 5.2, 12, 0.7, size=26, bold=True, color=NAVY)
        else:
            self.text(sl, Missing("best model (needs eval_test/metrics.json)"), 0.7, 5.2, 12, 0.7, size=24)
        self.text(sl, ("Test split, evaluated once. Trained on Google Colab (TF " + str(rd.tf_version(b)) + "). "
                   + "".join(rd.training_time_sentence(b)) + " ms/image: laptop CPU (i7-7600U, 16 GB), batch size 1."), 0.7, 5.9, 12, 0.9,
                  size=14, italic=True)

        # 9 hard classes
        worst = best.worst_classes(3) if best else None
        wtxt = ("; ".join(f"{rd.pretty(r['class'])} (F1 {r['f1']:.2f})" for _, r in worst.iterrows())
                if worst is not None else Missing("outputs/models/<model>/eval_test/metrics.json"))
        share = best.same_crop_error_share() if best else None
        if share:
            stxt = f"{share['share'] * 100:.0f}% of errors stay within the same crop"
        elif best is not None and best.cm is not None:
            stxt = "No misclassified test images"
        else:
            stxt = Missing("eval_test/confusion_matrix.csv")
        sl = self.slide("Confusion and hard classes",
                        ["The confusion matrix shows where the best model errs. Hardest classes: ", wtxt,
                         ". Share of errors that stay within the same crop: ", stxt, ". The remaining errors cross crops."])
        self.picture(sl, best.figs["confusion"] if best else Missing("outputs/models/<model>/eval_test/confusion_matrix.png"),
                     0.5, 1.4, 5.8, 5.6)
        self.bullets(sl, [["Lowest F1: ", wtxt], [stxt]], x=6.6, y=1.8, w=6.3, size=22)

        # 10 app demo
        sl = self.slide("Prototype application",
                        "The Streamlit app lets a user upload a leaf photo, shows the top three predictions with "
                        "confidence, falls back to an uncertain message when appropriate, and always shows the "
                        "disclaimer. Paste a screenshot of the result page on the right.")
        self.bullets(sl, ["Upload and validate the image", "Top-3 predictions with confidence",
                          "Uncertain path below the threshold", "Disclaimer: no treatment advice"], w=6.0, size=24)
        ph = sl.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(6.9), Inches(1.6), Inches(6.0), Inches(5.0))
        ph.fill.solid()
        ph.fill.fore_color.rgb = LIGHT
        ph.line.color.rgb = TEAL
        self.text(sl, Missing("app screenshot", "[SCREENSHOT: app result page]"), 6.9, 3.6, 6.0, 0.8, size=24, align=PP_ALIGN.CENTER)

        # 11 limitations
        thr = best.metric("confidence_threshold") if best else Missing("config.json:confidence_threshold")
        sl = self.slide("Limitations and safeguards",
                        ["The data come from one source and two districts, so field performance may differ. "
                         "Uncertain predictions are flagged using a threshold of ", rd.f4(thr),
                         " chosen on the validation split. The app never gives treatment advice."])
        self.bullets(sl, ["One dataset, two districts; lab-style backgrounds; label noise possible",
                          "Only the 52 supported classes; high confidence is not proof",
                          ["Confidence threshold ", rd.f4(thr), " tuned on validation"],
                          "Trained on Google Colab; ms/image measured on a laptop CPU" if not any(
                              (rd.under_training(m) or {}).get("at_limit") for m in b.models) else
                          "Trained on Google Colab; stopped at the epoch limit while validation loss was still "
                          "improving, so models may be under-trained",
                          "No treatment advice; confirm with an expert"], size=22)

        # 12 conclusion
        sl = self.slide("Conclusion", "To conclude: we audited the data, removed leakage and label conflicts, compared two "
                                      "models on a clean split, and built a prototype with an uncertainty path. Thank you, "
                                      "we are happy to take questions.")
        self.bullets(sl, ["Audit found leakage and conflicting labels; both handled",
                          ["Best model: ", best.title if best else Missing("best model"),
                           " (accuracy ", rd.pct(best.metric("accuracy")) if best else Missing("metrics.json"), ")"],
                          "Prototype with top-3 and an uncertain path",
                          "Next: field photos, expert review, calibration",
                          "Thank you - Questions?"], size=26)
        return self.prs


def build_slides(outputs_dir="outputs", out="reports/Kisaan_AI_Presentation.pptx"):
    bundle = rd.load(outputs_dir)
    prs = Deck(bundle).build()
    cp = prs.core_properties
    cp.author = "Muhammad Hassan, Fatima Rauf"
    cp.last_modified_by = "Fatima Rauf"
    cp.title = "Kisaan AI — Presentation"
    cp.subject = "Crop-leaf disease screening with computer vision"
    cp.comments = ""
    cp.keywords = "Kisaan AI, PlantCity, MobileNetV2, CNN, NUST"
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out))
    return out, bundle


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--outputs-dir", default="outputs")
    ap.add_argument("--out", default="reports/Kisaan_AI_Presentation.pptx")
    a = ap.parse_args(argv)
    out, bundle = build_slides(a.outputs_dir, a.out)
    print(f"Wrote {out}")
    rd.print_warnings(bundle)
    return out


if __name__ == "__main__":
    main()

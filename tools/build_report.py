"""Build the final report (.docx) from the pipeline outputs.

    python tools/build_report.py [--outputs-dir outputs] [--out reports/Kisaan_AI_Final_Report.docx]

Every number is read from outputs/ (see report_data.py). Missing inputs become bold red
"[MISSING: <file>]" placeholders and are listed at the end; nothing is invented.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from docx import Document
from docx.enum.section import WD_ORIENT  # noqa: F401
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

import report_data as rd
from report_data import Missing, is_missing

NAVY_RGB = RGBColor.from_string(rd.NAVY)
TEAL_RGB = RGBColor.from_string(rd.TEAL)
RED = RGBColor(0xC0, 0x00, 0x00)
MAX_IMG_W = 6.2  # inches (A4 with 1" margins gives 6.27")

REFERENCES = [
    "Khan, M. S., Nisa, K., Ahmad, I., Zubair, M., & Alshammari, K. (2025). PlantCity: A comprehensive image "
    "based on multi crop leaves in Pakistan. Data in Brief, 63, 112130. https://doi.org/10.1016/j.dib.2025.112130",
    "Khan, M. S., Nisa, K., & Ahmad, I. (2026). PlantCity: A comprehensive image based on multi crop leaves in "
    "Pakistan (Version 4) [Data set]. Mendeley Data. https://doi.org/10.17632/w8kh2xkspx.4",
    "Howard, A. G., Zhu, M., Chen, B., Kalenichenko, D., Wang, W., Weyand, T., Andreetto, M., & Adam, H. (2017). "
    "MobileNets: Efficient convolutional neural networks for mobile vision applications. arXiv:1704.04861.",
    "Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C. (2018). MobileNetV2: Inverted residuals and "
    "linear bottlenecks. In Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition "
    "(CVPR). arXiv:1801.04381.",
    "Abadi, M., et al. (2016). TensorFlow: Large-scale machine learning on heterogeneous distributed systems. "
    "arXiv:1603.04467.",
    "Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. Journal of Machine Learning "
    "Research, 12, 2825-2830.",
]


# ----------------------------------------------------------------------------- docx helpers
def _shade(cell, hex_fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tcPr.append(shd)


def _field(run, instr):
    for kind, text in (("begin", None), (None, instr), ("end", None)):
        if kind:
            el = OxmlElement("w:fldChar")
            el.set(qn("w:fldCharType"), kind)
        else:
            el = OxmlElement("w:instrText")
            el.set(qn("xml:space"), "preserve")
            el.text = text
        run._r.append(el)


def _run(par, part, size=None, bold=None, italic=None, color=None):
    if is_missing(part):
        r = par.add_run(part.text)
        r.bold = True
        r.font.color.rgb = RED
    else:
        r = par.add_run(str(part))
        if bold is not None:
            r.bold = bold
        if color is not None:
            r.font.color.rgb = color
    if italic:
        r.italic = True
    if size:
        r.font.size = Pt(size)
    return r


class Report:
    def __init__(self, bundle: rd.Bundle):
        self.b = bundle
        self.doc = Document()
        self.fig_n = 0
        self.tab_n = 0
        self._setup()

    # ---- document setup
    def _setup(self):
        d = self.doc
        sec = d.sections[0]
        sec.page_width, sec.page_height = Inches(8.27), Inches(11.69)
        for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
            setattr(sec, side, Inches(1))
        st = d.styles["Normal"]
        st.font.name = "Calibri"
        st.font.size = Pt(11)
        st.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
        st.paragraph_format.space_after = Pt(6)
        for name, size, color in (("Heading 1", 18, NAVY_RGB), ("Heading 2", 14, TEAL_RGB),
                                  ("Heading 3", 12, NAVY_RGB)):
            h = d.styles[name]
            h.font.name = "Calibri"
            h.font.size = Pt(size)
            h.font.bold = True
            h.font.color.rgb = color
            h.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
        sec.different_first_page_header_footer = True
        hp = sec.header.paragraphs[0]
        hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        _run(hp, "Kisaan AI • Final Report", size=9, color=TEAL_RGB)
        fp = sec.footer.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = fp.add_run()
        r.font.size = Pt(9)
        _field(r, "PAGE")

    # ---- text
    def h(self, text, level=1):
        return self.doc.add_heading(text, level=level)

    def p(self, *parts, size=None, italic=False, align=None, style=None, bold=None):
        par = self.doc.add_paragraph(style=style)
        for part in parts:
            _run(par, part, size=size, italic=italic, bold=bold)
        if align:
            par.alignment = align
        return par

    def bullets(self, items):
        for it in items:
            self.p(*(it if isinstance(it, (list, tuple)) else [it]), style="List Bullet")

    def numbered(self, items):
        for it in items:
            self.p(it, style="List Number")

    def pagebreak(self):
        self.doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    # ---- figures and tables
    def caption(self, kind, text):
        if kind == "Figure":
            self.fig_n += 1
            n = self.fig_n
        else:
            self.tab_n += 1
            n = self.tab_n
        par = self.p(f"{kind} {n}: {text}", size=9.5, italic=True, align=WD_ALIGN_PARAGRAPH.CENTER)
        par.paragraph_format.space_after = Pt(10)
        return par

    def figure(self, path, caption, width=MAX_IMG_W):
        if is_missing(path) or path is None:
            par = self.p(path if path is not None else Missing("figure"), align=WD_ALIGN_PARAGRAPH.CENTER)
        else:
            par = self.doc.add_paragraph()
            par.alignment = WD_ALIGN_PARAGRAPH.CENTER
            par.add_run().add_picture(str(path), width=Inches(min(width, MAX_IMG_W)))
            par.paragraph_format.keep_with_next = True
        self.caption("Figure", caption)

    def table(self, header, rows, caption, font=9.5, widths=None):
        """rows: list of lists of str/Missing. Caption goes above the table."""
        cap = self.caption("Table", caption)
        cap.paragraph_format.keep_with_next = True
        cap.paragraph_format.space_after = Pt(3)
        t = self.doc.add_table(rows=1, cols=len(header))
        t.style = "Table Grid"
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for i, htxt in enumerate(header):
            c = t.rows[0].cells[i]
            _shade(c, rd.NAVY)
            c.paragraphs[0].text = ""
            r = c.paragraphs[0].add_run(str(htxt))
            r.bold = True
            r.font.size = Pt(font)
            r.font.color.rgb = RGBColor(255, 255, 255)
        # repeat header row on each page
        trPr = t.rows[0]._tr.get_or_add_trPr()
        th = OxmlElement("w:tblHeader")
        th.set(qn("w:val"), "true")
        trPr.append(th)
        for ri, row in enumerate(rows):
            cells = t.add_row().cells
            for i, v in enumerate(row):
                par = cells[i].paragraphs[0]
                par.paragraph_format.space_after = Pt(0)
                _run(par, v, size=font)
                if ri % 2:
                    _shade(cells[i], "EAF4F4")
        if widths:
            for row in t.rows:
                for i, w in enumerate(widths):
                    row.cells[i].width = Inches(w)
        self.doc.add_paragraph().paragraph_format.space_after = Pt(4)
        return t

    def kv_table(self, pairs, caption, font=10):
        return self.table(["Item", "Value"], [[k, v] for k, v in pairs], caption, font=font, widths=[3.0, 3.2])

    # ---- sections
    def title_page(self):
        d = self.doc
        for _ in range(4):
            d.add_paragraph()
        t = d.add_paragraph()
        t.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = t.add_run("Kisaan AI")
        r.font.size, r.bold, r.font.color.rgb = Pt(40), True, NAVY_RGB
        s = d.add_paragraph()
        s.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = s.add_run("Seeing Crop Health Before It Spreads")
        r.font.size, r.font.color.rgb = Pt(20), TEAL_RGB
        d.add_paragraph()
        sub = d.add_paragraph()
        sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = sub.add_run("A Pakistan-focused Computer Vision System for Multi-Crop Leaf Disease Screening")
        r.font.size, r.italic = Pt(14), True
        for _ in range(2):
            d.add_paragraph()
        for text, size, bold in (("Final Project Report", 18, True), ("", 11, False),
                                 ("Submitted by", 11, False),
                                 ("Muhammad Hassan", 14, True), ("Fatima Rauf", 14, True), ("", 11, False),
                                 ("BS Artificial Intelligence", 12, False), ("Course: Artificial Intelligence", 12, False),
                                 ("National University of Sciences and Technology (NUST)", 12, False),
                                 ("", 11, False), ("December 2026", 12, False)):
            par = d.add_paragraph()
            par.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = par.add_run(text)
            r.font.size, r.bold = Pt(size), bold
            if size == 18:
                r.font.color.rgb = NAVY_RGB
        self.pagebreak()

    def abstract(self):
        b = self.b
        best = b.best_model()
        self.h("Abstract", 1)
        n_img, n_cls = b.summ("n_images"), b.summ("n_classes")
        parts = ["Kisaan AI is a prototype system that screens photographs of crop leaves for disease, "
                 "using the PlantCity dataset collected in Charsadda and Chitral, Pakistan. After removing "
                 "duplicated and label-conflicted images, ", rd.num(n_img), " original images in ",
                 n_cls if is_missing(n_cls) else str(n_cls),
                 " classes (12 crops, healthy and diseased) were split into train, validation and test sets "
                 "in a way that keeps near-duplicate images together. A baseline convolutional network and a "
                 "fine-tuned MobileNetV2 were trained and evaluated once on the held-out test split. "]
        if best is not None:
            parts += [f"The best model, {best.title}, reached a test accuracy of ", rd.pct(best.metric("accuracy")),
                      " and a macro-averaged F1 score of ", rd.f4(best.metric("macro_f1")),
                      " on the test split. Models were trained on Google Colab. Predictions below a validation-chosen confidence threshold are "
                      "reported as uncertain. The system is an educational prototype and gives no treatment advice."]
        else:
            parts += [Missing("outputs/models/<model>/eval_test/metrics.json"),
                      " (best model, test accuracy and macro-F1 are filled automatically once evaluation results exist). "
                      "The system is an educational prototype and gives no treatment advice."]
        self.p(*parts)
        self.pagebreak()

    def introduction(self):
        self.h("1 Introduction", 1)
        self.h("1.1 Background", 2)
        self.p("Crop diseases can reduce productivity and quality, and timely expert diagnosis is not always available. "
               "Leaf symptoms are visible in a photograph, so image classification with deep learning could be used "
               "to screen a leaf photograph taken with an ordinary camera or phone and to indicate the most likely "
               "condition. This project investigates that idea on a dataset of Pakistani crop leaves.")
        self.h("1.2 Problem statement", 2)
        self.p("Accuracy figures can be inflated when duplicated or augmented images are shared between training and "
               "test data; we check for this in the dataset we use. The problem addressed here is to build a "
               "transparent, reproducible multi-crop classifier trained on locally collected Pakistani data, "
               "evaluated without data leakage, and able to say when it is uncertain.")
        self.h("1.3 Aim and objectives", 2)
        self.p("The aim of this project is to build and evaluate a computer vision system that screens leaf images "
               "of multiple crops grown in Pakistan for disease. The objectives are:")
        self.bullets([
            "to audit the PlantCity dataset for duplicated, leaked and mislabelled images;",
            "to create a leakage-free, stratified train/validation/test split;",
            "to train and compare a baseline convolutional network and a transfer-learning model (MobileNetV2);",
            "to evaluate both models with per-class metrics, confusion analysis and a calibrated confidence threshold;",
            "to deliver a simple prototype application that reports the top predictions or an explicit "
            "\"uncertain\" outcome, with a clear disclaimer."])

    def dataset(self):
        b = self.b
        self.h("2 Dataset", 1)
        self.p("The experiments use PlantCity (Version 4), an image dataset of multi-crop leaves collected in "
               "Charsadda and Chitral, Pakistan (Khan et al., 2025; 2026). It covers 12 crops with healthy and "
               "diseased leaves, organised into 52 classes, and is released under the Creative Commons "
               "Attribution 4.0 (CC BY 4.0) licence.")
        self.h("2.1 Data audit findings", 2)
        self.h("(a) Leakage in the official split", 3)
        self.p("The official train.zip appears to consist of augmented copies of the 10,667 original images contained in "
               "test.zip. We checked this by perceptual hashing (pHash). ", *rd.leakage_sentence(self.b),
               " Using the official split would therefore risk placing near-copies of test images in the "
               "training set and inflating every reported metric. We used only the 10,667 original images and "
               "created our own split.")
        self.h("(b) Near-duplicate grouping within classes", 3)
        s = b.summ
        self.p("Photographs of the same leaf were frequently included more than once. Images whose 64-bit pHash "
               "Hamming distance is at most ", s("phash_hamming_threshold"),
               " were linked, and each connected group was kept together in a single split. After grouping, the "
               "dataset contains ", rd.num(s("n_groups")), " groups; ", rd.num(s("n_duplicate_groups")),
               " groups hold more than one image, covering ", rd.num(s("n_images_in_duplicate_groups")),
               " images. ", rd.num(s("n_exact_duplicate_groups")), " groups consist of byte-identical files (",
               rd.num(s("n_images_in_exact_duplicate_groups")), " images).")
        self.h("(c) Cross-label conflicts", 3)
        cand, conf = s("conflict_candidate_threshold"), s("conflict_confirm_threshold")
        self.p("The same or a near-identical leaf image was sometimes filed under different labels, so at least one "
               "of the labels must be wrong. Conflicts were detected across all classes in two stages: candidate "
               "pairs were found with a 64-bit pHash Hamming distance of at most ", str(cand),
               " and then confirmed using a 256-bit hash at a distance of at most ", str(conf),
               ". Of ", rd.num(s("n_conflict_candidate_pairs")), " candidate pairs, ",
               rd.num(s("n_conflict_confirmed_pairs")), " were confirmed. The confirmed pairs form ",
               rd.num(s("n_label_conflict_clusters")), " clusters containing ", rd.num(s("n_label_conflict_images")),
               " images; all of them were excluded from the dataset (", rd.num(s("n_images")),
               " images remain). Byte-identical files filed under different classes were found in ",
               rd.num(s("n_exact_duplicate_groups_across_classes")), " groups.")
        self.conflict_table()
        self.figure(b.figs["conflict_examples"], "Examples of near-identical images filed under different labels.")
        self.h("(d) Final split", 3)
        ratios = s("split_ratios")
        rtxt = ("stratified by class, with target ratios (train / val / test) "
                + " / ".join(f"{ratios[k]:.0%}" if k in ratios else "?" for k in ("train", "val", "test"))
                if not is_missing(ratios) else ratios)
        self.p("Groups were assigned to splits ", rtxt, " (random seed ", s("seed"),
               "). No group appears in more than one split. The smallest test class is ",
               s("smallest_test_class"), " with ", s("smallest_test_class_count"), " test images.")
        rows = [[sp.capitalize(), rd.num(b.split_count(sp))] for sp in ("train", "val", "test")]
        rows.append(["Total", rd.num(s("n_images"))])
        self.table(["Split", "Images"], rows, "Number of images per split.", widths=[2.0, 2.0])
        self.figure(b.figs["class_distribution"], "Class distribution of the final dataset by split.")
        self.figure(b.figs["sample_grid"], "Sample images from the dataset.", width=5.5)

    def conflict_table(self, max_clusters=8):
        c = self.b.conflicts
        if c is None:
            self.p(Missing(self.b.label("eda/label_conflicts.csv")))
            return
        rows = []
        for cid, grp in list(c.groupby("cluster_id"))[:max_clusters]:
            rows.append([str(cid), "; ".join(rd.pretty(x) for x in grp["label"]), str(len(grp))])
        if rows:
            self.table(["Cluster", "Conflicting labels", "Images"], rows,
                       f"First {len(rows)} label-conflict clusters (full list in outputs/eda/label_conflicts.csv).",
                       font=9, widths=[0.8, 4.6, 0.8])

    def methodology(self):
        b = self.b
        self.h("3 Methodology", 1)
        self.h("3.1 Preprocessing", 2)
        sizes = []
        for m in b.models:
            sz = m.cfg("img_size")
            sizes.append([m.title, f"{sz} x {sz}" if not is_missing(sz) else sz])
        self.p("Every image is decoded to RGB and resized (bilinear interpolation) to a square of the model's "
               "input size, giving float32 pixel values in the range 0 to 255. Scaling to the range each network "
               "expects (0 to 1 for the baseline, -1 to 1 for MobileNetV2) is performed by a rescaling layer "
               "inside the model, so the application only needs to resize the image and cannot apply the "
               "wrong normalisation.")
        self.table(["Model", "Input size"], sizes, "Input resolution of each model.", widths=[3.0, 2.0])
        self.h("3.2 Data augmentation", 2)
        self.p("Augmentation is applied to the training set only; validation and test images are never altered. "
               "The operations are random horizontal and vertical flips, random rotation (factor 0.1), random "
               "zoom (factor 0.15), random contrast (factor 0.1) and random brightness (factor 0.1).")
        self.h("3.3 Models", 2)
        self.p("Baseline CNN. A compact convolutional network trained from scratch (Table below). Each of four "
               "blocks applies a 3x3 convolution, batch normalisation, ReLU and 2x2 max pooling.")
        self.table(["Layer", "Configuration"],
                   [["Rescaling", "pixels / 255"],
                    ["Conv block 1", "32 filters, 3x3, BatchNorm, ReLU, MaxPool"],
                    ["Conv block 2", "64 filters, 3x3, BatchNorm, ReLU, MaxPool"],
                    ["Conv block 3", "128 filters, 3x3, BatchNorm, ReLU, MaxPool"],
                    ["Conv block 4", "256 filters, 3x3, BatchNorm, ReLU, MaxPool"],
                    ["Global average pooling", "-"], ["Dropout", "0.4"],
                    ["Dense + softmax", "one unit per class (52)"]],
                   "Baseline CNN architecture.", widths=[2.2, 4.0])
        mn = b.model("mobilenetv2")
        k_cfg = mn.cfg("fine_tune_layers", default_missing=False) if mn else None
        k_txt = (str(k_cfg) if k_cfg is not None else
                 "the number set by --fine-tune-layers (40 in the commands of the appendix)")
        stages = (mn.history or {}).get("stages") if mn else None
        if stages:
            ep = "; ".join(f"{st['name'].replace('_', ' ')}: {st['epochs']} epochs run" for st in stages)
        else:
            e = mn.cfg("epochs_run", default_missing=False) if mn else None
            ep = (f"{e} epochs in total over the two stages" if e is not None
                  else "see the epoch count in the training setup table")
        self.p("MobileNetV2 (Howard et al., 2017; Sandler et al., 2018) with ImageNet weights is used as a "
               "transfer-learning model. In stage 1 the pretrained base is frozen and only the new "
               "classification head (global average pooling, dropout 0.3, dense softmax) is trained. In stage 2 "
               "the top ", k_txt, " layers of the base are unfrozen and fine-tuned at a lower learning rate, "
               "while all batch-normalisation layers remain frozen. Epochs actually run (early stopping may "
               "end a stage sooner than the maximum): ", ep, ". The weights of whichever stage reached the "
               "lower validation loss are kept; stage 2 is kept only if it strictly improves on stage 1.")
        self.h("3.4 Training setup", 2)
        rows = [["Optimiser", "Adam"],
                ["Learning rate", "1e-3 (baseline and stage 1); 1e-5 (stage 2 fine-tuning)"],
                ["Loss", "Sparse categorical cross-entropy"],
                ["Class weights", "Balanced (inversely proportional to class frequency in the training split)"],
                ["Early stopping", "Monitor val_loss, patience 5, restore best weights"],
                ["Learning-rate schedule", "ReduceLROnPlateau on val_loss (factor 0.5, patience 2)"]]
        for m in b.models:
            rows.append([f"Batch size ({m.name})", rd.num(m.cfg("batch_size"))])
            rows.append([f"Seed ({m.name})", m.cfg("seed")])
            rows.append([f"Epochs run ({m.name})", m.cfg("epochs_run")])
            tt = m.cfg("training_time_seconds")
            rows.append([f"Training time ({m.name})", tt if is_missing(tt) else f"{tt:.0f} s"])
        self.table(["Setting", "Value"], rows, "Training setup (from code and config.json).", widths=[2.4, 3.8])
        self.p(*rd.environment_sentence(b))
        self.p(*rd.training_time_sentence(b))
        if rd.logs_note(b):
            self.p(rd.logs_note(b))
        self.h("3.5 Confidence threshold", 2)
        best = b.best_model() or (b.models[0] if b.models else None)
        rule_parts = []
        for m in b.models:
            rule_parts += [f"{m.title}: threshold ", rd.f4(m.cfg("confidence_threshold")),
                           ", rule: ", m.cfg("confidence_threshold_rule"), ". "]
        self.p("The application reports a prediction as uncertain when the highest class probability is below a "
               "confidence threshold. The threshold is selected on the validation split only (never on the "
               "test split): the lowest value at which accuracy on accepted images is at least 0.95; if no "
               "such value exists, the value with the best accuracy among those keeping at least 50% coverage; "
               "and never lower than 0.50. Recorded values: ", *rule_parts)
        self.h("3.6 Evaluation protocol", 2)
        self.p("The test split was used once, after training and threshold selection were complete. Reported "
               "metrics are accuracy, top-3 accuracy, and macro- and weighted-averaged precision, recall and "
               "F1 score (scikit-learn; Pedregosa et al., 2011). Macro averages weight every class equally and "
               "are therefore the more informative figure for the smaller classes. Models were implemented in "
               "TensorFlow/Keras (Abadi et al., 2016).")

    def results(self):
        b = self.b
        self.h("4 Results", 1)
        self.h("4.1 Model comparison", 2)
        c = b.comparison
        if c is None:
            self.p(Missing(b.label("model_comparison.csv")))
        else:
            rows = []
            for _, r in c.iterrows():
                rows.append([str(r.get("model", "")), f"{int(r['params']):,}" if "params" in r else "",
                             f"{r['accuracy']:.4f}", f"{r['top3_accuracy']:.4f}", f"{r['macro_f1']:.4f}",
                             _fmt(r.get("train_time_s"), "{:.0f}"), _fmt(r.get("model_size_mb"), "{:.1f}"),
                             f"{_fmt(r.get('ms_per_image'), '{:.1f}')} ({r.get('device', '?')})"])
            self.table(["Model", "Parameters", "Accuracy", "Top-3", "Macro-F1", "Train time (s)", "Size (MB)",
                        "ms/image (device)"], rows, "Test-set comparison of the trained models.", font=8.5)
            self.p(rd.latency_note() + " Training times are wall-clock times of the Google Colab runs (from config.json); they are not comparable with the local inference times.", size=9.5, italic=True)
        for i, m in enumerate(b.models, start=2):
            self.model_results(m, i)

    def model_results(self, m: rd.ModelData, idx: int):
        b = self.b
        self.h(f"4.{idx} {m.title}", 2)
        if not is_missing(m.figs["curves"]):
            self.figure(m.figs["curves"], f"Training curves of {m.title} (loss and accuracy; dashed line marks the "
                                          "start of fine-tuning where applicable).")
        rows = [["Accuracy", rd.f4(m.metric("accuracy"))], ["Top-3 accuracy", rd.f4(m.metric("top3_accuracy"))]]
        for label, key in (("Macro precision", "macro_precision"), ("Macro recall", "macro_recall"),
                           ("Macro F1", "macro_f1"), ("Weighted precision", "weighted_precision"),
                           ("Weighted recall", "weighted_recall"), ("Weighted F1", "weighted_f1")):
            rows.append([label, rd.f4(m.metric(key))])
        rows.append(["Test images", rd.num(m.metric("num_samples"))])
        self.table(["Metric", "Test value"], rows, f"Test-set metrics of {m.title}.", widths=[3.0, 2.0])
        self.figure(m.figs["confusion"], f"Row-normalised confusion matrix of {m.title} on the test split.")
        pc = m.per_class_df()
        if pc is None:
            self.p(Missing(b.label(f"models/{m.name}/eval_test/metrics.json:per_class")))
        else:
            rows = [[rd.pretty(r["class"]), f"{r['precision']:.3f}", f"{r['recall']:.3f}", f"{r['f1']:.3f}",
                     str(r["support"])] for _, r in pc.iterrows()]
            self.table(["Class", "Precision", "Recall", "F1", "Support"], rows,
                       f"Per-class test results of {m.title}.", font=7.5, widths=[2.8, 0.9, 0.9, 0.9, 0.8])
            w = m.worst_classes(10)
            self.table(["Class", "F1", "Precision", "Recall", "Support"],
                       [[rd.pretty(r["class"]), f"{r['f1']:.3f}", f"{r['precision']:.3f}", f"{r['recall']:.3f}",
                         str(r["support"])] for _, r in w.iterrows()],
                       f"The ten classes with the lowest F1 for {m.title}.", font=9, widths=[2.8, 0.8, 0.9, 0.9, 0.8])
        if m.confused is None:
            self.p(Missing(b.label(f"models/{m.name}/eval_test/top_confused_pairs.csv")))
        elif len(m.confused) == 0:
            self.p("No misclassified pairs were recorded on the test split.")
        else:
            rows = [[rd.pretty(r["true"]), rd.pretty(r["predicted"]), str(int(r["count"])),
                     f"{r['rate_of_true_class'] * 100:.1f}%"] for _, r in m.confused.head(10).iterrows()]
            self.table(["True class", "Predicted as", "Count", "% of true class"], rows,
                       f"Most frequent confusions of {m.title} (top 10).", font=9, widths=[2.3, 2.3, 0.7, 0.9])
        if is_missing(m.figs["misclassified"]):
            self.p(m.figs["misclassified"], " (written only when the model makes at least one error)")
        else:
            self.figure(m.figs["misclassified"], f"Misclassified test images of {m.title} "
                                                 "(T: true class, P: predicted class and confidence).")
        self.figure(m.figs["threshold"], f"Accuracy on accepted images and coverage against the confidence "
                                         f"threshold for {m.title} (validation split).")
        thr, cov, acc = m.metric("confidence_threshold"), m.metric("coverage_at_threshold"), \
            m.metric("accuracy_at_threshold")
        self.p(f"At the chosen threshold of ", rd.f4(thr), f", {m.title} answers ", rd.pct(cov),
               " of the test images, and the accuracy on those answered images is ", rd.pct(acc),
               ". The remaining images are reported as uncertain.")

    def discussion(self):
        b = self.b
        self.h("5 Discussion", 1)
        facts = rd.discussion_facts(b)
        if not facts:
            self.p(Missing(b.label("models/<model>/eval_test/metrics.json")),
                   " (the discussion is generated from the evaluation results).")
        else:
            self.bullets(facts)
        ut = rd.under_training_facts(b)
        if ut:
            self.p("Training length. ")
            self.bullets(ut)
        self.p("Interpretation (not tested in this project): errors between classes of the same crop are "
               "plausibly related to visually similar symptoms, for example different spot-type diseases on the "
               "same leaf shape. Verifying this would need expert review of the misclassified images.", italic=True)
        self.p("The headline figures should be read with the dataset in mind: all images come from one source "
               "with its own cameras and backgrounds, so they describe performance on PlantCity-like images, "
               "not on arbitrary field photographs.")

    def prototype(self):
        self.h("6 Prototype application", 1)
        self.h("6.1 Workflow", 2)
        self.numbered(["The user uploads a photograph of a single leaf.",
                       "The application validates the image (minimum size, aspect ratio, not almost uniform).",
                       "The image is resized to the model's input size.",
                       "The model returns class probabilities; the top-3 classes are listed with confidence.",
                       "If the top confidence is below the threshold, or validation failed, the result is shown "
                       "as uncertain; the user is asked to confirm with an agricultural expert."])
        self.h("6.2 Features", 2)
        self.bullets(["Input validation with clear messages for unsuitable images.",
                      "Top-3 predictions with confidence scores.",
                      "An explicit uncertainty path instead of a forced answer.",
                      "A visible disclaimer: educational prototype; no treatment or pesticide advice; "
                      "confirm with a qualified expert.",
                      "Dataset attribution (PlantCity, CC BY 4.0)."])
        self.p(Missing("app screenshot", "[SCREENSHOT: app result page]"), align=WD_ALIGN_PARAGRAPH.CENTER)
        self.caption("Figure", "Screenshot of the Kisaan AI result page (to be inserted by the team).")

    def limitations(self):
        self.h("7 Limitations and ethical safeguards", 1)
        self.bullets(rd.under_training_facts(self.b) + [
            "Hardware: models were trained on Google Colab, while inference times were measured on a laptop "
            "CPU (batch size 1); times will differ on other hardware.",
            "Label noise: the source data contained images filed under conflicting labels; the detected cases "
            "were excluded, but undetected label errors may remain.",
            "Image style: many images are lab-style leaf photographs with simple backgrounds; field photographs "
            "with clutter, shadows or multiple leaves may perform worse.",
            "Supported classes only: other crops, other diseases and non-leaf images are mapped to the closest "
            "supported class or flagged as uncertain. A high confidence score is not proof of correctness.",
            "The confidence threshold was tuned on the validation split and is not guaranteed to transfer.",
            "Single dataset, two districts (Charsadda and Chitral): results do not establish performance in other "
            "regions, seasons or cameras.",
            "No treatment advice: the application never recommends pesticides or treatments; users must "
            "confirm with a qualified agricultural expert or extension service.",
            "The disease descriptions shown in the application are general draft text and have not been "
            "verified by an expert.",
            "Data use: the dataset is used under CC BY 4.0 with attribution."])

    def conclusion(self):
        b = self.b
        best = b.best_model()
        self.h("8 Conclusion and future work", 1)
        if best is not None:
            self.p("We audited the PlantCity dataset, found and avoided train/test leakage and label conflicts, "
                   "and compared a baseline CNN with a fine-tuned MobileNetV2 under a grouped, stratified split. "
                   f"The best model, {best.title}, reached a test accuracy of ", rd.pct(best.metric("accuracy")),
                   " and a macro-F1 of ", rd.f4(best.metric("macro_f1")), ".")
        else:
            self.p("We audited the PlantCity dataset and built a leakage-free evaluation pipeline. ",
                   Missing(b.label("models/<model>/eval_test/metrics.json")),
                   " (final results are filled automatically once evaluation outputs exist).")
        self.p("Future work includes: collecting field photographs with varied backgrounds; expert review of "
               "the detected label conflicts; calibration of the confidence scores; expert-verified disease "
               "information; and testing on additional regions and devices.")

    def references(self):
        self.h("References", 1)
        for r in REFERENCES:
            par = self.p(r, size=10)
            par.paragraph_format.left_indent = Inches(0.3)
            par.paragraph_format.first_line_indent = Inches(-0.3)

    def appendix(self):
        self.h("Appendix: How to run", 1)
        self.p("Set the Python path (Bash: export PYTHONPATH=src; PowerShell: $env:PYTHONPATH=\"src\"), then:")
        cmds = [
            "python -m kisaan.data_prep --zip data/raw/plantcity_originals_test.zip --images-dir data/images "
            "--out data/splits/manifest.csv --report-dir outputs/eda",
            "python -m kisaan.train --model cnn --epochs 40 --img-size 160 --cache --out outputs/models/cnn",
            "python -m kisaan.train --model mobilenetv2 --epochs 15 --fine-tune-epochs 15 --fine-tune-layers 40 "
            "--img-size 224 --cache --out outputs/models/mobilenetv2",
            "python -m kisaan.evaluate --model-dir outputs/models/cnn",
            "python -m kisaan.evaluate --model-dir outputs/models/mobilenetv2",
            "python -m kisaan.compare outputs/models/cnn outputs/models/mobilenetv2",
            "streamlit run app/streamlit_app.py",
            "python tools/audit_official_split.py   # official-split leakage audit (network; "
            "or --from-csv <file>)",
            "python tools/build_report.py   # this report",
            "python -m pytest -q"]
        for c in cmds:
            par = self.doc.add_paragraph()
            r = par.add_run(c)
            r.font.name = "Consolas"
            r.font.size = Pt(8.5)
            par.paragraph_format.space_after = Pt(2)
        self.h("Repository structure", 2)
        self.table(["Path", "Contents"],
                   [["src/kisaan/", "labels, data_prep, data, models, train, evaluate, compare, predict, app_helpers"],
                    ["app/", "Streamlit application"],
                    ["notebooks/", "Colab notebook (generated from src/)"],
                    ["tools/", "notebook, report and slide generators"],
                    ["tests/", "pytest suite"],
                    ["data/", "raw archive, extracted images, split manifest (not committed)"],
                    ["outputs/", "trained models, evaluation results, EDA (not committed)"],
                    ["reports/", "generated report and presentation"]],
                   "Repository structure.", font=9.5, widths=[1.6, 4.6])

    def build(self):
        self.title_page()
        self.abstract()
        self.introduction()
        self.dataset()
        self.methodology()
        self.results()
        self.discussion()
        self.prototype()
        self.limitations()
        self.conclusion()
        self.references()
        self.appendix()
        return self.doc


def _fmt(v, f):
    try:
        if v is None or v != v:
            return "n/a"
        return f.format(v)
    except (TypeError, ValueError):
        return str(v)


def build_report(outputs_dir="outputs", out="reports/Kisaan_AI_Final_Report.docx"):
    bundle = rd.load(outputs_dir)
    doc = Report(bundle).build()
    cp = doc.core_properties
    cp.author = "Muhammad Hassan, Fatima Rauf"
    cp.last_modified_by = "Fatima Rauf"
    cp.title = "Kisaan AI — Final Report"
    cp.subject = "Crop-leaf disease screening with computer vision"
    cp.comments = ""
    cp.keywords = "Kisaan AI, PlantCity, MobileNetV2, CNN, NUST"
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out))
    return out, bundle


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outputs-dir", default="outputs")
    ap.add_argument("--out", default="reports/Kisaan_AI_Final_Report.docx")
    a = ap.parse_args(argv)
    out, bundle = build_report(a.outputs_dir, a.out)
    print(f"Wrote {out}")
    rd.print_warnings(bundle)
    return out


if __name__ == "__main__":
    main()

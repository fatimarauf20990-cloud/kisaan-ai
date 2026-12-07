"""Shared loader for the report and slide generators.

Everything shown in the final report / presentation is read from the pipeline outputs
(outputs/eda, outputs/models/<m>, outputs/model_comparison.csv). Missing files or keys never raise: they
are recorded in ``Bundle.warnings`` and surface as ``Missing`` objects that the generators render as
"[MISSING: <file>]" placeholders. No number is ever invented.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

NAVY = "0B3954"
TEAL = "0E8C8C"
EXPECTED_MODELS = ("cnn", "mobilenetv2")
MODEL_TITLES = {"cnn": "Baseline CNN", "mobilenetv2": "MobileNetV2 (transfer learning)"}


class Missing:
    """A value that could not be loaded; renders as a placeholder."""

    def __init__(self, label: str, text: str | None = None):
        self.label = label
        self._text = text

    @property
    def text(self) -> str:
        return self._text or f"[MISSING: {self.label}]"

    def __str__(self) -> str:
        return self.text

    __repr__ = __str__


def is_missing(v) -> bool:
    return isinstance(v, Missing)


def pct(v, digits=1):
    """0.9731 -> '97.3%' (passes Missing / None through as Missing-safe)."""
    if is_missing(v) or isinstance(v, str):
        return v
    return f"{v * 100:.{digits}f}%"


def f4(v):
    return v if is_missing(v) or isinstance(v, str) else f"{v:.4f}"


def num(v):
    return v if is_missing(v) else f"{int(v):,}"


def leakage_pct(v):
    """57.0 (already a percentage) -> '57.0%'; Missing passes through."""
    return v if is_missing(v) else f"{v:.1f}%"


def leakage_sentence(b) -> list:
    """Parts (str / Missing) of the measured official-split leakage statement."""
    a = b.aud
    n, ex, wi = a("n_sampled"), a("n_exact"), a("n_within_confirm_threshold")
    pe, pw, th = a("pct_exact"), a("pct_within_confirm_threshold"), a("confirm_threshold")
    f = leakage_pct
    return ["In a random sample of ", num(n), " images from the official training archive, ", num(ex), " (", f(pe),
            ") were exact perceptual-hash matches (256-bit pHash distance 0, allowing for 90-degree rotations and "
            "mirroring) of an original image in the test archive, and ", num(wi), " (", f(pw),
            ") were within distance ", str(th), " (the threshold used for duplicate confirmation). The remaining "
            "images were not matched by this check; they may be more strongly transformed copies, but we did not "
            "verify this."]


def crop_of(class_id: str) -> str:
    return class_id.split("__")[0]


def pretty(class_id: str) -> str:
    crop, _, cond = class_id.partition("__")
    return f"{crop.capitalize()} - {cond.replace('_', ' ')}"


@dataclass
class ModelData:
    name: str
    dir: Path
    bundle: "Bundle"
    config: dict | None = None
    history: dict | None = None
    metrics: dict | None = None
    confused: pd.DataFrame | None = None
    cm: pd.DataFrame | None = None
    figs: dict = field(default_factory=dict)  # key -> Path | Missing

    @property
    def title(self) -> str:
        return MODEL_TITLES.get(self.name, self.name)

    def metric(self, key):
        if self.metrics is None:
            return Missing(self.bundle.label(f"models/{self.name}/eval_test/metrics.json"))
        if key == "accuracy_at_threshold" and key in self.metrics and self.metrics[key] is None:
            return "n/a (no test image reached the threshold)"  # legitimately null in metrics.json
        if key not in self.metrics or self.metrics[key] is None:
            return Missing(f"models/{self.name}/eval_test/metrics.json:{key}")
        return self.metrics[key]

    def cfg(self, key, default_missing=True):
        if self.config is None:
            return Missing(self.bundle.label(f"models/{self.name}/config.json"))
        if key not in self.config or self.config[key] is None:
            return Missing(f"models/{self.name}/config.json:{key}") if default_missing else None
        return self.config[key]

    def per_class_df(self) -> pd.DataFrame | None:
        if not self.metrics or not self.metrics.get("per_class"):
            return None
        rows = [{"class": c, "precision": v["precision"], "recall": v["recall"], "f1": v["f1-score"],
                 "support": int(v["support"])} for c, v in self.metrics["per_class"].items()]
        return pd.DataFrame(rows)

    def worst_classes(self, n=10):
        df = self.per_class_df()
        if df is None:
            return None
        return df.sort_values(["f1", "class"]).head(n).reset_index(drop=True)

    def crop_f1(self):
        """Mean F1 of the classes of each crop (unweighted), ascending."""
        df = self.per_class_df()
        if df is None:
            return None
        df = df.assign(crop=df["class"].map(crop_of))
        return df.groupby("crop")["f1"].mean().sort_values()

    def same_crop_error_share(self):
        """Share of off-diagonal errors whose predicted crop == true crop. None if unavailable."""
        if self.cm is None:
            return None
        ids = list(self.cm.index)
        total = same = 0
        for i, t in enumerate(ids):
            for j, p in enumerate(ids):
                if i == j:
                    continue
                n = int(self.cm.iloc[i, j])
                total += n
                if crop_of(t) == crop_of(p):
                    same += n
        if total == 0:
            return None
        return {"same": same, "total": total, "share": same / total}


@dataclass
class Bundle:
    outputs_dir: Path
    warnings: list = field(default_factory=list)
    summary: dict | None = None
    audit: dict | None = None
    class_counts: pd.DataFrame | None = None
    conflicts: pd.DataFrame | None = None
    pairs: pd.DataFrame | None = None
    figs: dict = field(default_factory=dict)  # eda figures
    models: list = field(default_factory=list)
    comparison: pd.DataFrame | None = None

    # ---- helpers
    def label(self, rel: str) -> str:
        return f"outputs/{rel}"

    def warn(self, msg: str):
        if msg not in self.warnings:
            self.warnings.append(msg)

    def summ(self, key):
        if self.summary is None:
            return Missing(self.label("eda/split_summary.json"))
        if key not in self.summary or self.summary[key] is None:
            return Missing(f"eda/split_summary.json:{key}")
        return self.summary[key]

    def aud(self, key):
        if self.audit is None:
            return Missing(self.label("eda/official_split_audit.json"))
        if key not in self.audit or self.audit[key] is None:
            return Missing(f"eda/official_split_audit.json:{key}")
        return self.audit[key]

    def split_count(self, split):
        sc = self.summ("split_counts")
        if is_missing(sc):
            return sc
        return sc.get(split, Missing(f"eda/split_summary.json:split_counts.{split}"))

    def model(self, name):
        return next((m for m in self.models if m.name == name), None)

    def best_model(self):
        """Model with the highest test macro-F1 (ties: accuracy); None if no metrics exist."""
        cands = [m for m in self.models if m.metrics and "macro_f1" in m.metrics]
        if not cands:
            return None
        return max(cands, key=lambda m: (m.metrics["macro_f1"], m.metrics.get("accuracy", 0)))

    def placeholders(self):
        """All distinct placeholder labels reported so far (for the final warning list)."""
        return list(self.warnings)


def _read_json(b: Bundle, path: Path, rel: str, optional=False):
    if not path.exists():
        if not optional:
            b.warn(f"[MISSING: {b.label(rel)}]")
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        b.warn(f"[MISSING: {b.label(rel)}] (unreadable: {e})")
        return None


def _read_csv(b: Bundle, path: Path, rel: str, index_col=None, optional=False):
    if not path.exists():
        if not optional:
            b.warn(f"[MISSING: {b.label(rel)}]")
        return None
    try:
        return pd.read_csv(path, index_col=index_col)
    except Exception as e:  # noqa: BLE001 - never crash the report
        b.warn(f"[MISSING: {b.label(rel)}] (unreadable: {e})")
        return None


def _fig(b: Bundle, path: Path, rel: str, optional=False):
    if path.exists():
        return path
    if not optional:
        b.warn(f"[MISSING: {b.label(rel)}]")
    return Missing(b.label(rel))


def load(outputs_dir) -> Bundle:
    root = Path(outputs_dir)
    b = Bundle(outputs_dir=root)
    eda = root / "eda"
    b.summary = _read_json(b, eda / "split_summary.json", "eda/split_summary.json")
    b.audit = _read_json(b, eda / "official_split_audit.json", "eda/official_split_audit.json")
    b.class_counts = _read_csv(b, eda / "class_counts.csv", "eda/class_counts.csv", index_col=None)
    b.conflicts = _read_csv(b, eda / "label_conflicts.csv", "eda/label_conflicts.csv")
    b.pairs = _read_csv(b, eda / "label_conflict_pairs.csv", "eda/label_conflict_pairs.csv", optional=True)
    for key, fn, optional in (("class_distribution", "class_distribution.png", False),
                              ("sample_grid", "sample_grid.png", False),
                              ("conflict_examples", "label_conflict_examples.png", True)):
        b.figs[key] = _fig(b, eda / fn, f"eda/{fn}", optional)
    if is_missing(b.figs["conflict_examples"]):
        b.warn(f"[MISSING: {b.label('eda/label_conflict_examples.png')}] (optional)")
    if b.pairs is None:
        b.warn(f"[MISSING: {b.label('eda/label_conflict_pairs.csv')}] (optional)")

    names = list(EXPECTED_MODELS)
    mdir = root / "models"
    if mdir.is_dir():
        names += sorted(p.name for p in mdir.iterdir() if p.is_dir() and p.name not in names
                        and (p / "config.json").exists())
    for name in names:
        d = mdir / name
        m = ModelData(name=name, dir=d, bundle=b)
        m.config = _read_json(b, d / "config.json", f"models/{name}/config.json")
        m.history = _read_json(b, d / "history.json", f"models/{name}/history.json", optional=True)
        ev = d / "eval_test"
        m.metrics = _read_json(b, ev / "metrics.json", f"models/{name}/eval_test/metrics.json")
        m.confused = _read_csv(b, ev / "top_confused_pairs.csv", f"models/{name}/eval_test/top_confused_pairs.csv")
        m.cm = _read_csv(b, ev / "confusion_matrix.csv", f"models/{name}/eval_test/confusion_matrix.csv",
                         index_col=0)
        m.figs = {
            # per-epoch logs are optional (the Colab runs did not keep them)
            "curves": _fig(b, d / "training_curves.png", f"models/{name}/training_curves.png", optional=True),
            "confusion": _fig(b, ev / "confusion_matrix.png", f"models/{name}/eval_test/confusion_matrix.png"),
            # misclassified.png is not written when the model makes no errors -> optional
            "misclassified": _fig(b, ev / "misclassified.png", f"models/{name}/eval_test/misclassified.png"),
            "threshold": _fig(b, ev / "threshold_curve.png", f"models/{name}/eval_test/threshold_curve.png"),
        }
        b.models.append(m)

    b.comparison = _read_csv(b, root / "model_comparison.csv", "model_comparison.csv")
    return b


def print_warnings(b: Bundle):
    if b.warnings:
        print(f"\n{len(b.warnings)} warning(s): inputs missing, placeholders were written:")
        for w in b.warnings:
            print("  -", w)
    else:
        print("\nNo missing inputs.")


def discussion_facts(b: Bundle) -> list[str]:
    """Factual sentences computed from the numbers only (no speculation)."""
    out = []
    with_metrics = [m for m in b.models if m.metrics]
    if len(with_metrics) >= 2:
        ranked = sorted(with_metrics, key=lambda m: -m.metrics["macro_f1"])
        a, c = ranked[0], ranked[1]
        d_acc = (a.metrics["accuracy"] - c.metrics["accuracy"]) * 100
        d_f1 = (a.metrics["macro_f1"] - c.metrics["macro_f1"])
        out.append(f"{a.title} achieved the higher test macro-F1 ({a.metrics['macro_f1']:.4f} against "
                   f"{c.metrics['macro_f1']:.4f}, a difference of {d_f1:.3f}) and "
                   f"{'higher' if d_acc >= 0 else 'lower'} accuracy ({a.metrics['accuracy']:.4f} against "
                   f"{c.metrics['accuracy']:.4f}, a difference of {abs(d_acc):.1f} percentage points).")
    elif len(with_metrics) == 1:
        m = with_metrics[0]
        out.append(f"Only {m.title} has test results available (accuracy {m.metrics['accuracy']:.4f}, "
                   f"macro-F1 {m.metrics['macro_f1']:.4f}).")
    best = b.best_model()
    if best is not None:
        w = best.worst_classes(5)
        if w is not None and len(w):
            items = ", ".join(f"{pretty(r['class'])} (F1 {r['f1']:.2f}, n={r['support']})" for _, r in w.iterrows())
            out.append(f"For {best.title}, the lowest-scoring classes on the test split are: {items}.")
        cf = best.crop_f1()
        if cf is not None and len(cf):
            lo = cf.head(3)
            out.append("Averaged over their classes, the crops with the lowest F1 are "
                       + ", ".join(f"{c.capitalize()} ({v:.3f})" for c, v in lo.items())
                       + f"; the highest is {cf.index[-1].capitalize()} ({cf.iloc[-1]:.3f}).")
        sh = best.same_crop_error_share()
        if sh is not None:
            out.append(f"Of the {sh['total']} misclassified test images of {best.title}, {sh['same']} "
                       f"({sh['share'] * 100:.1f}%) were assigned to another class of the same crop "
                       f"(predicted crop equal to true crop).")
        elif best.cm is not None:
            out.append(f"{best.title} made no errors on the test split.")
        cov, acc = best.metric("coverage_at_threshold"), best.metric("accuracy_at_threshold")
        thr = best.metric("confidence_threshold")
        if not any(is_missing(v) or isinstance(v, str) for v in (cov, acc, thr)):
            out.append(f"At the confidence threshold of {thr:.2f} chosen on the validation split, "
                       f"{best.title} answered {cov * 100:.1f}% of test images with an accuracy of "
                       f"{acc * 100:.1f}% on those answered images.")
    return out


INFERENCE_HARDWARE = "a laptop CPU (Intel Core i7-7600U, 16 GB RAM)"


def tf_version(b: Bundle):
    """TensorFlow version recorded in the model configs (the training environment), else Missing."""
    for m in b.models:
        if m.config and m.config.get("tf_version"):
            return m.config["tf_version"]
    return Missing("models/<model>/config.json:tf_version")


def local_tf_version() -> str | None:
    """TensorFlow version installed where the report is built (used for local evaluation), if any."""
    try:
        from importlib.metadata import version
        return version("tensorflow")
    except Exception:  # noqa: BLE001
        return None


def environment_sentence(b: Bundle) -> list:
    """Training / evaluation environment, with the training TensorFlow version read from config.json."""
    parts = ["The models were trained on Google Colab with TensorFlow ", str(tf_version(b)), ". "]
    loc = local_tf_version()
    parts.append("Test evaluation and inference timing were run locally on " + INFERENCE_HARDWARE
                 + (f" with TensorFlow {loc}." if loc else "."))
    return parts


def latency_note() -> str:
    return ("Inference time (ms/image) was measured on the laptop CPU described above (Intel Core i7-7600U) with "
            "batch size 1, after one warm-up call.")


def training_time_sentence(b: Bundle) -> list:
    parts = []
    for m in b.models:
        tt = m.cfg("training_time_seconds")
        ep = m.cfg("epochs_run")
        if is_missing(tt) or is_missing(ep):
            parts.append(f"{m.title}: {tt if is_missing(tt) else ep}")
        else:
            parts.append(f"{m.title}: {tt:.0f} s ({tt / 60:.1f} min) for {ep} epochs")
    return ["Training time on Google Colab was " + "; ".join(str(p) for p in parts) + "."] if parts else []


def has_history(m: ModelData) -> bool:
    return bool(((m.history or {}).get("history") or {}).get("val_loss"))


def logs_note(b: Bundle) -> str | None:
    """One plain sentence when per-epoch training logs are unavailable for any model, else None."""
    if all(has_history(m) for m in b.models if m.config):
        return None
    return ("Per-epoch training logs from the Google Colab runs were not kept, so training curves are not shown; "
            "epoch counts and training times are taken from each model's config.json.")


def under_training(m: ModelData):
    """Dict with best/last epoch (1-based) of val_loss, or None if history is unavailable."""
    h = (m.history or {}).get("history", {})
    vl = h.get("val_loss")
    if not vl:
        return None
    best = min(range(len(vl)), key=lambda i: vl[i])
    return {"best": best + 1, "last": len(vl), "at_limit": best == len(vl) - 1}


def under_training_facts(b: Bundle) -> list[str]:
    """Computed from history.json. With restore-best early stopping (patience 5), a best epoch equal to the
    last epoch run means training did not early-stop but ended at the epoch limit."""
    out = []
    for m in b.models:
        u = under_training(m)
        if u is None:
            continue
        if u["at_limit"]:
            out.append(f"{m.title}: the lowest validation loss occurred at epoch {u['best']} of {u['last']}, the "
                       f"last epoch run, and early stopping did not trigger. Training therefore stopped at the "
                       f"epoch limit while validation loss was still improving, so the model may be under-trained "
                       f"and longer training could improve it.")
        else:
            out.append(f"{m.title}: the lowest validation loss occurred at epoch {u['best']} of {u['last']} "
                       f"epochs run, so training had passed its best point.")
    return out

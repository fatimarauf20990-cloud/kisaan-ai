"""Pure helpers for the Streamlit app (no streamlit import, so they are unit-testable)."""
import json
import os
from pathlib import Path

from kisaan.labels import CLASSES, ID_TO_INFO

DISEASE_INFO_PATH = Path(__file__).with_name("disease_info.json")
PREFERRED_MODEL = "mobilenetv2"
MODELS_DIR_ENV = "KISAAN_MODELS_DIR"
DEFAULT_MODELS_DIR = Path(__file__).resolve().parents[2] / "outputs" / "models"

DISCLAIMER = ("This is an educational prototype. Confirm with a qualified agricultural expert or "
              "extension service before making any decisions. Kisaan AI does not give treatment "
              "or pesticide advice.")
ATTRIBUTION = "Dataset: PlantCity (Khan et al., 2025), licensed CC BY 4.0."
UNCERTAIN_MESSAGE = "Uncertain — the image may be unclear or outside the supported crops/diseases."
NO_MODEL_MESSAGE = ("No trained model was found. Train a model first (see the README: use the Colab "
                    "notebook or the local training commands) and place it under outputs/models/<name>/ "
                    "with model.keras and config.json.")


def models_root():
    env = os.environ.get(MODELS_DIR_ENV)
    return Path(env) if env else DEFAULT_MODELS_DIR


def find_models(root=None):
    """Names of subdirectories of root containing model.keras and config.json (sorted)."""
    root = Path(root) if root is not None else models_root()
    if not root.is_dir():
        return []
    return sorted(d.name for d in root.iterdir()
                  if d.is_dir() and (d / "model.keras").is_file() and (d / "config.json").is_file())


def default_model_index(names):
    return names.index(PREFERRED_MODEL) if PREFERRED_MODEL in names else 0


def load_disease_info(path=DISEASE_INFO_PATH):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def model_summary(model_dir):
    """Plain dict with name, img_size, threshold and (if available) test accuracy / macro-F1."""
    model_dir = Path(model_dir)
    config = json.loads((model_dir / "config.json").read_text())
    out = {"name": model_dir.name, "img_size": config.get("img_size"),
           "threshold": config.get("confidence_threshold"),
           "test_accuracy": None, "test_macro_f1": None}
    mpath = model_dir / "eval_test" / "metrics.json"
    if mpath.is_file():
        m = json.loads(mpath.read_text())
        out["test_accuracy"] = m.get("accuracy")
        out["test_macro_f1"] = m.get("macro_f1")
    return out


def crops_and_classes():
    """{crop display name: [condition display names]} for the 'Supported crops' list."""
    out = {}
    for c in CLASSES:
        crop = c.display_name.split(" — ")[0]
        out.setdefault(crop, []).append(c.display_name.split(" — ", 1)[1])
    return out


def format_result(result, disease_info=None):
    """PredictionResult -> plain dict for the UI. No single label is given when not confident."""
    disease_info = disease_info if disease_info is not None else load_disease_info()
    top = []
    for cid, p in result.top_k:
        info = ID_TO_INFO.get(cid)
        top.append({"class_id": cid, "name": info.display_name if info else cid,
                    "probability": float(p)})
    out = {"confident": bool(result.is_confident), "threshold": result.threshold,
           "problems": list(result.problems), "top3": top, "message": None,
           "label": None, "crop": None, "is_healthy": None, "confidence": None, "info": None}
    if result.is_confident and top:
        best = top[0]
        info = ID_TO_INFO.get(best["class_id"])
        out.update(label=best["name"], confidence=best["probability"],
                   crop=info.crop if info else None, is_healthy=info.is_healthy if info else None,
                   info=disease_info.get(best["class_id"]))
    else:
        out["message"] = UNCERTAIN_MESSAGE
    return out

"""Generate notebooks/kisaan_ai_colab.ipynb from src/kisaan (so the notebook never drifts from the source).

    python tools/build_colab_notebook.py
"""
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
SRC_PKG = ROOT / "src" / "kisaan"
OUT = ROOT / "notebooks" / "kisaan_ai_colab.ipynb"
BASE = "/content/kisan_ai"
ZIP_URL = ("https://data.mendeley.com/public-files/datasets/w8kh2xkspx/files/"
           "cc5d2e50-03cd-450c-a444-4c6f48683d45/file_downloaded")

INTRO = """# Kisaan AI: train the crop-leaf disease classifiers on Colab

This notebook trains two models (a small CNN baseline and a fine-tuned MobileNetV2) on the PlantCity
dataset (52 classes, 12 crops from Pakistan), evaluates them on a held-out test split, and packages the
results so you can use them in the local Streamlit app.

**Before you start:** `Runtime > Change runtime type > T4 GPU`, then `Runtime > Run all`.

**What you will get** (roughly 1 to 2 hours on a T4; times vary):
- dataset EDA plots and the split summary,
- two trained models with training curves,
- test-set metrics, confusion matrices and a misclassified-image grid for each model,
- a model comparison table,
- `kisaan_outputs.zip` to download (unzip it into your local `kisan.ai` folder).

**Dataset:** PlantCity (Khan et al., 2025), Mendeley Data, DOI 10.17632/w8kh2xkspx.4, licence CC BY 4.0.
We use only the 10,667 original images and make our own grouped, stratified 70/15/15 split (the official
train archive contains augmented copies of test originals, which would leak)."""

GPU = f"""import subprocess, tensorflow as tf, keras
print("TensorFlow", tf.__version__, "| Keras", keras.__version__)
print(subprocess.run("nvidia-smi", shell=True, capture_output=True, text=True).stdout or "nvidia-smi not available")
gpus = tf.config.list_physical_devices("GPU")
print("GPUs:", gpus)
if not gpus:
    print("WARNING: no GPU found. Training will be very slow. Use Runtime > Change runtime type > T4 GPU. Continuing anyway.")"""

SETUP = f"""import os
os.makedirs("{BASE}/src/kisaan", exist_ok=True)
os.makedirs("{BASE}/data/raw", exist_ok=True)
%cd {BASE}
os.environ["PYTHONPATH"] = "{BASE}/src" + os.pathsep + os.environ.get("PYTHONPATH", "")

import subprocess, sys


def run(module, *args):
    # live output (not captured); check=True raises CalledProcessError on failure, which stops Run all
    subprocess.run([sys.executable, "-m", module, *args], check=True)"""

DOWNLOAD = f'''import os, shutil, time, urllib.request, urllib.error, zipfile

URL = "{ZIP_URL}"
DRIVE_ZIP = "/content/drive/MyDrive/plantcity_originals_test.zip"  # edit if your zip is somewhere else in Drive
DEST = "data/raw/plantcity_originals_test.zip"
EXPECTED_IMAGES = 10667
IMG_EXT = (".jpg", ".jpeg", ".png")


def zip_ok(path):
    try:
        with zipfile.ZipFile(path) as z:
            n = sum(1 for i in z.infolist() if i.filename.lower().endswith(IMG_EXT))
            return z.testzip() is None and n == EXPECTED_IMAGES, n
    except Exception:  # BadZipFile, EOFError, zlib.error, OSError on truncated files
        return False, 0


def download(url, dest, retries=8, chunk=1 << 20):
    for attempt in range(1, retries + 1):
        have = os.path.getsize(dest) if os.path.exists(dest) else 0
        req = urllib.request.Request(url, headers={{"Range": f"bytes={{have}}-"}} if have else {{}})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                if have and r.status != 206:  # server ignored Range: restart from scratch
                    have = 0
                with open(dest, "ab" if have else "wb") as f:
                    while True:
                        b = r.read(chunk)
                        if not b:
                            break
                        f.write(b)
            return
        except urllib.error.HTTPError as e:
            if e.code == 416:  # already complete
                return
            if 400 <= e.code < 500:  # client error (e.g. 403 block): retrying will not help
                raise RuntimeError(f"download refused: HTTP {{e.code}}")
            print(f"attempt {{attempt}} failed: {{e}}")
        except Exception as e:
            print(f"attempt {{attempt}} failed: {{e}}")
        time.sleep(min(30, 2 ** attempt))
    raise RuntimeError("download failed after retries")


os.makedirs(os.path.dirname(DEST), exist_ok=True)

# 1. Already here and valid: nothing to do.
ok, n = zip_ok(DEST) if os.path.exists(DEST) else (False, 0)

# 2. On Colab, look for the zip in Google Drive.
if not ok:
    try:
        from google.colab import drive
    except ImportError:
        drive = None  # not on Colab
    if drive is not None:
        try:
            drive.mount("/content/drive")
            if os.path.exists(DRIVE_ZIP):
                shutil.copy(DRIVE_ZIP, DEST)
                ok, n = zip_ok(DEST)
                print("copied from Google Drive" if ok else "the file in Google Drive is not a valid PlantCity zip")
            else:
                print(f"{{DRIVE_ZIP}} not found in Google Drive")
        except Exception as e:
            print(f"Google Drive step skipped: {{e}}")

# 3. Fall back to downloading from Mendeley (it may answer 403 on Colab).
if not ok:
    if os.path.exists(DEST) and not zip_ok(DEST)[0]:
        os.remove(DEST)  # drop a bad Drive copy so the download starts clean
    try:
        download(URL, DEST)
    except RuntimeError as e:
        print(e)
    ok, n = zip_ok(DEST) if os.path.exists(DEST) else (False, 0)

# 4. Still not ok: clean up and tell the user what to do.
if not ok:
    if os.path.exists(DEST):
        os.remove(DEST)  # do not leave a bad/partial file behind: a rerun would resume from it and fail again
    raise RuntimeError("Could not get the dataset zip. Mendeley may be blocking Colab (HTTP 403). "
                       f"Download the zip in your own browser from {{URL}} , upload it to the top of "
                       "My Drive (not inside a folder) named plantcity_originals_test.zip, then rerun this cell.")
print(f"{{DEST}}: {{os.path.getsize(DEST) / 1e6:.0f}} MB, {{n}} images, valid={{ok}}")'''

PREP = """run("kisaan.data_prep", "--zip", "data/raw/plantcity_originals_test.zip", "--images-dir", "data/images",
    "--out", "data/splits/manifest.csv", "--report-dir", "outputs/eda")"""

EDA = """import json
from IPython.display import Image, display
display(Image("outputs/eda/class_distribution.png"))
print(json.dumps(json.load(open("outputs/eda/split_summary.json")), indent=2))"""

TRAIN_CNN = """run("kisaan.train", "--model", "cnn", "--epochs", "40", "--img-size", "160", "--cache",
    "--out", "outputs/models/cnn")"""
TRAIN_MNV2 = """run("kisaan.train", "--model", "mobilenetv2", "--epochs", "15", "--fine-tune-epochs", "15",
    "--fine-tune-layers", "40", "--img-size", "224", "--cache", "--out", "outputs/models/mobilenetv2")"""

EVAL = """run("kisaan.evaluate", "--model-dir", "outputs/models/cnn")
run("kisaan.evaluate", "--model-dir", "outputs/models/mobilenetv2")
run("kisaan.compare", "outputs/models/cnn", "outputs/models/mobilenetv2")"""

SHOW = """import pandas as pd
from IPython.display import Image, display, Markdown

display(pd.read_csv("outputs/model_comparison.csv"))
for m in ("cnn", "mobilenetv2"):
    print("=" * 20, m)
    for f in ("training_curves.png", "eval_test/confusion_matrix.png", "eval_test/misclassified.png"):
        display(Image(f"outputs/models/{m}/{f}"))"""

PACKAGE = """import os, zipfile, fnmatch

ZIP_PATH = "/content/kisaan_outputs.zip"
with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED) as z:
    for dirpath, _, files in os.walk("outputs"):
        for name in files:
            if fnmatch.fnmatch(name, "best_stage*.weights.h5"):
                continue  # intermediate checkpoints: skip to save space (model.weights.h5 is kept)
            z.write(os.path.join(dirpath, name))
    z.write("data/splits/manifest.csv")
print(f"{ZIP_PATH}: {os.path.getsize(ZIP_PATH) / 1e6:.1f} MB")
try:
    from google.colab import files
    files.download(ZIP_PATH)
except Exception as e:
    print("Automatic download unavailable (not on Colab?):", e)
print("Unzip kisaan_outputs.zip into your local kisan.ai folder so you get outputs/models/cnn and outputs/models/mobilenetv2 "
      "(plus data/splits/manifest.csv), then run: streamlit run app/streamlit_app.py")"""


def source_files():
    files = sorted(SRC_PKG.glob("*.py")) + [SRC_PKG / "disease_info.json"]
    return files


def build():
    cells = [
        new_markdown_cell(INTRO),
        new_markdown_cell("## 1. Check the GPU\nTraining on CPU would take far too long, so we check a GPU is attached."),
        new_code_cell(GPU),
        new_markdown_cell("## 2. Install extra packages\nColab already has TensorFlow, scikit-learn, pandas and matplotlib; "
                          "we only need `imagehash` (used to find near-duplicate images)."),
        new_code_cell("!pip install -q imagehash"),
        new_markdown_cell("## 3. Create the project source\nThe next cells write the `kisaan` Python package "
                          "(generated from the repository by `tools/build_colab_notebook.py`) into "
                          f"`{BASE}/src/kisaan/`. Do not edit them here; edit the repository and regenerate."),
        new_code_cell(SETUP),
    ]
    for f in source_files():
        text = f.read_text(encoding="utf-8")
        cells.append(new_code_cell(f"%%writefile {BASE}/src/kisaan/{f.name}\n{text}"))
    cells += [
        new_markdown_cell("## 4. Download the dataset\nFirst looks for the zip in your Google Drive "
                          "(`My Drive/plantcity_originals_test.zip`; Colab will ask you to allow Drive access). "
                          "If it is not there, downloads the 10,667 original PlantCity images from Mendeley Data "
                          "(resumes and retries if the connection drops). Mendeley may block Colab with a 403 error; "
                          "if so, download the zip in your browser and upload it to My Drive. "
                          "Either way, the zip is checked to be intact and to have the expected number of images."),
        new_code_cell(DOWNLOAD),
        new_markdown_cell("## 5. Prepare the data\nExtracts images, finds near-duplicates with perceptual hashing, and builds a "
                          "stratified 70/15/15 train/val/test split in which duplicate groups never cross splits."),
        new_code_cell(PREP),
        new_code_cell(EDA),
        new_markdown_cell("## 6. Train the baseline CNN\nA small CNN trained from scratch. Early stopping will usually end "
                          "training before 40 epochs. `--cache` keeps decoded images in RAM as uint8 for speed."),
        new_code_cell(TRAIN_CNN),
        new_markdown_cell("## 7. Train MobileNetV2 (transfer learning)\nStage 1 trains a new classifier head on a frozen "
                          "ImageNet-pretrained base; stage 2 fine-tunes the top 40 layers at a low learning rate."),
        new_code_cell(TRAIN_MNV2),
        new_markdown_cell("## 8. Evaluate on the test split and compare\nThe test split is used only here. Evaluation also "
                          "picks the confidence threshold (from the validation split) used by the app."),
        new_code_cell(EVAL),
        new_code_cell(SHOW),
        new_markdown_cell("## 9. Package the results\nZips `outputs/` (models, evaluation, EDA, comparison) and the split "
                          "manifest, leaving out intermediate weight checkpoints, and starts a download."),
        new_code_cell(PACKAGE),
    ]
    nb = new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["accelerator"] = "GPU"
    nb.metadata["colab"] = {"provenance": [], "gpuType": "T4"}
    for i, c in enumerate(nb.cells):
        c["id"] = f"cell{i:03d}"
    nbformat.validate(nb)
    return nb


def render():
    return nbformat.writes(build()) + "\n"


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(render(), encoding="utf-8", newline="\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()

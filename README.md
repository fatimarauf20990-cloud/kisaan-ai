# Kisaan AI — Seeing Crop Health Before It Spreads

Crop-leaf disease classifier for 52 classes (12 crops, healthy and diseased) from the PlantCity dataset (Pakistan),
with a Streamlit app. NUST BS AI course project.
Authors: Muhammad Hassan, Fatima Rauf.

After an upload or camera capture, confident predictions show three general preventive measures
below the result. Similar conditions share guidance. Uncertain predictions show possible matches
without preventive advice. These tips are not a diagnosis or a treatment plan.
References include [University of Minnesota Extension](https://extension.umn.edu/garden-and-home/yard-and-garden/gardening-in-minnesota/yard-and-garden-problems/preventing-plant-diseases-in-the-garden)
and [UC IPM](https://ipm.ucanr.edu/home-and-landscape/spider-mites/).

## Quick start (Windows)

1. Download or clone this repository (with the trained models in `outputs/models/`).
2. Double-click `run_kisaan.bat`.
3. The first run creates a `.venv` and installs the packages (needs Python 3.10-3.14 and an internet connection; it
   can take 5-10 minutes). Later runs start in seconds.
4. The app opens in Google Chrome (usually http://127.0.0.1:8501). If Chrome is unavailable, the default browser opens instead. Keep the launcher window open while using the app. Close it to stop the server.

## Results

Test split (1,589 images the models never saw), evaluated once. Models trained on Google Colab; inference time
measured on a laptop CPU (Intel Core i7-7600U), one image at a time.

| Model | Accuracy | Top-3 accuracy | Macro-F1 | Parameters | Size | ms / image (CPU) |
|---|---|---|---|---|---|---|
| MobileNetV2 (transfer learning) | 91.4% | 99.2% | 0.908 | 2.32 M | 23.7 MB | 232 |
| Baseline CNN | 70.7% | 91.6% | 0.679 | 0.40 M | 4.9 MB | 36 |

Full numbers: `outputs/model_comparison.md` and `outputs/models/*/eval_test/`. Final report and slides: `reports/`.

## Data-leakage finding

The official PlantCity `train.zip` contains augmented copies of images that are also in the test set. We verified this
with perceptual hashing (pHash). To avoid inflated results we use only the 10,667 original images and make our own
grouped, stratified 70/15/15 train/val/test split: near-duplicate images (pHash distance threshold) form one group,
and a group never crosses splits. The zip also contains byte-identical or near-identical images filed under
*different* classes (the same photo or re-shot leaf with two labels). These are found in two stages. Candidates are
cross-label pairs whose 64-bit pHash distance is <= 10 (`--conflict-candidate-threshold`); a candidate is confirmed
when the 256-bit pHash (`hash_size=16`) distance is <= 44 (`--conflict-confirm-threshold`), which rejects different
leaves photographed on similar white paper. On the real data this gave 1,209 candidate pairs, of which 16 were
confirmed (256-bit distance 0 to 42) and 1,193 rejected (256-bit distance 50 to 128), so the two groups are cleanly
separated. The 30 images that are endpoints of confirmed pairs (14 clusters) are excluded from the dataset. Evidence
is in `outputs/eda/label_conflict_pairs.csv` (all candidate pairs with d64, d256 and confirmed flag),
`label_conflicts.csv`, `label_conflict_examples.png` and `split_summary.json`. Within-class near-duplicate grouping
for the split still uses the 64-bit pHash with threshold 6.

## Repository layout

```
src/kisaan/        labels, data_prep, data, models, train, evaluate, compare, predict, app_helpers, disease_info.json
app/               streamlit_app.py, ui_style.py
notebooks/         kisaan_ai_colab.ipynb (generated)
tools/             build_colab_notebook.py (regenerates the notebook from src/)
tests/             pytest suite
data/              raw zip, extracted images, split manifest (not committed)
outputs/           trained models, evaluation results, EDA (committed)
reports/           final report (.docx) and presentation (.pptx)
run_kisaan.bat     one-click Windows launcher
```

## Local setup

```
python -m venv .venv
.venv\Scripts\activate          # Windows;  source .venv/bin/activate on Linux/macOS
pip install -r requirements.txt
```

## Train on Colab (recommended)

1. Open `notebooks/kisaan_ai_colab.ipynb` in Google Colab.
2. If Mendeley blocks the download from Colab (HTTP 403), download the dataset zip in your browser and upload it to
   the top of your Google Drive (My Drive) as `plantcity_originals_test.zip`. The notebook looks for it there first.
3. `Runtime > Change runtime type > T4 GPU`, then `Runtime > Run all`. It gets the data, trains both models,
   evaluates them and downloads `kisaan_outputs.zip`.
4. Unzip it into your local `kisan.ai` folder so you get `outputs/models/cnn/`, `outputs/models/mobilenetv2/`
   and `data/splits/manifest.csv`.

If you change anything in `src/kisaan/`, regenerate the notebook: `python tools/build_colab_notebook.py`
(a test fails if the notebook is out of date).

## Run locally

Bash (Git Bash / Linux / macOS):

```
export PYTHONPATH=src
```

PowerShell:

```
$env:PYTHONPATH="src"
```

Then:

```
python -m kisaan.data_prep --zip data/raw/plantcity_originals_test.zip --images-dir data/images --out data/splits/manifest.csv --report-dir outputs/eda
python -m kisaan.train --model cnn --epochs 40 --img-size 160 --cache --out outputs/models/cnn
python -m kisaan.train --model mobilenetv2 --epochs 15 --fine-tune-epochs 15 --fine-tune-layers 40 --img-size 224 --cache --out outputs/models/mobilenetv2
python -m kisaan.evaluate --model-dir outputs/models/cnn
python -m kisaan.evaluate --model-dir outputs/models/mobilenetv2
python -m kisaan.compare outputs/models/cnn outputs/models/mobilenetv2
```

The comparison table reports `ms_per_image` (single-image latency) together with the `device` (CPU or GPU) it was
measured on; numbers measured on Colab's GPU are not comparable with local CPU latency.

Training on CPU is slow; use Colab for the full runs.

## Run the app

```
streamlit run app/streamlit_app.py
```

The app lists models found in `outputs/models/` (override with the `KISAAN_MODELS_DIR` environment variable) and
prefers `mobilenetv2`. Without a trained model it shows instructions instead.

## Tests

```
python -m pytest -q
```
(with `PYTHONPATH=src` set, as above)

## Limitations and safeguards

- The model only recognises the 52 classes it was trained on; anything else (other crops, other diseases, non-leaf
  images) will still be mapped to the closest class or flagged as uncertain.
- A high confidence score is not proof of a correct answer.
- Field performance may differ from the test split: the images come from one dataset with its own cameras, lighting
  and backgrounds.
- Predictions below a confidence threshold are shown as "uncertain" with possible matches, not as an answer.
  The threshold is chosen on the validation split as the lowest value at which accuracy on accepted images is at
  least 0.95 (otherwise the best accuracy among thresholds that keep at least 50% coverage), and is never lower
  than 0.50. Images that fail the basic checks (too small, extreme aspect ratio, almost uniform) are always shown as
  uncertain. `config.json` records `confidence_threshold` and `confidence_threshold_rule`.
- Models trained on Colab may use newer TensorFlow/Keras than your machine. If `model.keras` cannot be loaded,
  the app rebuilds the architecture and loads `model.weights.h5` (a warning is logged). `config.json` records
  `keras_version` and `tf_version`.
- The disease descriptions in `src/kisaan/disease_info.json` are general, draft text that has not been verified by an
  expert.
- Kisaan AI gives no treatment or pesticide advice. Always confirm with a qualified agricultural expert or extension
  service. This is an educational prototype.

## Attribution and references

- Dataset: Khan, M. S., Nisa, K., Ahmad, I., Zubair, M., & Alshammari, K. (2025). PlantCity dataset. Mendeley Data,
  https://doi.org/10.17632/w8kh2xkspx.4 — licence CC BY 4.0.
- Paper: Khan, M. S., Nisa, K., Ahmad, I., Zubair, M., & Alshammari, K. (2025). *Data in Brief*, 63, 112130.
  https://doi.org/10.1016/j.dib.2025.112130
- MobileNetV2: Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C. (2018). MobileNetV2: Inverted Residuals
  and Linear Bottlenecks. arXiv:1801.04381.

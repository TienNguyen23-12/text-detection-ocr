# text-detection-ocr
Text Detection & OCR pipeline following the Digital Image Processing Handbook (Classical DIP on HSI, Morphology/Canny, Deep CNN classifier, Tesseract OCR, and OpenCV pretrained EAST benchmark) — HCM-UTE Final Project.

## Environment Setup

Create and activate the virtual environment, then install runtime and dev dependencies (`pip >= 25.1` for `--group dev`):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install --group dev
```

On macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install --group dev
```

## Model Files

These files are not stored in Git. Place them at the paths below before running the app or the benchmark:

| File | Used by | Source |
|---|---|---|
| Tesseract OCR program | all presets | Tesseract installer; found on `PATH` or in `C:\Program Files\Tesseract-OCR` |
| `data/models/tessdata/eng.traineddata` | all presets (optional, larger English model) | `tesseract-ocr/tessdata_best` on GitHub |
| `data/models/frozen_east_text_detection.pb` | preset 4 | link in OpenCV's `samples/dnn/text_detection.py` |
| `outputs/best_text_cnn.pth` | preset 3 | output of the Kaggle training run |

The demo, the benchmark and the ablation report a missing `best_text_cnn.pth`, and the benchmark also stops when the EAST `.pb` is missing. Both commands take `--cnn-weights` for another location; the benchmark also takes `--east-model`.

## Code Quality & Tests

Configuration for Ruff and Pytest lives in `pyproject.toml`, and GitHub Actions (`.github/workflows/ci.yml`) automatically runs these checks on every `push` and `pull_request` to `main` and `dev`:

```bash
ruff check .
ruff format --check .
pytest -v
```

To auto-format code before committing:

```bash
ruff format .
```

## Local Git Hooks (Pre-Commit & Pre-Push)

Enable the shared repository hooks once after cloning/pulling so Git automatically runs lint, format, zero-comment, YAML, and `pytest` checks before commits and pushes:

```bash
git config core.hooksPath .githooks
```

## Kaggle Training & Run Commands

1. **Load `.env` once per terminal session** (needed for `KAGGLE_API_TOKEN` when calling `kaggle` CLI directly; or run `kaggle auth login` once permanently):

```powershell
Get-Content .env | ForEach-Object { if ($_ -match '^\s*([^#=]+?)\s*=\s*(.+?)\s*$') { Set-Item "env:$($matches[1])" ($matches[2].Trim('"').Trim("'")) } }
```

On macOS/Linux:

```bash
set -a && source .env && set +a
```

2. **Kaggle GPU training commands** (make sure any interactive GPU Editor session on Kaggle is stopped first):

```powershell
kaggle kernels push -p data\kaggle_kernel
kaggle kernels status tiennguyen2312/xlas-hcm-ute
kaggle kernels output tiennguyen2312/xlas-hcm-ute -p outputs
```

3. **Local app, evaluation & training commands**:

```powershell
python -m src.app.qt_app
python -m src.evaluation.benchmark --dataset-dir <dataset folder>
python -m src.evaluation.benchmark --dataset-dir <test folder> --full-test-set
python -m src.evaluation.ablation --dataset-dir <dataset folder>
python -m src.evaluation.ablation --dataset-dir <test folder> --detection-only --conditions clean rotated
python -m src.pipeline.train_text_cnn
```

Without `--dataset-dir`, the benchmark reads the Kaggle paths in `configs/kaggle.yaml`. With it, the benchmark splits the folder again and keeps 20% of the images as the test set. Add `--full-test-set` when the folder is already a held-out test set, so every image is scored.

The ablation always uses every image in the folder. `--conditions` picks the degradations for both experiments (`clean`, `salt_pepper`, `gaussian_noise`, `motion_blur`, `low_light`, `uneven_illumination`, `rotated`); `--detection-only` skips OCR.

## Results

Text detection measured on 2026-12-23 at IoU 0.5. Ground truth and predictions are both merged into text lines before matching, and predictions on illegible (`###`) regions are ignored.

| Preset | Precision, 50 FUNSD test forms | Recall | F1 | mAP | F1, 1 sample receipt |
|---|---|---|---|---|---|
| 1. Sobel baseline | 0.749 | 0.599 | 0.666 | 0.480 | 0.885 |
| 2. DIP + Sobel | **0.751** | 0.597 | 0.665 | 0.480 | 0.885 |
| 3. DIP + Deep CNN (proposed) | 0.696 | 0.689 | 0.692 | 0.605 | **0.991** |
| 4. DIP + pretrained EAST, 1280x1280 | 0.727 | 0.740 | **0.734** | **0.617** | 0.868 |

Preset 3 finds more lines than the baseline (recall +0.089, 95% interval 0.057 to 0.121) but with lower precision, so its F1 lead of 0.026 is not conclusive (95% interval -0.003 to 0.056). All classical detectors use the same width-to-height limit of 40.

About three quarters of the boxes of presets 1 and 2 have confidence 1.0. Boxes with equal confidence count as one step in mAP, so the value does not depend on the image order, but it says little about how well these presets rank their boxes; compare presets by F1. The receipt is a web image that was also used to tune the preprocessing and the detector, so its score is an illustration, not evidence on unseen images.

DIP preprocessing helps preset 3 most on degraded forms: F1 rises from 0.157 to 0.702 with salt-and-pepper noise and from 0.140 to 0.702 at 8 degrees of rotation. It does not improve detection on clean forms.

The demo uses the same detector settings as this table for still images. Camera and video run EAST at 320x320 to stay responsive, so preset 4 misses more small text there.

### Reading accuracy, 50 FUNSD test forms

| Preset | End-to-end CER | CER, matched lines | WER, matched lines | Matched lines read exactly |
|---|---|---|---|---|
| 1. Sobel baseline | 0.847 | 0.126 | 0.360 | **0.560** |
| 2. DIP + Sobel | 0.867 | 0.123 | 0.364 | 0.555 |
| 3. DIP + Deep CNN (proposed) | **0.601** | **0.119** | **0.358** | 0.511 |
| 4. DIP + pretrained EAST, 1280x1280 | 0.865 | 0.440 | 1.076 | 0.208 |

End-to-end CER also counts missed lines and false boxes. The proposed preset 3 has the lowest value, 0.246 below the baseline (95% interval 0.152 to 0.335, better on 34 of 50 forms), but 0.601 is still high: missed text adds 0.350, false boxes 0.173 and misread characters 0.078. It loses to EAST on precision, recall, F1 and mAP, has the lowest precision of the four presets, and reads a smaller share of its matched lines exactly than presets 1 and 2.

These numbers need `data/models/tessdata/eng.traineddata`. Without it Tesseract uses its bundled model and the CER changes.

### DIP ablation on degraded forms

Detection F1 of preset 3 on the same 50 forms. Each "without" row removes one step from the full chain.

| Preprocessing | Clean | Salt-pepper | Gaussian | Motion blur | Low light | Uneven light | Rotated 8° |
|---|---|---|---|---|---|---|---|
| None | 0.693 | 0.157 | **0.700** | 0.639 | 0.705 | 0.690 | 0.140 |
| Full DIP | 0.692 | **0.702** | 0.674 | 0.635 | 0.700 | 0.688 | 0.702 |
| Without deskew | 0.693 | **0.702** | 0.671 | 0.640 | **0.706** | 0.689 | 0.140 |
| Without adaptive restore | 0.692 | 0.158 | 0.690 | 0.635 | 0.700 | 0.688 | 0.702 |
| Without flat-field | 0.692 | **0.702** | 0.674 | 0.635 | 0.700 | 0.688 | 0.702 |
| Without CLAHE | 0.692 | 0.701 | 0.674 | 0.636 | 0.700 | 0.688 | **0.703** |
| Homomorphic instead of flat-field | **0.694** | 0.696 | 0.691 | 0.604 | 0.686 | **0.692** | 0.695 |
| Deskew + Wiener + CLAHE | 0.214 | 0.011 | 0.182 | **0.661** | 0.223 | 0.189 | 0.213 |

- Deskew and adaptive restore bring all of the gain, each on one condition. Adaptive restore costs F1 under Gaussian noise.
- Flat-field changes no score here, and CLAHE changes F1 by at most 0.001.
- Wiener helps only on motion blur, the condition it is set for, and breaks detection everywhere else.
- The resize step cannot be judged on this set: every form is 1000 px long, below its 1200 px limit.

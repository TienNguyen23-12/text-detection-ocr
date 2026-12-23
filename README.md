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
| 1. Sobel baseline | 0.751 | 0.608 | 0.672 | 0.487 | 0.885 |
| 2. DIP + Sobel | **0.753** | 0.607 | 0.672 | 0.489 | 0.885 |
| 3. DIP + Deep CNN (proposed) | 0.717 | **0.778** | **0.746** | **0.692** | **0.991** |
| 4. DIP + pretrained EAST, 1280x1280 | 0.727 | 0.740 | 0.734 | 0.617 | 0.868 |

Preset 3 beats the baseline: recall +0.170 (95% interval 0.128 to 0.213) and F1 +0.074 (0.042 to 0.107), at the cost of precision (-0.034, interval -0.061 to -0.009). Against EAST its recall is higher (+0.038, interval 0.007 to 0.069), but the F1 difference of 0.013 is not conclusive (-0.030 to 0.053), so the two are on a par in F1. All classical detectors use the same width-to-height limit of 60.

The proposal detector of preset 3 cuts blocks of touching lines apart with a 24x1 morphological opening. Together with the limit of 60 (40 before), this raised the F1 of preset 3 from 0.692 to 0.746 and lowered its end-to-end CER from 0.601 to 0.474. Both values were chosen on FUNSD training forms.

About three quarters of the boxes of presets 1 and 2 have confidence 1.0. Boxes with equal confidence count as one step in mAP, so the value does not depend on the image order, but it says little about how well these presets rank their boxes; compare presets by F1. The receipt is a web image that was also used to tune the preprocessing and the detector, so its score is an illustration, not evidence on unseen images.

DIP preprocessing helps preset 3 most on degraded forms: F1 rises from 0.228 to 0.747 with salt-and-pepper noise and from 0.159 to 0.755 at 8 degrees of rotation. It does not improve detection on clean forms.

The demo uses the same detector settings as this table for still images. Camera and video run EAST at 320x320 to stay responsive, so preset 4 misses more small text there.

### Reading accuracy, 50 FUNSD test forms

| Preset | End-to-end CER | CER, matched lines | WER, matched lines | Matched lines read exactly |
|---|---|---|---|---|
| 1. Sobel baseline | 0.814 | 0.119 | **0.343** | **0.559** |
| 2. DIP + Sobel | 0.833 | **0.117** | 0.347 | 0.552 |
| 3. DIP + Deep CNN (proposed) | **0.474** | 0.129 | 0.365 | 0.482 |
| 4. DIP + pretrained EAST, 1280x1280 | 0.865 | 0.440 | 1.076 | 0.208 |

End-to-end CER also counts missed lines and false boxes. The proposed preset 3 has the lowest value, 0.340 below the baseline (95% interval 0.230 to 0.449, better on 36 of 50 forms), but 0.474 is still high: missed text adds 0.180, false boxes 0.188 and misread characters 0.106. It has the lowest precision of the four presets, and it reads its matched lines slightly less accurately than presets 1 and 2; it also matches more lines (1,931 against 1,509 for the baseline), so the matched-line columns do not cover the same text.

These numbers need `data/models/tessdata/eng.traineddata`. Without it Tesseract uses its bundled model and the CER changes.

### DIP ablation on degraded forms

Detection F1 of preset 3 on the same 50 forms. Each "without" row removes one step from the full chain.

| Preprocessing | Clean | Salt-pepper | Gaussian | Motion blur | Low light | Uneven light | Rotated 8° |
|---|---|---|---|---|---|---|---|
| None | 0.747 | 0.228 | **0.749** | 0.708 | 0.759 | 0.746 | 0.159 |
| Full DIP | 0.746 | **0.747** | 0.737 | 0.705 | 0.756 | 0.738 | 0.755 |
| Without deskew | 0.748 | **0.747** | 0.731 | 0.709 | **0.760** | 0.745 | 0.160 |
| Without adaptive restore | 0.746 | 0.229 | 0.741 | 0.705 | 0.756 | 0.738 | 0.755 |
| Without flat-field | 0.746 | **0.747** | 0.737 | 0.705 | 0.756 | 0.738 | 0.755 |
| Without CLAHE | 0.746 | 0.745 | 0.736 | 0.705 | 0.755 | 0.739 | 0.755 |
| Homomorphic instead of flat-field | **0.757** | 0.735 | 0.743 | 0.659 | 0.754 | **0.748** | **0.756** |
| Deskew + Wiener + CLAHE | 0.246 | 0.015 | 0.212 | **0.728** | 0.255 | 0.219 | 0.240 |

- Deskew and adaptive restore bring all of the gain, each on one condition. Under Gaussian noise the full chain scores 0.012 lower than no preprocessing, which is not conclusive (95% interval -0.030 to 0.005).
- Flat-field changes no score here, and CLAHE changes F1 by at most 0.002.
- Wiener helps only on motion blur, the condition it is set for, and breaks detection everywhere else.
- The resize step does not act on these forms: they are 1000 px long, and it only shrinks images above 1200 px and enlarges images below 640 px. On crops of the same forms shrunk to half size (300 px long), enlarging raises F1 from 0.674 to 0.775 (95% interval of the gain 0.023 to 0.180). On small images whose letters keep their size or are larger, the change is not conclusive.

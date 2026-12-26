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
| `outputs/best_text_cnn.pth` | preset 3 | Kaggle training run, then fine-tuned locally (see Results); the latest finished Kaggle version has different weights that fail on motion blur |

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

Text detection measured on 2026-12-26 at IoU 0.5. Ground truth and predictions are both merged into text lines before matching, and predictions on illegible (`###`) regions are ignored.

| Preset | Precision, 50 FUNSD test forms | Recall | F1 | mAP | F1, 1 sample receipt |
|---|---|---|---|---|---|
| 1. Sobel baseline | 0.751 | 0.608 | 0.672 | 0.487 | 0.885 |
| 2. DIP + Sobel | 0.753 | 0.607 | 0.672 | 0.489 | 0.885 |
| 3. DIP + Deep CNN (proposed) | **0.851** | **0.782** | **0.815** | **0.718** | **0.981** |
| 4. DIP + pretrained EAST, 1280x1280 | 0.727 | 0.740 | 0.734 | 0.617 | 0.868 |

Preset 3 beats the baseline: precision +0.099 (95% interval 0.075 to 0.127), recall +0.174 (0.129 to 0.217) and F1 +0.143 (0.112 to 0.175). It also beats EAST: precision +0.123 (0.072 to 0.174), recall +0.042 (0.011 to 0.073) and F1 +0.081 (0.044 to 0.119). EAST is used as published, while the CNN was trained on the training split of the same form dataset. All classical detectors use the same width-to-height limit of 60.

Preset 3 uses the CNN weights of 2026-12-25: a Kaggle run that also learns from the detector's own proposals, then 4 epochs of fine-tuning on a CPU, half of each batch from degraded copies of training forms. `train_text_cnn.py` does not reproduce this file; the script and its data are in `outputs/text_cnn_finetune/`, which is not in Git. With the previous weights and the same code, preset 3 had F1 0.748 and end-to-end CER 0.462. The 50 test forms were also used to compare training rounds, so the gain may be slightly optimistic.

The proposal detector of preset 3 cuts blocks of touching lines apart with a 24x1 morphological opening. Together with the limit of 60 (40 before), this raised the F1 of preset 3 from 0.692 to 0.746 and lowered its end-to-end CER from 0.601 to 0.474, measured on 2026-12-23 with the previous CNN weights. Both values were chosen on FUNSD training forms.

About three quarters of the boxes of presets 1 and 2 have confidence 1.0. Boxes with equal confidence count as one step in mAP, so the value does not depend on the image order, but it says little about how well these presets rank their boxes; compare presets by F1. The receipt is a web image that was also used to tune the preprocessing and the detector, so its score is an illustration, not evidence on unseen images.

DIP preprocessing helps preset 3 on two kinds of degraded forms: F1 rises from 0.288 to 0.799 with salt-and-pepper noise and from 0.175 to 0.812 at 8 degrees of rotation. On clean forms the change is not conclusive (+0.005, interval -0.001 to 0.012).

The demo uses the same detector settings as this table for still images. Camera and video run EAST at 320x320 to stay responsive, so preset 4 misses more small text there.

### Reading accuracy, 50 FUNSD test forms

| Preset | End-to-end CER | CER, matched lines | WER, matched lines | Matched lines read exactly |
|---|---|---|---|---|
| 1. Sobel baseline | 0.814 | 0.119 | **0.343** | **0.559** |
| 2. DIP + Sobel | 0.833 | **0.117** | 0.347 | 0.552 |
| 3. DIP + Deep CNN (proposed) | **0.416** | 0.128 | 0.363 | 0.482 |
| 4. DIP + pretrained EAST, 1280x1280 | 0.865 | 0.440 | 1.076 | 0.208 |

End-to-end CER also counts missed lines and false boxes. The proposed preset 3 has the lowest value, 0.398 below the baseline (95% interval 0.277 to 0.516, better on 41 of 50 forms), but 0.416 is still high: missed text adds 0.169, false boxes 0.140 and misread characters 0.107. It reads its matched lines slightly less accurately than presets 1 and 2; it also matches more lines (1,940 against 1,509 for the baseline), so the matched-line columns do not cover the same text.

These numbers need `data/models/tessdata/eng.traineddata`. Without it Tesseract uses its bundled model and the CER changes.

### DIP ablation on degraded forms

Detection F1 of preset 3 on the same 50 forms. Each "without" row removes one step from the full chain.

| Preprocessing | Clean | Salt-pepper | Gaussian | Motion blur | Low light | Uneven light | Rotated 8° |
|---|---|---|---|---|---|---|---|
| None | 0.810 | 0.288 | 0.812 | 0.785 | 0.836 | **0.822** | 0.175 |
| Full DIP | 0.815 | **0.799** | 0.810 | 0.782 | **0.838** | 0.817 | 0.812 |
| Without deskew | 0.811 | **0.799** | 0.809 | 0.784 | 0.836 | 0.821 | 0.175 |
| Without adaptive restore | 0.815 | 0.288 | 0.811 | 0.782 | **0.838** | 0.817 | 0.812 |
| Without flat-field | 0.815 | **0.799** | 0.810 | 0.782 | **0.838** | 0.817 | 0.812 |
| Without CLAHE | 0.813 | 0.797 | 0.808 | 0.783 | **0.838** | 0.818 | 0.812 |
| Homomorphic instead of flat-field | **0.829** | 0.783 | **0.833** | 0.738 | 0.829 | **0.822** | **0.820** |
| Deskew + Wiener + CLAHE | 0.272 | 0.026 | 0.265 | **0.789** | 0.291 | 0.255 | 0.260 |

- Deskew and adaptive restore bring all of the gain, each on one condition. Adaptive restore uses a 3x3 median filter for salt-and-pepper noise and a mild 3x3 Gaussian filter (sigma 0.5) for Gaussian noise. Under Gaussian noise the full chain is on a par with no preprocessing (-0.002, 95% interval -0.012 to 0.009); with the median filter for both kinds of noise it scored 0.784.
- Flat-field changes no score here, and CLAHE changes F1 by at most 0.002.
- Homomorphic filtering in place of flat-field scores 0.014 higher on clean forms (0.002 to 0.027) and 0.023 higher under Gaussian noise (0.013 to 0.035), but 0.044 lower with motion blur (0.018 to 0.077) and 0.016 lower with salt-and-pepper noise (0.004 to 0.028).
- Wiener breaks detection on every condition except motion blur, the one it is set for. There it scores 0.008 above the full chain, which is not conclusive (-0.028 to 0.037).
- The resize step does not act on these forms: they are 1000 px long, and it only shrinks images above 1200 px and enlarges images below 640 px. On crops of the same forms shrunk to half size (300 px long), enlarging raises F1 from 0.659 to 0.851 (95% interval of the gain 0.126 to 0.265). On small images whose letters keep their size or are larger, the change is not conclusive.

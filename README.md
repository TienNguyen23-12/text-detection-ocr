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
python -m src.evaluation.benchmark
python -m src.evaluation.ablation
python -m src.pipeline.train_text_cnn
```

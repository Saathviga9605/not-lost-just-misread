#!/usr/bin/env bash
# Full reproducible pipeline. Run from the repository root (D:/GENZ).
set -euo pipefail
export PYTHONIOENCODING=utf-8 HF_HUB_DISABLE_SYMLINKS_WARNING=1
mkdir -p data/logs
python -P scripts/00_extract_dynasent.py     2>&1 | tee data/logs/00_extract_dynasent.log
python -P scripts/01_download_amazon.py      2>&1 | tee data/logs/01_download_amazon.log
python -P scripts/02_dynasent.py             2>&1 | tee data/logs/02_dynasent.log
python -P scripts/03_amazon_candidates.py    2>&1 | tee data/logs/03_amazon_candidates.log
python -P scripts/04_annotate_amazon.py      2>&1 | tee data/logs/04_annotate_amazon.log   # ~70 min on CPU; resumable
python -P scripts/05_amazon_select.py        2>&1 | tee data/logs/05_amazon_select.log
python -P scripts/06_finalize.py             2>&1 | tee data/logs/06_finalize.log
python -P scripts/07_final_audit.py         2>&1 | tee data/logs/07_final_audit.log

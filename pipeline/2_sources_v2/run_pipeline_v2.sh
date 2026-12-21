#!/usr/bin/env bash
# Version 2 pipeline. Run from the repository root. Never writes to V1 locations.
# Prerequisite: V1 extraction (scripts/00_extract_dynasent.py) has produced data/raw/dynasent/.
set -euo pipefail
export PYTHONIOENCODING=utf-8 HF_HUB_DISABLE_SYMLINKS_WARNING=1
L=data/logs/v2; mkdir -p $L
[ -f data/configs/v2/v1_snapshot_sha256.json ] || python -P scripts/v2/snapshot_v1.py
python -P scripts/v2/10_download_amazon_v2.py 2>&1 | tee $L/10_download_amazon_v2.log   # resumable, ~192 MB
python -P scripts/v2/11_candidates_v2.py      2>&1 | tee $L/11_candidates_v2.log
python -P scripts/v2/12_annotate_v2.py && python -P scripts/v2/12b_select_C_subset.py && python -P scripts/v2/12_annotate_v2.py        2>&1 | tee $L/12_annotate_v2.log         # ~2 h on CPU, resumable
python -P scripts/v2/13_build_v2.py           2>&1 | tee $L/13_build_v2.log
python -P scripts/v2/15_reports_v2.py         2>&1 | tee $L/15_reports_v2.log
python -P scripts/v2/14_tests_v2.py           2>&1 | tee $L/14_tests_v2.log

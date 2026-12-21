#!/usr/bin/env bash
# Final release. Requires V2 outputs (bash scripts/v2/run_pipeline_v2.sh). Review decisions are read from data/configs/final/.
set -e; export PYTHONIOENCODING=utf-8
mkdir -p data/processed/final data/reports/final data/logs/final
[ -f data/configs/final/v1_v2_snapshot_sha256.json ] || python -P scripts/final/00_snapshot.py
python -P scripts/final/01_build_final.py    2>&1 | tee data/logs/final/01_build_final.log
python -P scripts/final/02_validate_final.py 2>&1 | tee data/logs/final/02_validate_final.log

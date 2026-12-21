#!/usr/bin/env bash
# Transformation-ready release (requires V2 + final outputs). Annotation in 05 is cached after the first run (~25 min CPU).
set -e; export PYTHONIOENCODING=utf-8 HF_HUB_DISABLE_SYMLINKS_WARNING=1
mkdir -p data/logs/final_transform
python -P scripts/final/05_neutral_extension.py      2>&1 | tee data/logs/final_transform/05_neutral_extension.log
python -P scripts/final/06_build_transform_ready.py  2>&1 | tee data/logs/final_transform/06_build.log
python -P scripts/final/07_validate_transform_ready.py 2>&1 | tee data/logs/final_transform/07_validate.log

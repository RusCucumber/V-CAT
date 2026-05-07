#!/usr/bin/env bash
set -euo pipefail

DATA_PATH="data/processed/llm_training/eval_input.csv"
GT_PATH="data/processed/llm_training/eval_gt.csv"

echo "=========================================="
echo " evaluate_llm_error_corrector_expert"
echo "=========================================="
nohup uv run python -u scripts/evaluate_llm_modules/evaluate_llm_error_corrector_expert.py \
    --data-path "$DATA_PATH" \
    --ground-truth-path "$GT_PATH" \
    --batch-size 10 \
     > evaluate_error_corrector_expert.log 2>&1 &

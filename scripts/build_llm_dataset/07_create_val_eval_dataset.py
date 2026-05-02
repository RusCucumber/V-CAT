"""Step 7: Generate val/eval datasets for LLM prompt engineering.

Splits all 1,267 rows of balanced_sample_manual.csv into val and eval sets such that:
- All 128 verbs are represented in both sets
- The is_correct=0/1 ratio in val and eval reflects the overall dataset ratio (~30.5/69.5%)

Strategy: stratified split by verb (test_size=0.5). All verbs have ≥6 rows so sklearn's
minimum-stratum-size requirement is satisfied. Splitting half of each verb's rows to each
set naturally preserves the per-verb (and therefore global) is_correct distribution.
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

REPO_ROOT = Path(__file__).parent.parent.parent
_LLM = REPO_ROOT / "data" / "processed" / "llm_training"

MANUAL_FILE = _LLM / "balanced_sample_manual.csv"
INPUT_FILE = _LLM / "input_sample.csv"

RANDOM_SEED = 42

_GT_COLS = [
    "verb", "construction", "tokens", "token_ids",
    "sentence", "sentence_tokens", "sentence_token_ids",
    "txt_file", "is_correct", "is_fixed",
]
_INPUT_COLS = [
    "verb", "construction", "tokens", "token_ids",
    "sentence", "sentence_tokens", "sentence_token_ids",
    "txt_file",
]


def main() -> None:
    manual_df = pd.read_csv(MANUAL_FILE)
    input_df = pd.read_csv(INPUT_FILE)

    print(f"Loaded manual:  {len(manual_df)} rows, {manual_df['verb'].nunique()} verbs")
    print(f"Loaded input:   {len(input_df)} rows")
    overall_ratio = manual_df["is_correct"].value_counts(normalize=True).sort_index()
    print(f"Overall is_correct ratio:\n{overall_ratio.to_string()}\n")

    val_pool, eval_pool = train_test_split(
        manual_df,
        test_size=0.5,
        stratify=manual_df["verb"],
        random_state=RANDOM_SEED,
    )

    splits = {"val": val_pool, "eval": eval_pool}
    for name, split_df in splits.items():
        row_indices = split_df["_row_idx"].tolist()
        input_rows = input_df.iloc[row_indices].reset_index(drop=True)

        gt_df = split_df[_GT_COLS].reset_index(drop=True)
        inp_df = input_rows[_INPUT_COLS]

        gt_path = _LLM / f"{name}_gt.csv"
        inp_path = _LLM / f"{name}_input.csv"
        gt_df.to_csv(gt_path, index=False)
        inp_df.to_csv(inp_path, index=False)

        ratio = gt_df["is_correct"].value_counts(normalize=True).sort_index()
        print(f"{name}: {len(gt_df)} rows | verbs: {gt_df['verb'].nunique()}")
        print(f"  is_correct ratio: {ratio.to_dict()}")
        print(f"  saved to {gt_path.name}, {inp_path.name}")

    print("\nVerb coverage: both sets have all verbs?",
          val_pool["verb"].nunique() == manual_df["verb"].nunique() and
          eval_pool["verb"].nunique() == manual_df["verb"].nunique())
    assert len(val_pool) + len(eval_pool) == len(manual_df), "Row count mismatch"
    print(f"Total rows: val ({len(val_pool)}) + eval ({len(eval_pool)}) = {len(manual_df)} ✓")


if __name__ == "__main__":
    main()

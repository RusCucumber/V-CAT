"""Step 5: Generate input dataset for LLM prompt engineering.

Joins balanced_sample.csv with sampled_token_table.csv on stable columns to
retrieve the pre-annotation originals. Output rows correspond 1:1 with
balanced_sample.csv but contain the original (possibly incorrect)
construction/tokens/token_ids.
"""

from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).parent.parent.parent
_LLM_TRAINING = REPO_ROOT / "data" / "processed" / "llm_training"
INPUT_FILE = _LLM_TRAINING / "sampled_token_table.csv"
BALANCED_FILE = _LLM_TRAINING / "balanced_sample.csv"
OUTPUT_FILE = _LLM_TRAINING / "input_sample.csv"

_JOIN_KEYS = ["verb", "txt_file", "sentence_token_ids"]

_OUTPUT_COLS = [
    "verb",
    "construction",
    "tokens",
    "token_ids",
    "sentence",
    "sentence_tokens",
    "sentence_token_ids",
    "txt_file",
    "note",
]


def main() -> None:
    orig_df = pd.read_csv(INPUT_FILE)
    balanced_df = pd.read_csv(BALANCED_FILE)
    print(f"Loaded sampled_token_table: {len(orig_df)} rows")
    print(f"Loaded balanced_sample:     {len(balanced_df)} rows")

    # Join on stable columns (never changed by LLM annotation) to get original
    # construction/tokens/token_ids for each row in balanced_sample.csv.
    # orig_df has 5 duplicate (verb, txt_file, sentence_token_ids) groups, but none
    # of them appear in balanced_sample.csv, so the merge produces a unique result.
    expected_rows = len(balanced_df)
    merged = balanced_df[_JOIN_KEYS + ["note"]].merge(
        orig_df[[c for c in _OUTPUT_COLS if c != "note"]],
        on=_JOIN_KEYS,
        how="left",
    )

    unmatched = merged["construction"].isna().sum()
    if unmatched != 0:
        raise ValueError(f"{unmatched} rows could not be matched to sampled_token_table.csv")
    if len(merged) != expected_rows:
        raise ValueError(
            f"Duplicate matches: expected {expected_rows} rows, got {len(merged)}. "
            "A balanced row hit a duplicate (verb, txt_file, sentence_token_ids) group in orig."
        )

    merged[_OUTPUT_COLS].to_csv(OUTPUT_FILE, index=False)

    print(f"\nSaved {len(merged)} rows to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()

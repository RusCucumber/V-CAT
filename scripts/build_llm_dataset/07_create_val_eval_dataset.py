"""Step 7: Generate val/eval datasets for LLM prompt engineering.

Splits balanced_sample_manual.csv into val and eval sets such that:
- is_correct=0 and is_correct=1 are exactly 1:1 within each set
- Verb distribution is nearly identical between val and eval
- Val and eval are approximately equal in size

Algorithm:
  For each verb, take k = min(n_correct, n_incorrect) rows per class (balanced pool).
  Then split per-verb by alternating which split gets the extra row for odd-k verbs:
    - even k:        k/2 to val, k/2 to eval (exact 50/50)
    - odd k (alt A): floor(k/2) to val, ceil(k/2) to eval
    - odd k (alt B): ceil(k/2) to val, floor(k/2) to eval  ← alternates with A
  The same k_val is applied to class-0 and class-1 for each verb, which guarantees
  that val (and eval) always contain equal counts of is_correct=0 and is_correct=1.

Verbs with zero examples of either class (attempt, persuade) contribute no rows.
For verbs with k=1, the alternating rule means each appears in only one of val/eval.
"""

from pathlib import Path

import pandas as pd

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


def _build_balanced_pool(manual_df: pd.DataFrame) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    skipped: list[str] = []

    for verb, group in manual_df.groupby("verb"):
        correct = group[group["is_correct"] == 1]
        incorrect = group[group["is_correct"] == 0]
        k = min(len(correct), len(incorrect))
        if k == 0:
            skipped.append(str(verb))
            continue
        sampled_correct = correct.sample(k, random_state=RANDOM_SEED)
        sampled_incorrect = incorrect.sample(k, random_state=RANDOM_SEED)
        parts.extend([sampled_correct, sampled_incorrect])

    if skipped:
        print(f"Skipped verbs (no examples of one class): {skipped}")

    return pd.concat(parts, ignore_index=True)


def _split_pool(pool: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split pool into val/eval with exact 1:1 is_correct balance in each split.

    For each verb, the same k_val is used for both is_correct classes, ensuring
    val and eval each have equal class-0 and class-1 counts.
    Odd-k verbs alternate which split receives the extra row to keep sizes equal.
    """
    val_parts: list[pd.DataFrame] = []
    eval_parts: list[pd.DataFrame] = []
    odd_k_counter = 0

    for _, verb_group in pool.groupby("verb"):
        class0 = verb_group[verb_group["is_correct"] == 0].sample(frac=1, random_state=RANDOM_SEED)
        class1 = verb_group[verb_group["is_correct"] == 1].sample(frac=1, random_state=RANDOM_SEED)
        k = len(class0)  # equal to len(class1) by pool construction

        if k % 2 == 0:
            k_val = k // 2
        else:
            # Alternate: even counter → val gets floor (eval gets more), odd → val gets ceil
            k_val = k // 2 if odd_k_counter % 2 == 0 else (k + 1) // 2
            odd_k_counter += 1

        for cls in (class0, class1):
            val_parts.append(cls.iloc[:k_val])
            eval_parts.append(cls.iloc[k_val:])

    return (
        pd.concat(val_parts, ignore_index=True),
        pd.concat(eval_parts, ignore_index=True),
    )


def main() -> None:
    manual_df = pd.read_csv(MANUAL_FILE)
    input_df = pd.read_csv(INPUT_FILE)

    print(f"Loaded manual:  {len(manual_df)} rows, {manual_df['verb'].nunique()} verbs")
    print(f"Loaded input:   {len(input_df)} rows")
    print(f"is_correct dist:\n{manual_df['is_correct'].value_counts().sort_index().to_string()}\n")

    pool = _build_balanced_pool(manual_df)
    print(f"Balanced pool:  {len(pool)} rows (is_correct dist: {pool['is_correct'].value_counts().to_dict()})")

    val_pool, eval_pool = _split_pool(pool)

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

        is_correct_dist = gt_df["is_correct"].value_counts().sort_index().to_dict()
        print(f"\n{name}: {len(gt_df)} rows | is_correct={is_correct_dist}")
        print(f"  verbs: {gt_df['verb'].nunique()} | saved to {gt_path.name}, {inp_path.name}")

    print("\nVerb distribution comparison (val vs eval rows per verb):")
    val_verbs = splits["val"]["verb"].value_counts().rename("val")
    eval_verbs = splits["eval"]["verb"].value_counts().rename("eval")
    comparison = pd.concat([val_verbs, eval_verbs], axis=1).fillna(0).astype(int)
    comparison["diff"] = (comparison["val"] - comparison["eval"]).abs()
    print(comparison.sort_values("diff", ascending=False).head(20).to_string())
    print(f"\nMax per-verb |val-eval| difference: {comparison['diff'].max()}")

    # Sanity checks
    assert val_pool["is_correct"].value_counts()[0] == val_pool["is_correct"].value_counts()[1], \
        "val is_correct not 1:1"
    assert eval_pool["is_correct"].value_counts()[0] == eval_pool["is_correct"].value_counts()[1], \
        "eval is_correct not 1:1"
    print("\nSanity checks passed: both splits have exact 1:1 is_correct ratio.")


if __name__ == "__main__":
    main()

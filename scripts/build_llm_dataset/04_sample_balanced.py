"""Step 4: Stratified sampling — 5 correct + 5 incorrect per verb."""
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).parent.parent.parent
INPUT_FILE = REPO_ROOT / "data" / "processed" / "llm_training" / "llm_annotated.csv"
OUTPUT_FILE = REPO_ROOT / "data" / "processed" / "llm_training" / "balanced_sample.csv"
L_PER_CLASS = 5
RANDOM_SEED = 42


def main() -> None:
    df = pd.read_csv(INPUT_FILE)
    print(f"Loaded {len(df)} rows, {df['verb'].nunique()} verbs")
    print(f"is_correct distribution:\n{df['is_correct'].value_counts().to_string()}\n")

    rows: list[pd.DataFrame] = []
    warnings: list[str] = []

    for verb, group in df.groupby("verb"):
        correct = group[group["is_correct"] == 1]
        incorrect = group[group["is_correct"] == 0]

        n_correct = min(L_PER_CLASS, len(correct))
        n_incorrect = min(L_PER_CLASS, len(incorrect))

        sampled_correct = correct.sample(n_correct, random_state=RANDOM_SEED).copy()
        sampled_incorrect = incorrect.sample(n_incorrect, random_state=RANDOM_SEED).copy()

        sampled_correct["note"] = ""
        sampled_incorrect["note"] = ""

        if n_correct < L_PER_CLASS:
            msg = f"{verb}: only {n_correct}/{L_PER_CLASS} correct samples"
            sampled_correct["note"] = f"insufficient_correct ({n_correct}/{L_PER_CLASS})"
            warnings.append(msg)
        if n_incorrect < L_PER_CLASS:
            msg = f"{verb}: only {n_incorrect}/{L_PER_CLASS} incorrect samples"
            sampled_incorrect["note"] = f"insufficient_incorrect ({n_incorrect}/{L_PER_CLASS})"
            warnings.append(msg)

        rows.extend([sampled_correct, sampled_incorrect])

    result = pd.concat(rows, ignore_index=True)
    result.to_csv(OUTPUT_FILE, index=False)

    print(f"Saved {len(result)} rows to {OUTPUT_FILE}")
    target = df["verb"].nunique() * L_PER_CLASS * 2
    print(f"Target: {df['verb'].nunique()} verbs × {L_PER_CLASS * 2} = {target} "
          f"(actual: {len(result)})")

    if warnings:
        print(f"\nWarnings ({len(warnings)}):")
        for w in warnings:
            print(f"  {w}")


if __name__ == "__main__":
    main()

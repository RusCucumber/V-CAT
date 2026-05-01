"""Step 2: Random sample k rows per verb from the full token table."""

from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).parent.parent.parent
INPUT_FILE = REPO_ROOT / "data" / "processed" / "llm_training" / "full_token_table.csv"
OUTPUT_FILE = REPO_ROOT / "data" / "processed" / "llm_training" / "sampled_token_table.csv"
K = 30
RANDOM_SEED = 42


def main() -> None:
    df = pd.read_csv(INPUT_FILE)
    print(f"Loaded {len(df)} rows, {df['verb'].nunique()} verbs")

    sampled = (
        df.groupby("verb", group_keys=True)
        .apply(lambda g: g.sample(min(K, len(g)), random_state=RANDOM_SEED), include_groups=False)
        .reset_index("verb")
        .reset_index(drop=True)
    )

    counts = df.groupby("verb").size()
    few_verbs = counts[counts < K]
    if len(few_verbs) > 0:
        print(f"\nWarning: {len(few_verbs)} verbs have fewer than {K} samples:")
        for verb, count in few_verbs.sort_values().items():
            print(f"  {verb}: {count}")

    sampled.to_csv(OUTPUT_FILE, index=False)
    print(f"\nSaved {len(sampled)} rows to {OUTPUT_FILE}")
    print(f"Expected max: {df['verb'].nunique()} verbs × {K} = {df['verb'].nunique() * K}")


if __name__ == "__main__":
    main()

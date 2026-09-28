"""Build a sub-sample of the manually-annotated data for inter-rater reliability checks.

Selects exactly one row per verb from a manually-annotated CSV, favouring
constructions that have been picked less often so far, and writes the result
in the input format expected by ``01_annotate.py``.
"""

import argparse
import random
from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS: tuple[str, ...] = (
    "verb",
    "construction",
    "tokens",
    "token_ids",
    "sentence",
    "sentence_tokens",
    "sentence_token_ids",
    "txt_file",
)

OUTPUT_COLUMNS: tuple[str, ...] = (
    "source_row_idx",
    "verb",
    "construction",
    "tokens",
    "token_ids",
    "sentence",
    "sentence_tokens",
    "sentence_token_ids",
    "txt_file",
    "note",
)


def validate_input_columns(df: pd.DataFrame) -> None:
    """Raise ValueError if any required column is missing from `df`."""
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")


def select_reliability_sample(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Pick exactly one row per verb, spreading the selection over constructions.

    Verbs are processed in order of ascending distinct-construction count (ties
    broken alphabetically by verb name). For each verb, the candidate row whose
    construction has been selected the fewest times so far is chosen; ties are
    broken with a seeded `random.Random` instance so the whole run is
    reproducible without touching the global `random` module.
    """
    rng = random.Random(seed)

    verb_to_indices: dict[str, list] = {}
    for idx, verb in zip(df.index, df["verb"]):
        verb_to_indices.setdefault(verb, []).append(idx)

    verb_construction_count = {
        verb: df.loc[indices, "construction"].nunique() for verb, indices in verb_to_indices.items()
    }
    verbs_in_order = sorted(verb_to_indices, key=lambda verb: (verb_construction_count[verb], verb))

    construction_global_count: dict[str, int] = {}
    selected_indices: set = set()

    for verb in verbs_in_order:
        indices = verb_to_indices[verb]
        constructions = df.loc[indices, "construction"]

        min_count = min(construction_global_count.get(construction, 0) for construction in constructions)
        candidates = [
            idx
            for idx, construction in zip(indices, constructions)
            if construction_global_count.get(construction, 0) == min_count
        ]
        chosen = rng.choice(candidates)
        selected_indices.add(chosen)

        chosen_construction = df.loc[chosen, "construction"]
        construction_global_count[chosen_construction] = construction_global_count.get(chosen_construction, 0) + 1

    ordered_indices = [idx for idx in df.index if idx in selected_indices]
    return df.loc[ordered_indices]


def build_output_frame(sample_df: pd.DataFrame) -> pd.DataFrame:
    """Reshape a selected sample into the annotator's expected input format."""
    output_df = sample_df[list(REQUIRED_COLUMNS)].copy()
    output_df.insert(0, "source_row_idx", sample_df.index)
    output_df["note"] = ""
    return output_df[list(OUTPUT_COLUMNS)]


def summarize_selection(sample_df: pd.DataFrame, source_df: pd.DataFrame) -> str:
    """Build a human-readable summary of the selection for stdout."""
    n_selected = len(sample_df)
    n_input = len(source_df)
    pct = (n_selected / n_input * 100) if n_input else 0.0

    n_verbs = sample_df["verb"].nunique()
    covered_constructions = sample_df["construction"].nunique()
    total_constructions = source_df["construction"].nunique()

    construction_counts = sample_df["construction"].value_counts()
    min_count = int(construction_counts.min()) if not construction_counts.empty else 0
    max_count = int(construction_counts.max()) if not construction_counts.empty else 0

    return (
        f"Selected {n_selected} / {n_input} rows ({pct:.1f}%)\n"
        f"Verbs: {n_verbs}\n"
        f"Constructions covered: {covered_constructions} / {total_constructions}\n"
        f"Occurrences per construction: min={min_count}, max={max_count}"
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build a sub-sample for inter-rater reliability annotation.")
    parser.add_argument("input_csv", type=Path, help="Path to the annotated input CSV.")
    parser.add_argument("-o", "--output", type=Path, required=True, help="Path to write the output CSV.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for tie-breaking (default: 42).")
    args = parser.parse_args(argv)

    df = pd.read_csv(args.input_csv)
    validate_input_columns(df)

    sample_df = select_reliability_sample(df, args.seed)
    output_df = build_output_frame(sample_df)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    output_df.to_csv(args.output, index=False)

    print(summarize_selection(sample_df, df))


if __name__ == "__main__":
    main()

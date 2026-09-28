"""Evaluate inter-rater reliability of manual verb-construction annotations.

Compares the primary rater's ``construction`` labels (``manual_annotation.csv``)
against a second rater's labels on the reliability sub-sample
(``manual_annotation(murao).csv``), matched via ``source_row_idx`` in
``input_sample_reliability.csv``.
"""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, precision_recall_fscore_support

SCRIPT_DIR = Path(__file__).parent

GOLD_REQUIRED_COLUMNS: tuple[str, ...] = ("_row_idx", "verb", "construction")
RATER_REQUIRED_COLUMNS: tuple[str, ...] = ("_row_idx", "verb", "construction")
MAPPING_REQUIRED_COLUMNS: tuple[str, ...] = ("source_row_idx", "verb")

MISMATCH_COLUMNS: tuple[str, ...] = (
    "source_row_idx",
    "verb",
    "sentence",
    "gold_construction",
    "rater_construction",
)


def validate_columns(df: pd.DataFrame, required: tuple[str, ...], name: str) -> None:
    """Raise ValueError if any column in `required` is missing from `df`."""
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"{name}: missing required columns: {', '.join(missing)}")


def align_ratings(mapping_df: pd.DataFrame, gold_df: pd.DataFrame, rater_df: pd.DataFrame) -> pd.DataFrame:
    """Pair each reliability-sample row with the matching gold and rater annotations.

    `mapping_df` rows correspond positionally to `rater_df` rows (both built from
    the same reliability sub-sample), while `source_row_idx` locates the matching
    row in `gold_df` via its `_row_idx`. A `verb` mismatch between the paired rows
    indicates a row-alignment bug rather than an annotation disagreement, so it is
    raised as an error instead of being scored.
    """
    if len(mapping_df) != len(rater_df):
        raise ValueError(f"Row count mismatch: mapping has {len(mapping_df)} rows, rater has {len(rater_df)} rows")

    gold_by_row_idx = {row["_row_idx"]: row for _, row in gold_df.iterrows()}

    records = []
    for (_, mapping_row), (_, rater_row) in zip(mapping_df.iterrows(), rater_df.iterrows()):
        source_row_idx = mapping_row["source_row_idx"]
        if source_row_idx not in gold_by_row_idx:
            raise ValueError(f"source_row_idx {source_row_idx} not found in gold annotations")
        gold_row = gold_by_row_idx[source_row_idx]

        if mapping_row["verb"] != gold_row["verb"] or mapping_row["verb"] != rater_row["verb"]:
            raise ValueError(
                f"Verb mismatch at source_row_idx {source_row_idx}: "
                f"mapping={mapping_row['verb']!r}, gold={gold_row['verb']!r}, rater={rater_row['verb']!r}"
            )

        records.append(
            {
                "source_row_idx": source_row_idx,
                "verb": mapping_row["verb"],
                "sentence": mapping_row["sentence"],
                "gold_construction": gold_row["construction"],
                "rater_construction": rater_row["construction"],
            }
        )

    return pd.DataFrame.from_records(records, columns=MISMATCH_COLUMNS)


def compute_metrics(aligned_df: pd.DataFrame) -> dict[str, float]:
    """Compute accuracy, weighted precision/recall/F1, and Cohen's kappa."""
    y_true = aligned_df["gold_construction"].tolist()
    y_pred = aligned_df["rater_construction"].tolist()
    labels = sorted(set(y_true) | set(y_pred))

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )

    return {
        "n_samples": len(aligned_df),
        "n_labels": len(labels),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "cohen_kappa": cohen_kappa_score(y_true, y_pred, labels=labels),
    }


def summarize_metrics(metrics: dict[str, float]) -> str:
    """Build a human-readable summary of the reliability metrics for stdout."""
    return (
        f"Samples: {metrics['n_samples']} (labels: {metrics['n_labels']})\n"
        f"Accuracy: {metrics['accuracy']:.4f}\n"
        f"Weighted precision: {metrics['precision']:.4f}\n"
        f"Weighted recall: {metrics['recall']:.4f}\n"
        f"Weighted F1: {metrics['f1']:.4f}\n"
        f"Cohen's kappa: {metrics['cohen_kappa']:.4f}"
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate inter-rater reliability of manual verb-construction annotations."
    )
    parser.add_argument(
        "--gold",
        type=Path,
        default=SCRIPT_DIR / "manual_annotation.csv",
        help="Path to the primary rater's annotated CSV (default: manual_annotation.csv next to this script).",
    )
    parser.add_argument(
        "--rater",
        type=Path,
        default=SCRIPT_DIR / "manual_annotation(murao).csv",
        help="Path to the second rater's annotated CSV (default: manual_annotation(murao).csv next to this script).",
    )
    parser.add_argument(
        "--mapping",
        type=Path,
        default=SCRIPT_DIR / "input_sample_reliability.csv",
        help="Path to the reliability sub-sample CSV with source_row_idx "
        "(default: input_sample_reliability.csv next to this script).",
    )
    parser.add_argument(
        "--mismatch-output",
        type=Path,
        default=SCRIPT_DIR / "reliability_mismatches.csv",
        help="Path to write the mismatch detail CSV (default: reliability_mismatches.csv next to this script).",
    )
    args = parser.parse_args(argv)

    gold_df = pd.read_csv(args.gold)
    rater_df = pd.read_csv(args.rater)
    mapping_df = pd.read_csv(args.mapping)

    validate_columns(gold_df, GOLD_REQUIRED_COLUMNS, "gold")
    validate_columns(rater_df, RATER_REQUIRED_COLUMNS, "rater")
    validate_columns(mapping_df, MAPPING_REQUIRED_COLUMNS, "mapping")

    aligned_df = align_ratings(mapping_df, gold_df, rater_df)
    metrics = compute_metrics(aligned_df)
    print(summarize_metrics(metrics))

    mismatch_df = aligned_df[aligned_df["gold_construction"] != aligned_df["rater_construction"]]
    args.mismatch_output.parent.mkdir(parents=True, exist_ok=True)
    mismatch_df.to_csv(args.mismatch_output, index=False)
    print(f"\nMismatches: {len(mismatch_df)} / {len(aligned_df)} written to {args.mismatch_output}")


if __name__ == "__main__":
    main()

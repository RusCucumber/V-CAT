"""Prepare val/eval splits paired with the ground truth (GT).

Reads the existing val/eval input CSVs, the full ``input_sample`` and the
September GT (``manual_annotation.csv``), aligns each split's rows with the
GT via ``vsf_freq_counter.evaluation.ground_truth_aligner.align``, and writes:

- ``{split}_input.csv``: the split's original input columns, values and row
  order unchanged.
- ``{split}_gt.csv``: ``_row_idx`` and ``gt_construction`` in the same row
  order as the split input.

Both splits are aligned before anything is written: if alignment fails for
either split, no files (for either split) are written.
"""

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from vsf_freq_counter.evaluation.ground_truth_aligner import align

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).parent.parent.parent
LLM_TRAINING_DIR = REPO_ROOT / "data" / "processed" / "llm_training"

DEFAULT_VAL_INPUT_FILE = LLM_TRAINING_DIR / "val_input.csv"
DEFAULT_EVAL_INPUT_FILE = LLM_TRAINING_DIR / "eval_input.csv"
DEFAULT_INPUT_SAMPLE_FILE = LLM_TRAINING_DIR / "input_sample.csv"
DEFAULT_GROUND_TRUTH_FILE = LLM_TRAINING_DIR / "manual_annotation.csv"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "processed" / "compare_cleaning_methods" / "splits"

#: split_input が GT 対応付け後に保持する GT 用の列（出力順もこの順）。
GT_OUTPUT_COLUMNS = ["_row_idx", "gt_construction"]

SPLIT_NAMES = ("val", "eval")


def _read_value_preserving_csv(path: Path) -> pd.DataFrame:
    """Read a CSV without letting pandas coerce/round-trip values.

    Every column is read as ``str`` and missing-value sniffing is disabled
    (``keep_default_na=False``), so writing the frame back out reproduces the
    original file's values exactly (e.g. numeric-looking verbs or ``token_ids``
    strings are not reinterpreted, and blank cells are not turned into NaN).
    """
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _read_ground_truth_csv(path: Path) -> pd.DataFrame:
    """Read the GT CSV, restoring ``_row_idx`` to ``int`` for alignment.

    ``align`` matches ``ground_truth["_row_idx"]`` against integer row
    positions derived from ``input_sample``, so ``_row_idx`` must be ``int``
    (not the ``str`` dtype used for value-preserving reads) for the lookup to
    succeed. Other columns are read as ``str`` for the same reason as
    ``_read_value_preserving_csv``.
    """
    df = _read_value_preserving_csv(path)
    if "_row_idx" in df.columns:
        df["_row_idx"] = df["_row_idx"].astype(int)
    return df


def _validate_files_exist(paths: dict[str, Path]) -> None:
    """Raise FileNotFoundError naming every missing file among `paths`."""
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Required input file(s) not found: {', '.join(missing)}")


def prepare_splits(
    split_inputs: dict[str, pd.DataFrame],
    input_sample: pd.DataFrame,
    ground_truth: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Align each split's rows with `ground_truth` and return their `_row_idx`/`gt_construction` frames.

    Aligns every split before returning, so `align`'s `AlignmentError` (raised
    for the first split that fails to align) propagates before any split's
    output is produced, leaving the caller free to write nothing on failure.
    """
    gt_frames: dict[str, pd.DataFrame] = {}
    for split_name, split_df in split_inputs.items():
        aligned = align(split_df, input_sample, ground_truth)
        gt_frames[split_name] = aligned[GT_OUTPUT_COLUMNS].reset_index(drop=True)
        logger.info("Aligned %s split: %d rows", split_name, len(aligned))
    return gt_frames


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Align val/eval split inputs with the September ground truth and save GT-paired splits."
    )
    parser.add_argument("--val-input", type=Path, default=DEFAULT_VAL_INPUT_FILE)
    parser.add_argument("--eval-input", type=Path, default=DEFAULT_EVAL_INPUT_FILE)
    parser.add_argument("--input-sample", type=Path, default=DEFAULT_INPUT_SAMPLE_FILE)
    parser.add_argument("--ground-truth", type=Path, default=DEFAULT_GROUND_TRUTH_FILE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)

    _validate_files_exist(
        {
            "val-input": args.val_input,
            "eval-input": args.eval_input,
            "input-sample": args.input_sample,
            "ground-truth": args.ground_truth,
        }
    )

    logger.info("Loading val input: %s", args.val_input)
    val_input = _read_value_preserving_csv(args.val_input)
    logger.info("Loading eval input: %s", args.eval_input)
    eval_input = _read_value_preserving_csv(args.eval_input)
    logger.info("Loading input sample: %s", args.input_sample)
    input_sample = _read_value_preserving_csv(args.input_sample)
    logger.info("Loading ground truth: %s", args.ground_truth)
    ground_truth = _read_ground_truth_csv(args.ground_truth)

    logger.info("val_input: %d rows, eval_input: %d rows", len(val_input), len(eval_input))

    split_inputs = {"val": val_input, "eval": eval_input}
    gt_frames = prepare_splits(split_inputs, input_sample, ground_truth)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for split_name in SPLIT_NAMES:
        split_df = split_inputs[split_name]
        gt_df = gt_frames[split_name]

        input_path = args.output_dir / f"{split_name}_input.csv"
        gt_path = args.output_dir / f"{split_name}_gt.csv"

        split_df.to_csv(input_path, index=False)
        gt_df.to_csv(gt_path, index=False)
        logger.info("Wrote %s: %d rows", input_path, len(split_df))
        logger.info("Wrote %s: %d rows", gt_path, len(gt_df))


if __name__ == "__main__":
    main()

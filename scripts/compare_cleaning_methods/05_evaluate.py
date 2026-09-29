"""Evaluate eval predictions per method and build a comparison table.

Reads only ``{splits-dir}/eval_input.csv`` and ``{splits-dir}/eval_gt.csv``
(written by ``02_prepare_splits.py``); val files are never opened by this
script.

For every method in ``--methods`` whose ``{predictions-dir}/{method}_eval.csv``
exists (written by ``03_run_method.py``), this script validates that the
predictions align with the eval split (same row count and ``sentence`` order,
to catch misordering), scores it against ``eval_gt.csv`` with
``vsf_freq_counter.evaluation.construction_metrics.compute_report``, and
saves:

- ``{output-dir}/results/{method}_eval_results.csv``: one row per eval
  example with ``_row_idx``, ``verb``, ``input_construction``,
  ``output_construction``, ``gt_construction``, ``is_match``.
- ``{output-dir}/results/{method}_eval_metrics.json``: the method's
  ``ConstructionMetricsReport`` plus run conditions (read from
  ``{predictions-dir}/{method}_eval_conditions.json`` when present).

A method with no prediction file is logged as a warning and excluded from
the comparison table. If no method in ``--methods`` has a prediction file,
the script stops before writing anything.

Once every available method has been evaluated, a single comparison table is
saved to ``{output-dir}/comparison_table.csv`` and
``{output-dir}/comparison_table.md`` (one row per available method, in
``--methods`` order), covering both the full eval set and its
obl-containing subset. No statistical tests are performed between methods.

Every available method's predictions are validated *before* anything is
written, so a row count/order mismatch for one method leaves no partial
output behind.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from vsf_freq_counter.evaluation.construction_metrics import ConstructionMetricsReport, compute_report

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).parent.parent.parent
_COMPARE_DIR = REPO_ROOT / "data" / "processed" / "compare_cleaning_methods"
DEFAULT_SPLITS_DIR = _COMPARE_DIR / "splits"
DEFAULT_PREDICTIONS_DIR = _COMPARE_DIR / "predictions"
DEFAULT_OUTPUT_DIR = _COMPARE_DIR

METHOD_NAMES = ("pmi", "verbnet", "srl", "llm")

_COMPARISON_FLOAT_COLUMNS = (
    "all_accuracy",
    "all_weighted_precision",
    "all_weighted_recall",
    "all_weighted_f1",
    "obl_accuracy",
    "obl_weighted_precision",
    "obl_weighted_recall",
    "obl_weighted_f1",
)

_AvailableMethod = tuple[str, pd.DataFrame, ConstructionMetricsReport, "dict[str, Any] | None"]


def _validate_files_exist(paths: dict[str, Path]) -> None:
    """Raise FileNotFoundError naming every missing file among `paths`."""
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Required input file(s) not found: {', '.join(missing)}")


def _validate_predictions_aligned(
    pred: pd.DataFrame, eval_input: pd.DataFrame, eval_gt: pd.DataFrame, *, method: str
) -> None:
    """Raise ValueError if `pred` does not have the same row count/order as `eval_input`/`eval_gt`."""
    if len(pred) != len(eval_input):
        raise ValueError(
            f"Row count mismatch for method={method!r}: predictions have {len(pred)} rows, "
            f"eval_input has {len(eval_input)} rows."
        )
    if len(pred) != len(eval_gt):
        raise ValueError(
            f"Row count mismatch for method={method!r}: predictions have {len(pred)} rows, "
            f"eval_gt has {len(eval_gt)} rows."
        )

    pred_sentences = pred["sentence"].reset_index(drop=True).tolist()
    input_sentences = eval_input["sentence"].reset_index(drop=True).tolist()
    if pred_sentences != input_sentences:
        raise ValueError(
            f"Row order mismatch for method={method!r}: the 'sentence' column sequence does not match eval_input's."
        )


def _load_conditions(conditions_path: Path, *, method: str) -> dict[str, Any] | None:
    """Load the run-conditions JSON written by 03_run_method.py, or None (with a warning) if missing."""
    if not conditions_path.is_file():
        logger.warning("Conditions file not found for method=%r: %s", method, conditions_path)
        return None
    data: dict[str, Any] = json.loads(conditions_path.read_text())
    return data


def _build_results_frame(eval_input: pd.DataFrame, pred: pd.DataFrame, eval_gt: pd.DataFrame) -> pd.DataFrame:
    """Build the `{method}_eval_results.csv` frame."""
    input_construction = eval_input["construction"].reset_index(drop=True)
    output_construction = pred["construction"].reset_index(drop=True)
    gt_construction = eval_gt["gt_construction"].reset_index(drop=True)
    is_match = (output_construction.astype(str) == gt_construction.astype(str)).astype(int)

    return pd.DataFrame(
        {
            "_row_idx": eval_gt["_row_idx"].reset_index(drop=True),
            "verb": eval_input["verb"].reset_index(drop=True),
            "input_construction": input_construction,
            "output_construction": output_construction,
            "gt_construction": gt_construction,
            "is_match": is_match,
        }
    )


def _build_metrics_dict(
    method: str,
    report: ConstructionMetricsReport,
    *,
    gt_path: Path,
    conditions: dict[str, Any] | None,
) -> dict[str, Any]:
    """Build the `{method}_eval_metrics.json` dict."""
    metrics: dict[str, Any] = {
        "method": method,
        "split": "eval",
        "gt_path": str(gt_path),
        "primary_metric": report.primary_metric,
        "all_rows": asdict(report.all_rows),
        "obl_rows": asdict(report.obl_rows),
        "conditions": conditions,
        "created_at": datetime.now(UTC).isoformat(),
    }
    if conditions is not None:
        for key in ("pmi_threshold", "llm_model", "srl_model"):
            if key in conditions:
                metrics[key] = conditions[key]
    return metrics


def _build_comparison_frame(available: Sequence[_AvailableMethod]) -> pd.DataFrame:
    """Build the comparison table frame, one row per available method, in `available`'s order."""
    rows = []
    for method, _pred, report, _conditions in available:
        row: dict[str, Any] = {"method": method}
        for prefix, metrics in (("all", report.all_rows), ("obl", report.obl_rows)):
            row[f"{prefix}_n_rows"] = metrics.n_rows
            row[f"{prefix}_accuracy"] = metrics.accuracy
            row[f"{prefix}_weighted_precision"] = metrics.weighted_precision
            row[f"{prefix}_weighted_recall"] = metrics.weighted_recall
            row[f"{prefix}_weighted_f1"] = metrics.weighted_f1
        rows.append(row)
    return pd.DataFrame(rows)


def _build_comparison_markdown(comparison_frame: pd.DataFrame, *, missing_methods: Sequence[str]) -> str:
    """Render `comparison_frame` as a Markdown table, floats to 4 decimals, with a trailing note line."""
    columns = list(comparison_frame.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for _, row in comparison_frame.iterrows():
        cells = []
        for col in columns:
            value = row[col]
            if col in _COMPARISON_FLOAT_COLUMNS:
                cells.append(f"{float(value):.4f}")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")

    lines.append("")
    lines.append(
        "Primary metric: weighted F1 (`all_weighted_f1`). No statistical significance tests are performed "
        "between methods."
    )
    if missing_methods:
        lines.append(f"Missing methods (no prediction file found): {', '.join(missing_methods)}.")

    return "\n".join(lines) + "\n"


def evaluate(
    methods: Sequence[str],
    *,
    splits_dir: Path,
    predictions_dir: Path,
    output_dir: Path,
) -> tuple[Path, Path, Path]:
    """Evaluate each available method's eval predictions and build a comparison table.

    Reads only `{splits_dir}/eval_input.csv` and `{splits_dir}/eval_gt.csv`
    (never val files). Every method's predictions are validated for
    alignment (row count and `sentence` order) before anything is written,
    so a mismatch for one method leaves no partial output behind.

    Returns:
        `(results_dir, comparison_csv_path, comparison_md_path)`.

    Raises:
        FileNotFoundError: `eval_input.csv` or `eval_gt.csv` is missing.
        ValueError: no method in `methods` has a prediction file, or an
            available method's predictions do not align (row count or
            `sentence` order) with `eval_input`/`eval_gt`.
    """
    eval_input_path = splits_dir / "eval_input.csv"
    eval_gt_path = splits_dir / "eval_gt.csv"
    _validate_files_exist({"eval-input": eval_input_path, "eval-gt": eval_gt_path})

    eval_input = pd.read_csv(eval_input_path)
    eval_gt = pd.read_csv(eval_gt_path)
    logger.info("Loaded eval split: %d rows", len(eval_input))

    available: list[_AvailableMethod] = []
    for method in methods:
        pred_path = predictions_dir / f"{method}_eval.csv"
        if not pred_path.is_file():
            logger.warning("Prediction file not found for method=%r: %s; skipping.", method, pred_path)
            continue

        pred = pd.read_csv(pred_path)
        _validate_predictions_aligned(pred, eval_input, eval_gt, method=method)

        report = compute_report(eval_input["construction"], pred["construction"], eval_gt["gt_construction"])
        conditions = _load_conditions(predictions_dir / f"{method}_eval_conditions.json", method=method)
        available.append((method, pred, report, conditions))
        logger.info(
            "method=%s all_weighted_f1=%.4f obl_weighted_f1=%.4f",
            method,
            report.all_rows.weighted_f1,
            report.obl_rows.weighted_f1,
        )

    if not available:
        raise ValueError(
            f"No prediction file was found for any of the requested methods {list(methods)!r} in {predictions_dir}."
        )

    results_dir = output_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    for method, pred, report, conditions in available:
        results_frame = _build_results_frame(eval_input, pred, eval_gt)
        results_csv_path = results_dir / f"{method}_eval_results.csv"
        results_frame.to_csv(results_csv_path, index=False)
        logger.info("Wrote %s: %d rows", results_csv_path, len(results_frame))

        metrics_dict = _build_metrics_dict(method, report, gt_path=eval_gt_path, conditions=conditions)
        metrics_json_path = results_dir / f"{method}_eval_metrics.json"
        metrics_json_path.write_text(json.dumps(metrics_dict, indent=2, ensure_ascii=False) + "\n")
        logger.info("Wrote %s", metrics_json_path)

    comparison_frame = _build_comparison_frame(available)
    available_methods = {method for method, _pred, _report, _conditions in available}
    missing_methods = [method for method in methods if method not in available_methods]

    comparison_csv_path = output_dir / "comparison_table.csv"
    comparison_frame.to_csv(comparison_csv_path, index=False)
    logger.info("Wrote %s", comparison_csv_path)

    comparison_md_path = output_dir / "comparison_table.md"
    comparison_md_path.write_text(_build_comparison_markdown(comparison_frame, missing_methods=missing_methods))
    logger.info("Wrote %s", comparison_md_path)

    return results_dir, comparison_csv_path, comparison_md_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate eval predictions per method and build a comparison table.")
    parser.add_argument("--splits-dir", type=Path, default=DEFAULT_SPLITS_DIR)
    parser.add_argument("--predictions-dir", type=Path, default=DEFAULT_PREDICTIONS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--methods", nargs="+", choices=METHOD_NAMES, default=list(METHOD_NAMES))
    args = parser.parse_args(argv)

    evaluate(
        args.methods,
        splits_dir=args.splits_dir,
        predictions_dir=args.predictions_dir,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()

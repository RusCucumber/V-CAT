"""Sweep the PMI threshold over val and select the weighted-F1-maximizing value.

For each threshold in ``[--min, --max]`` (inclusive, step ``--step``), builds the
``pmi`` pipeline (``build_pipeline("pmi", ...)``, see
``vsf_freq_counter.evaluation.cleaning_pipeline_factory``) against a fixed, already
loaded PMI table (never recomputed), applies it to ``{splits-dir}/val_input.csv``
(written by ``02_prepare_splits.py``), and scores the result against
``{splits-dir}/val_gt.csv`` with ``compute_report``. Only the val split is ever
read; eval files are never opened by this script.

Saves:

- ``{output-dir}/val_sweep.csv``: one row per threshold with ``threshold`` and,
  for both the full val set (``all_*``) and its obl-containing subset
  (``obl_*``), ``n_rows``/``accuracy``/``weighted_precision``/``weighted_recall``/
  ``weighted_f1``.
- ``{output-dir}/selected_threshold.json``: the threshold selected by
  ``select_threshold`` (max weighted F1 on ``all_rows``, ties broken by the
  smallest threshold), the sweep range, the PMI table path, val's PMI coverage
  (``PmiOblCorrector.summarize_coverage``), and a timestamp. ``threshold`` is a
  top-level key, as read by ``03_run_method.py``'s ``_resolve_pmi_threshold``.

Both files are written only after the full sweep has completed successfully, so
a failed or interrupted sweep never leaves a partial sweep/selection behind.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import sys
import tempfile
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from vsf_freq_counter.evaluation.cleaning_pipeline_factory import PipelineOptions, build_pipeline
from vsf_freq_counter.evaluation.construction_metrics import ConstructionMetricsReport, compute_report
from vsf_freq_counter.evaluation.threshold_selector import ThresholdSelection, select_threshold
from vsf_freq_counter.pipeline.verb_construction_correction_modules.obl_filter_corrector import PmiOblCorrector

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).parent.parent.parent
_COMPARE_DIR = REPO_ROOT / "data" / "processed" / "compare_cleaning_methods"
DEFAULT_PMI_TABLE_FILE = _COMPARE_DIR / "pmi" / "verb_preposition_pmi.csv"
DEFAULT_SPLITS_DIR = _COMPARE_DIR / "splits"
DEFAULT_OUTPUT_DIR = _COMPARE_DIR / "pmi_threshold"

DEFAULT_MIN_THRESHOLD = -5.0
DEFAULT_MAX_THRESHOLD = 10.0
DEFAULT_STEP = 0.25

_RUN_METHOD_MODULE_PATH = Path(__file__).parent / "03_run_method.py"


def _load_run_method_module() -> Any:
    """importlib-load ``03_run_method.py`` so its ``_load_pmi_table`` can be reused.

    Avoids duplicating the PMI-table-loading logic (and its column contract) in
    this script.
    """
    spec = importlib.util.spec_from_file_location("compare_cleaning_methods_run_method", _RUN_METHOD_MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_threshold_grid(min_threshold: float, max_threshold: float, step: float) -> list[float]:
    """Build the inclusive threshold grid ``[min_threshold, max_threshold]`` stepped by `step`.

    The grid is built as offsets from `min_threshold` in units of `step` (rounded
    to a fixed number of decimals) rather than by repeated addition, so it does
    not accumulate float drift (e.g. a naive loop can land on 1.9999999999999998
    instead of 2.0).

    Raises:
        ValueError: `step` is not > 0, or `min_threshold` > `max_threshold`.
    """
    if step <= 0:
        raise ValueError(f"--step must be > 0, got {step}")
    if min_threshold > max_threshold:
        raise ValueError(f"--min must be <= --max, got min={min_threshold}, max={max_threshold}")

    n = round((max_threshold - min_threshold) / step) + 1
    grid = np.round(min_threshold + step * np.arange(n), 10)
    return [float(t) for t in grid]


def _validate_files_exist(paths: dict[str, Path]) -> None:
    """Raise FileNotFoundError naming every missing file among `paths`."""
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Required input file(s) not found: {', '.join(missing)}")


def sweep_thresholds(
    thresholds: Sequence[float],
    val_input: pd.DataFrame,
    val_gt: pd.DataFrame,
    pmi_table: dict[tuple[str, str], float],
    val_input_path: Path,
) -> list[tuple[float, ConstructionMetricsReport]]:
    """Run the pmi pipeline on `val_input_path` once per threshold and score it against `val_gt`.

    The PMI table is loaded once by the caller and passed in as `pmi_table`; it is
    never recomputed here. Each run's output is written to a temporary file inside
    a single `tempfile.TemporaryDirectory` (never under `--output-dir`).

    Raises:
        ValueError: `val_input` and `val_gt` have different row counts.
        RuntimeError: a pipeline run's output does not preserve `val_input`'s row count.
    """
    if len(val_input) != len(val_gt):
        raise ValueError(
            f"val_input と val_gt の行数が一致しません: len(val_input)={len(val_input)}, len(val_gt)={len(val_gt)}"
        )

    results: list[tuple[float, ConstructionMetricsReport]] = []
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_output_path = Path(tmp_dir) / "pmi_val_sweep_output.csv"
        for i, threshold in enumerate(thresholds, start=1):
            options = PipelineOptions(pmi_table=pmi_table, pmi_threshold=threshold)
            pipeline = build_pipeline("pmi", options)
            output_df = pipeline.correct(val_input_path, tmp_output_path)

            if len(output_df) != len(val_input):
                raise RuntimeError(
                    f"Row count changed at threshold={threshold}: "
                    f"val_input has {len(val_input)} rows, output has {len(output_df)} rows."
                )

            report = compute_report(val_input["construction"], output_df["construction"], val_gt["gt_construction"])
            results.append((threshold, report))
            logger.info(
                "[%d/%d] threshold=%.4f all_weighted_f1=%.4f obl_weighted_f1=%.4f",
                i,
                len(thresholds),
                threshold,
                report.all_rows.weighted_f1,
                report.obl_rows.weighted_f1,
            )

    return results


def _build_sweep_frame(sweep: list[tuple[float, ConstructionMetricsReport]]) -> pd.DataFrame:
    """Build the `val_sweep.csv` frame: one row per threshold with `all_*`/`obl_*` metric columns."""
    rows = []
    for threshold, report in sweep:
        row: dict[str, float] = {"threshold": threshold}
        for prefix, metrics in (("all", report.all_rows), ("obl", report.obl_rows)):
            row[f"{prefix}_n_rows"] = metrics.n_rows
            row[f"{prefix}_accuracy"] = metrics.accuracy
            row[f"{prefix}_weighted_precision"] = metrics.weighted_precision
            row[f"{prefix}_weighted_recall"] = metrics.weighted_recall
            row[f"{prefix}_weighted_f1"] = metrics.weighted_f1
        rows.append(row)
    return pd.DataFrame(rows)


def _build_selected_threshold_dict(
    selection: ThresholdSelection,
    *,
    min_threshold: float,
    max_threshold: float,
    step: float,
    n_thresholds: int,
    pmi_table_path: Path,
    coverage: Any,
) -> dict[str, Any]:
    """Build the `selected_threshold.json` dict. `threshold` MUST stay a top-level key (read by 03)."""
    return {
        "threshold": selection.threshold,
        "weighted_f1": selection.weighted_f1,
        "tie_break_rule": selection.tie_break_rule,
        "n_tied": selection.n_tied,
        "primary_metric": "weighted_f1",
        "split": "val",
        "min": min_threshold,
        "max": max_threshold,
        "step": step,
        "n_thresholds": n_thresholds,
        "pmi_table": str(pmi_table_path),
        "coverage": {
            "n_obl_rows": coverage.n_obl_rows,
            "n_rows_all_resolved": coverage.n_rows_all_resolved,
            "n_rows_with_unresolved": coverage.n_rows_with_unresolved,
        },
        "created_at": datetime.now(UTC).isoformat(),
    }


def tune_pmi_threshold(
    *,
    min_threshold: float,
    max_threshold: float,
    step: float,
    pmi_table_path: Path,
    splits_dir: Path,
    output_dir: Path,
) -> tuple[Path, Path]:
    """Sweep the PMI threshold over val, select the best one, and save the sweep + selection.

    Only `{splits_dir}/val_input.csv` and `{splits_dir}/val_gt.csv` are read from
    `splits_dir`; eval files are never opened. The PMI table is loaded once (via
    03's `_load_pmi_table`) and reused for every threshold in the sweep.

    Returns:
        `(sweep_csv_path, selected_json_path)`.

    Raises:
        ValueError: `step` is not > 0, `min_threshold` > `max_threshold`, or
            `val_input`/`val_gt` have different row counts.
        FileNotFoundError: the PMI table, `val_input.csv`, or `val_gt.csv` is missing.
        RuntimeError: a pipeline run's output does not preserve `val_input`'s row count.
    """
    thresholds = build_threshold_grid(min_threshold, max_threshold, step)
    logger.info(
        "Threshold grid: %d thresholds from %.4f to %.4f (step=%.4f)",
        len(thresholds),
        min_threshold,
        max_threshold,
        step,
    )

    val_input_path = splits_dir / "val_input.csv"
    val_gt_path = splits_dir / "val_gt.csv"
    _validate_files_exist({"pmi-table": pmi_table_path, "val-input": val_input_path, "val-gt": val_gt_path})

    run_method_module = _load_run_method_module()
    pmi_table = run_method_module._load_pmi_table(pmi_table_path)
    logger.info("Loaded PMI table: %d (verb, preposition) entries", len(pmi_table))

    val_input = pd.read_csv(val_input_path)
    val_gt = pd.read_csv(val_gt_path)
    logger.info("Loaded val split: %d rows", len(val_input))

    sweep = sweep_thresholds(thresholds, val_input, val_gt, pmi_table, val_input_path)

    selection = select_threshold(sweep)
    logger.info(
        "Selected threshold=%.4f weighted_f1=%.4f n_tied=%d (rule=%s)",
        selection.threshold,
        selection.weighted_f1,
        selection.n_tied,
        selection.tie_break_rule,
    )

    coverage = PmiOblCorrector(pmi_table=pmi_table, threshold=selection.threshold).summarize_coverage(val_input)
    logger.info(
        "val PMI coverage: %d obl rows, %d fully resolved, %d with an unresolved obl",
        coverage.n_obl_rows,
        coverage.n_rows_all_resolved,
        coverage.n_rows_with_unresolved,
    )

    sweep_frame = _build_sweep_frame(sweep)
    selected_dict = _build_selected_threshold_dict(
        selection,
        min_threshold=min_threshold,
        max_threshold=max_threshold,
        step=step,
        n_thresholds=len(thresholds),
        pmi_table_path=pmi_table_path,
        coverage=coverage,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    sweep_csv_path = output_dir / "val_sweep.csv"
    selected_json_path = output_dir / "selected_threshold.json"

    sweep_frame.to_csv(sweep_csv_path, index=False)
    selected_json_path.write_text(json.dumps(selected_dict, indent=2, ensure_ascii=False) + "\n")

    logger.info("Saved sweep to %s", sweep_csv_path)
    logger.info("Saved selected threshold to %s", selected_json_path)

    return sweep_csv_path, selected_json_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Sweep the PMI threshold over val and select the weighted-F1-maximizing value."
    )
    parser.add_argument("--min", type=float, default=DEFAULT_MIN_THRESHOLD)
    parser.add_argument("--max", type=float, default=DEFAULT_MAX_THRESHOLD)
    parser.add_argument("--step", type=float, default=DEFAULT_STEP)
    parser.add_argument("--pmi-table", type=Path, default=DEFAULT_PMI_TABLE_FILE)
    parser.add_argument("--splits-dir", type=Path, default=DEFAULT_SPLITS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)

    tune_pmi_threshold(
        min_threshold=args.min,
        max_threshold=args.max,
        step=args.step,
        pmi_table_path=args.pmi_table,
        splits_dir=args.splits_dir,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()

"""Apply one cleaning method to one split and save predictions + run conditions.

Runs the `CleaningPipelineFactory`-built pipeline (see
``vsf_freq_counter.evaluation.cleaning_pipeline_factory``) for a single
``--method``/``--split`` combination against ``{splits-dir}/{split}_input.csv``
(written by ``02_prepare_splits.py``), and saves:

- ``{output-dir}/{method}_{split}.csv``: the corrector's output (input columns
  plus ``is_correct``, ``is_fixed``), in the same row order/count as the input.
- ``{output-dir}/{method}_{split}_conditions.json``: the run's conditions
  (method, split, input path, row count, method-specific settings, coverage
  for pmi, timestamp).

For ``method="pmi"``, the PMI threshold is either given via ``--threshold`` or
read from ``--selected-threshold`` (written by ``04_tune_pmi_threshold.py``);
if neither is available the script stops before doing anything else. Both
output files are written to a temporary path first and only moved into their
final location once the run has succeeded, so a failed or interrupted run
never leaves a partial prediction file behind, and a successful re-run
overwrites the previous outputs.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from vsf_freq_counter.evaluation.cleaning_pipeline_factory import (
    Method,
    PipelineOptions,
    build_pipeline,
    check_ollama,
)
from vsf_freq_counter.pipeline.verb_construction_correction_modules.llm_error_corrector import (
    BertSrlConfig,
    OllamaCorrectionConfig,
)
from vsf_freq_counter.pipeline.verb_construction_correction_modules.llm_error_detector import OllamaDetectionConfig
from vsf_freq_counter.pipeline.verb_construction_correction_modules.obl_filter_corrector import (
    PmiCoverage,
    PmiOblCorrector,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).parent.parent.parent
_COMPARE_DIR = REPO_ROOT / "data" / "processed" / "compare_cleaning_methods"
DEFAULT_PMI_TABLE_FILE = _COMPARE_DIR / "pmi" / "verb_preposition_pmi.csv"
DEFAULT_SPLITS_DIR = _COMPARE_DIR / "splits"
DEFAULT_SELECTED_THRESHOLD_FILE = _COMPARE_DIR / "pmi_threshold" / "selected_threshold.json"
DEFAULT_OUTPUT_DIR = _COMPARE_DIR / "predictions"

SPLIT_NAMES = ("val", "eval")
METHOD_NAMES = ("pmi", "verbnet", "srl", "llm")


def _resolve_pmi_threshold(threshold_arg: float | None, selected_threshold_path: Path) -> tuple[float, str]:
    """Resolve the PMI threshold to use and where it came from.

    Returns ``(threshold, threshold_source)`` where ``threshold_source`` is
    ``"cli"`` when `threshold_arg` was given, otherwise ``"selected_threshold.json"``.

    Raises:
        FileNotFoundError: `threshold_arg` is None and `selected_threshold_path`
            does not exist.
        ValueError: `selected_threshold_path` exists but has no ``threshold`` key.
    """
    if threshold_arg is not None:
        return threshold_arg, "cli"

    if not selected_threshold_path.is_file():
        raise FileNotFoundError(
            f"--threshold was not given and the selected threshold file was not found: "
            f"{selected_threshold_path}. Run 04_tune_pmi_threshold.py first to select a "
            f"threshold from val, or pass --threshold explicitly."
        )

    data = json.loads(selected_threshold_path.read_text())
    if "threshold" not in data:
        raise ValueError(f"'threshold' key not found in {selected_threshold_path}.")

    return float(data["threshold"]), "selected_threshold.json"


def _load_pmi_table(pmi_table_path: Path) -> dict[tuple[str, str], float]:
    """Load the (verb, preposition) -> pmi table saved by 01_build_pmi_table.py.

    Raises:
        FileNotFoundError: `pmi_table_path` does not exist.
    """
    if not pmi_table_path.is_file():
        raise FileNotFoundError(f"PMI table file not found: {pmi_table_path}")

    df = pd.read_csv(pmi_table_path, dtype={"verb": str, "preposition": str})
    return {(str(row.verb), str(row.preposition)): float(row.pmi) for row in df.itertuples(index=False)}


def _build_srl_config() -> BertSrlConfig:
    """Build the `BertSrlConfig` used for method="srl", matching production's
    `scripts/extract_verb_construction_from_coca/02_clean_token_table.py`."""
    import torch  # heavy/optional dependency: import lazily, only for method="srl"

    device = 0 if torch.cuda.is_available() else -1
    return BertSrlConfig(batch_size=32, device=device)


def _validate_preserves_rows(output_df: pd.DataFrame, input_df: pd.DataFrame, *, method: str, split: str) -> None:
    """Raise RuntimeError if `output_df` does not preserve `input_df`'s row count/order.

    Row order is checked via the (untouched by every corrector) ``sentence`` column.
    """
    if len(output_df) != len(input_df):
        raise RuntimeError(
            f"Row count changed for method={method!r} split={split!r}: "
            f"input has {len(input_df)} rows, output has {len(output_df)} rows."
        )

    output_sentences = output_df["sentence"].reset_index(drop=True)
    input_sentences = input_df["sentence"].reset_index(drop=True)
    if output_sentences.tolist() != input_sentences.tolist():
        raise RuntimeError(f"Row order was not preserved for method={method!r} split={split!r}.")


def _build_conditions(
    *,
    method: str,
    split: str,
    input_path: Path,
    n_rows: int,
    pmi_threshold: float | None,
    threshold_source: str | None,
    pmi_table_path: Path,
    coverage: PmiCoverage | None,
    detection_config: OllamaDetectionConfig,
    correction_config: OllamaCorrectionConfig,
    srl_config: BertSrlConfig,
) -> dict[str, Any]:
    """Build the run-conditions dict saved alongside the predictions."""
    conditions: dict[str, Any] = {
        "method": method,
        "split": split,
        "input_path": str(input_path),
        "n_rows": n_rows,
        "created_at": datetime.now(UTC).isoformat(),
    }

    if method == "pmi":
        assert coverage is not None
        conditions["pmi_threshold"] = pmi_threshold
        conditions["threshold_source"] = threshold_source
        conditions["pmi_table"] = str(pmi_table_path)
        conditions["coverage"] = {
            "n_obl_rows": coverage.n_obl_rows,
            "n_rows_all_resolved": coverage.n_rows_all_resolved,
            "n_rows_with_unresolved": coverage.n_rows_with_unresolved,
        }
    elif method == "llm":
        conditions["llm_model"] = correction_config.model
        conditions["ollama_url"] = detection_config.url
    elif method == "srl":
        conditions["srl_model"] = srl_config.model

    return conditions


def run_method(
    method: Method,
    split: str,
    *,
    threshold: float | None,
    pmi_table_path: Path,
    splits_dir: Path,
    selected_threshold_path: Path,
    output_dir: Path,
) -> tuple[Path, Path]:
    """Run `method` on `split` and save predictions + conditions to `output_dir`.

    Returns:
        `(output_csv_path, conditions_json_path)`.

    Raises:
        FileNotFoundError: the split input file, the PMI table (pmi only), or
            the selected threshold file (pmi only, when `threshold` is None) is
            missing.
        ValueError: `method` is unknown, or the selected threshold file has no
            ``threshold`` key.
        ConnectionError: Ollama is unreachable (llm only).
        RuntimeError: the pipeline's output does not preserve the input's row
            count or row order.
    """
    input_path = splits_dir / f"{split}_input.csv"
    if not input_path.is_file():
        raise FileNotFoundError(f"Split input file not found: {input_path}")

    pmi_threshold: float | None = None
    threshold_source: str | None = None
    pmi_table: dict[tuple[str, str], float] | None = None

    if method == "pmi":
        pmi_threshold, threshold_source = _resolve_pmi_threshold(threshold, selected_threshold_path)
        logger.info("Using PMI threshold %.4f (source: %s)", pmi_threshold, threshold_source)
        pmi_table = _load_pmi_table(pmi_table_path)
        logger.info("Loaded PMI table: %d (verb, preposition) entries", len(pmi_table))

    input_df = pd.read_csv(input_path)
    logger.info("Loaded split input: %s (%d rows)", input_path, len(input_df))

    detection_config = OllamaDetectionConfig()
    correction_config = OllamaCorrectionConfig()
    srl_config = _build_srl_config() if method == "srl" else BertSrlConfig()

    if method == "llm":
        logger.info("Checking Ollama server at %s", detection_config.url)
        check_ollama(detection_config.url)

    options = PipelineOptions(
        pmi_table=pmi_table,
        pmi_threshold=pmi_threshold,
        srl_config=srl_config,
        detection_config=detection_config,
        correction_config=correction_config,
    )
    pipeline = build_pipeline(method, options)

    coverage: PmiCoverage | None = None
    if method == "pmi":
        pmi_corrector = pipeline.llm_error_corrector
        assert isinstance(pmi_corrector, PmiOblCorrector)
        coverage = pmi_corrector.summarize_coverage(input_df)
        logger.info(
            "PMI coverage: %d obl rows, %d fully resolved, %d with an unresolved obl",
            coverage.n_obl_rows,
            coverage.n_rows_all_resolved,
            coverage.n_rows_with_unresolved,
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    output_csv_path = output_dir / f"{method}_{split}.csv"
    conditions_json_path = output_dir / f"{method}_{split}_conditions.json"
    tmp_csv_path = output_dir / f".{method}_{split}.csv.tmp"
    tmp_json_path = output_dir / f".{method}_{split}_conditions.json.tmp"

    try:
        output_df = pipeline.correct(input_path, tmp_csv_path)
        _validate_preserves_rows(output_df, input_df, method=method, split=split)

        conditions = _build_conditions(
            method=method,
            split=split,
            input_path=input_path,
            n_rows=len(output_df),
            pmi_threshold=pmi_threshold,
            threshold_source=threshold_source,
            pmi_table_path=pmi_table_path,
            coverage=coverage,
            detection_config=detection_config,
            correction_config=correction_config,
            srl_config=srl_config,
        )
        tmp_json_path.write_text(json.dumps(conditions, indent=2, ensure_ascii=False) + "\n")

        tmp_csv_path.replace(output_csv_path)
        tmp_json_path.replace(conditions_json_path)
    finally:
        tmp_csv_path.unlink(missing_ok=True)
        tmp_json_path.unlink(missing_ok=True)

    logger.info("Saved predictions to %s", output_csv_path)
    logger.info("Saved conditions to %s", conditions_json_path)

    return output_csv_path, conditions_json_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Apply one cleaning method to one split and save predictions.")
    parser.add_argument("--method", required=True, choices=METHOD_NAMES)
    parser.add_argument("--split", required=True, choices=SPLIT_NAMES)
    parser.add_argument("--threshold", type=float, default=None, help="PMI threshold (pmi only)")
    parser.add_argument("--pmi-table", type=Path, default=DEFAULT_PMI_TABLE_FILE)
    parser.add_argument("--splits-dir", type=Path, default=DEFAULT_SPLITS_DIR)
    parser.add_argument("--selected-threshold", type=Path, default=DEFAULT_SELECTED_THRESHOLD_FILE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)

    run_method(
        args.method,
        args.split,
        threshold=args.threshold,
        pmi_table_path=args.pmi_table,
        splits_dir=args.splits_dir,
        selected_threshold_path=args.selected_threshold,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()

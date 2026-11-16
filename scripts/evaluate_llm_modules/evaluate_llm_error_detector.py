"""LLM Error Detector の評価スクリプト。

rule-based 前処理 → LLM 検出のフルパイプラインをバリデーションデータで実行し、
is_correct 予測の accuracy / precision / recall / f1 を計算する。

Usage:
    uv run python scripts/evaluate_llm_modules/evaluate_llm_error_detector.py \\
        --data-path data/processed/llm_training/val_input.csv \\
        --ground-truth-path data/processed/llm_training/val_gt.csv
"""

from __future__ import annotations

import argparse
import ast
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from vsf_freq_counter.pipeline.verb_construction_correction_modules.llm_error_detector import (
    OllamaDetectionConfig,
    OllamaLLMErrorDetector,
)
from vsf_freq_counter.pipeline.verb_construction_correction_modules.rule_based_detector import (
    WhitelistRuleBasedDetector,
)

_INPUT_COLS = [
    "verb",
    "construction",
    "tokens",
    "token_ids",
    "sentence",
    "sentence_tokens",
    "sentence_token_ids",
    "txt_file",
]
_GT_REQUIRED_COLS = {*_INPUT_COLS, "is_correct"}


@dataclass
class EvalConfig:
    data_path: Path
    ground_truth_path: Path
    system_prompt_path: Path | None
    output_dir: Path
    positive_class: int
    model: str
    ollama_url: str
    batch_size: int
    max_retries: int
    output_filename: str | None


def parse_args() -> EvalConfig:
    parser = argparse.ArgumentParser(
        description="Evaluate OllamaLLMErrorDetector prompt quality.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data-path", type=Path, required=True, help="Input CSV (val_input.csv).")
    parser.add_argument("--ground-truth-path", type=Path, required=True, help="Ground truth CSV (val_gt.csv).")
    parser.add_argument(
        "--system-prompt-path",
        type=Path,
        default=None,
        help="Path to a system prompt file (defaults to the packaged detection prompt).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed/evaluate_llm_modules/"),
    )
    parser.add_argument("--positive-class", type=int, choices=[0, 1], default=1)
    parser.add_argument("--model", type=str, default="qwen3.5:9b")
    parser.add_argument("--ollama-url", type=str, default="http://localhost:11434")
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--output-filename", type=str, default=None)
    args = parser.parse_args()
    return EvalConfig(
        data_path=args.data_path,
        ground_truth_path=args.ground_truth_path,
        system_prompt_path=args.system_prompt_path,
        output_dir=args.output_dir,
        positive_class=args.positive_class,
        model=args.model,
        ollama_url=args.ollama_url,
        batch_size=args.batch_size,
        max_retries=args.max_retries,
        output_filename=args.output_filename,
    )


def load_input_dataset(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Input dataset not found: {path}")
    df = pd.read_csv(path, header=0)
    missing = set(_INPUT_COLS) - set(df.columns)
    if missing:
        raise ValueError(f"Input dataset missing required columns: {missing}")
    return df


def load_ground_truth(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Ground truth dataset not found: {path}")
    df = pd.read_csv(path, header=0)
    missing = _GT_REQUIRED_COLS - set(df.columns)
    if missing:
        raise ValueError(f"Ground truth dataset missing required columns: {missing}")
    df["is_correct"] = df["is_correct"].astype(int)
    return df


def _build_indexed(raw_list: str, raw_ids: str) -> dict[int, str]:
    return dict(zip(ast.literal_eval(raw_ids), ast.literal_eval(raw_list)))


def build_indexed_columns(df: pd.DataFrame) -> pd.DataFrame:
    """tokens/token_ids 列から indexed_token / indexed_sentence_token 列を生成する。"""
    df = df.copy()
    df["indexed_token"] = df.apply(lambda r: _build_indexed(r["tokens"], r["token_ids"]), axis=1)
    df["indexed_sentence_token"] = df.apply(
        lambda r: _build_indexed(r["sentence_tokens"], r["sentence_token_ids"]), axis=1
    )
    return df


def run_pipeline(df: pd.DataFrame, config: EvalConfig) -> pd.DataFrame:
    """rule-based → LLM 検出パイプラインを実行し is_correct / _is_rule_error 列を追加する。"""
    detection_config = OllamaDetectionConfig(
        url=config.ollama_url,
        model=config.model,
        batch_size=config.batch_size,
        max_retries=config.max_retries,
        system_prompt_path=config.system_prompt_path,
    )
    df = WhitelistRuleBasedDetector().detect(df)
    df = OllamaLLMErrorDetector(detection_config).detect(df)
    return df


def _binary_metrics(y_true: list[int], y_pred: list[int], pos_label: int) -> dict[str, float]:
    acc = float(accuracy_score(y_true, y_pred))
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, pos_label=pos_label, average="binary", zero_division=0
    )
    return {"accuracy": acc, "precision": float(prec), "recall": float(rec), "f1": float(f1)}


SubMetrics = dict[str, float]
MetricsDict = dict[str, float | int | SubMetrics]


def compute_metrics(result_df: pd.DataFrame, positive_class: int) -> MetricsDict:
    n_total = len(result_df)
    n_rule_errors = int(result_df["_is_rule_error"].sum())
    y_true = result_df["is_correct_true"].tolist()
    y_pred = result_df["is_correct_pred"].tolist()
    return {
        "n_total": n_total,
        "n_rule_errors": n_rule_errors,
        "n_evaluated": n_total - n_rule_errors,
        "is_correct": _binary_metrics(y_true, y_pred, positive_class),
    }


def print_metrics(metrics: MetricsDict, positive_class: int) -> None:
    sep = "-" * 55
    d: SubMetrics = metrics["is_correct"]  # type: ignore[assignment]
    print(sep)
    print(f"Evaluation Results  |  positive_class={positive_class}")
    print(sep)
    print(f"  Total rows:    {metrics['n_total']}")
    print(f"  Rule errors:   {metrics['n_rule_errors']}")
    print(f"  LLM evaluated: {metrics['n_evaluated']}")
    print(sep)
    print(
        f"  {'is_correct':<18}  acc={d['accuracy']:.4f}  prec={d['precision']:.4f}"
        f"  rec={d['recall']:.4f}  f1={d['f1']:.4f}"
    )
    print(sep)


def save_results(result_df: pd.DataFrame, metrics: MetricsDict, config: EvalConfig) -> Path:
    config.output_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = config.output_filename or ts

    results_path = config.output_dir / f"{stem}_results.csv"
    metrics_path = config.output_dir / f"{stem}_metrics.json"

    result_df[
        ["verb", "construction", "sentence", "_is_rule_error", "is_correct_true", "is_correct_pred", "is_match"]
    ].to_csv(results_path, index=False)

    metrics_path.write_text(
        json.dumps(
            {
                **{k: v for k, v in metrics.items() if k != "is_correct"},
                "is_correct": metrics["is_correct"],
                "model": config.model,
                "ollama_url": config.ollama_url,
                "positive_class": config.positive_class,
                "batch_size": config.batch_size,
            },
            indent=2,
        )
    )
    print(f"Results saved to: {results_path}")
    print(f"Metrics saved to: {metrics_path}")
    return results_path


def main() -> None:
    config = parse_args()

    print(f"Loading input dataset from: {config.data_path}")
    input_df = load_input_dataset(config.data_path)
    print(f"Loading ground truth from:  {config.ground_truth_path}")
    gt_df = load_ground_truth(config.ground_truth_path)

    if len(input_df) != len(gt_df):
        raise ValueError(
            f"Row count mismatch: --data-path has {len(input_df)} rows, "
            f"--ground-truth-path has {len(gt_df)} rows."
        )

    print(f"Loaded {len(input_df)} rows.  is_correct distribution: {gt_df['is_correct'].value_counts().to_dict()}")

    print("\nBuilding indexed columns...")
    input_df = build_indexed_columns(input_df)

    print("\nRunning pipeline (rule-based → LLM detection)...")
    print(f"Model: {config.model}  |  Batch size: {config.batch_size}\n")
    result_df = run_pipeline(input_df, config)

    result_df["is_correct_true"] = gt_df["is_correct"].values
    result_df["is_correct_pred"] = result_df["is_correct"]
    result_df["is_match"] = result_df["is_correct_true"] == result_df["is_correct_pred"]

    metrics = compute_metrics(result_df, config.positive_class)
    print_metrics(metrics, config.positive_class)
    save_results(result_df, metrics, config)


if __name__ == "__main__":
    main()

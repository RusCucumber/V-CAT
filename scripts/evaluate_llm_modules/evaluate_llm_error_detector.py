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
import re
import sys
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
    system_prompt_path: Path
    output_dir: Path
    positive_class: int
    model: str
    ollama_url: str
    batch_size: int
    max_retries: int
    output_filename: str | None
    no_resume: bool = False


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
        default=Path("src/prompts/error_detection_system_prompt.md"),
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
    parser.add_argument(
        "--no-resume",
        action="store_true",
        default=False,
        help="Ignore and delete any existing checkpoint; start fresh.",
    )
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
        no_resume=args.no_resume,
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


def _make_model_safe(model: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]", "_", model)


def _checkpoint_path(config: EvalConfig) -> Path:
    stem = config.output_filename or f"{config.data_path.stem}_{_make_model_safe(config.model)}"
    return config.output_dir / f"{stem}_detector_ckpt.csv"


def _partial_results_path(config: EvalConfig) -> Path:
    stem = config.output_filename or f"{config.data_path.stem}_{_make_model_safe(config.model)}"
    return config.output_dir / f"{stem}_detector_partial.csv"


_CKPT_COLS_DETECTOR = ["_batch_idx", "_orig_idx", "is_correct"]


def _load_checkpoint_detector(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    df = pd.read_csv(path)
    if not set(_CKPT_COLS_DETECTOR).issubset(df.columns):
        print(f"[WARN] Checkpoint columns mismatch; ignoring {path}", file=sys.stderr)
        return None
    return df


def _append_checkpoint_detector(
    path: Path, batch_idx: int, orig_indices: list[int], results: list[int]
) -> None:
    rows = [{"_batch_idx": batch_idx, "_orig_idx": i, "is_correct": r}
            for i, r in zip(orig_indices, results)]
    chunk = pd.DataFrame(rows, columns=_CKPT_COLS_DETECTOR)
    chunk.to_csv(path, mode="a", index=False, header=not path.exists())


def _save_partial_results_detector(
    df: pd.DataFrame,
    gt_df: pd.DataFrame,
    ckpt_path: Path,
    partial_path: Path,
) -> None:
    current_ckpt = _load_checkpoint_detector(ckpt_path)
    if current_ckpt is None:
        return
    done_indices = current_ckpt["_orig_idx"].astype(int).tolist()
    if not done_indices:
        return
    rule_error_indices = df.index[df["_is_rule_error"]].tolist()
    all_indices = sorted(set(done_indices) | set(rule_error_indices))
    partial = df.loc[all_indices].copy()
    partial["is_correct_true"] = gt_df.loc[all_indices, "is_correct"].values
    partial["is_correct_pred"] = partial["is_correct"]
    partial["is_match"] = partial["is_correct_true"] == partial["is_correct_pred"]
    partial[
        ["verb", "construction", "sentence", "_is_rule_error", "is_correct_true", "is_correct_pred", "is_match"]
    ].to_csv(partial_path, index=False)


def run_pipeline(df: pd.DataFrame, gt_df: pd.DataFrame, config: EvalConfig) -> pd.DataFrame:
    """rule-based → LLM 検出パイプラインをバッチ単位で実行し、チェックポイントを保存する。"""
    config.output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = _checkpoint_path(config)
    partial_path = _partial_results_path(config)

    if config.no_resume and ckpt_path.exists():
        ckpt_path.unlink()
        print(f"[--no-resume] Deleted checkpoint: {ckpt_path}")

    # Phase 1: Rule-based（高速、チェックポイント不要）
    df = WhitelistRuleBasedDetector().detect(df)
    df["is_correct"] = 0

    detection_config = OllamaDetectionConfig(
        url=config.ollama_url,
        model=config.model,
        batch_size=config.batch_size,
        max_retries=config.max_retries,
        system_prompt_path=config.system_prompt_path,
    )

    # チェックポイント読み込み・リプレイ
    ckpt = _load_checkpoint_detector(ckpt_path)
    completed_batches: set[int] = set()
    if ckpt is not None:
        for _, row in ckpt.iterrows():
            df.at[int(row["_orig_idx"]), "is_correct"] = int(row["is_correct"])
        completed_batches = set(ckpt["_batch_idx"].astype(int).tolist())
        print(f"[resume] {ckpt_path.name}: {len(completed_batches)} batches already done")
    else:
        print(f"[checkpoint] Writing to {ckpt_path}")

    # Phase 2: LLM 検出（バッチループを明示的に管理）
    valid_mask = ~df["_is_rule_error"]
    valid_df = df.loc[valid_mask]
    batch_size = config.batch_size
    n_batches = (len(valid_df) + batch_size - 1) // batch_size if len(valid_df) > 0 else 0
    detector = OllamaLLMErrorDetector(detection_config)

    for batch_idx in range(n_batches):
        if batch_idx in completed_batches:
            print(f"  [{batch_idx + 1}/{n_batches}] Skipping (checkpoint)")
            continue

        start = batch_idx * batch_size
        batch = valid_df.iloc[start : start + batch_size]
        print(f"  [{batch_idx + 1}/{n_batches}] LLM detection: {len(batch)} rows...")

        # _is_rule_error=False のバッチを渡すと detect() が全行を処理し、LLM 呼び出し 1 回で完了する
        result_mini = detector.detect(batch.copy())

        results = [int(result_mini.at[idx, "is_correct"]) for idx in batch.index]
        for orig_idx, val in zip(batch.index, results):
            df.at[orig_idx, "is_correct"] = val

        _append_checkpoint_detector(ckpt_path, batch_idx, list(batch.index), results)
        _save_partial_results_detector(df, gt_df, ckpt_path, partial_path)
        print(f"  [{batch_idx + 1}/{n_batches}] Done. Checkpoint + partial results updated.")

    if ckpt_path.exists():
        ckpt_path.unlink()
        print("[checkpoint] All batches complete. Checkpoint deleted.")

    n_errors = int((df["is_correct"] == 0).sum())
    print(f"LLM detection complete: {n_errors}/{len(df)} rows marked is_correct=0")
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
    result_df = run_pipeline(input_df, gt_df, config)

    result_df["is_correct_true"] = gt_df["is_correct"].values
    result_df["is_correct_pred"] = result_df["is_correct"]
    result_df["is_match"] = result_df["is_correct_true"] == result_df["is_correct_pred"]

    metrics = compute_metrics(result_df, config.positive_class)
    print_metrics(metrics, config.positive_class)
    save_results(result_df, metrics, config)

    partial_path = _partial_results_path(config)
    if partial_path.exists():
        partial_path.unlink()
        print(f"Partial results deleted (final results saved): {partial_path.name}")


if __name__ == "__main__":
    main()

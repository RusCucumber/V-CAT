"""LLM Error Corrector (Expert Prompt) の評価スクリプト。

WhitelistOblRuleBasedDetector → PseudoLLMErrorDetector で is_correct 列を自動生成し、
expert プロンプトで LLM 訂正パイプラインを実行する。
is_fixed の accuracy / precision / recall / f1 と、
construction 文字列の一致精度（construction_exact_match）を計算する。

Usage:
    uv run python scripts/evaluate_llm_modules/evaluate_llm_error_corrector_expert.py \\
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

from vsf_freq_counter.pipeline.verb_construction_correction_modules.llm_error_corrector import (
    OllamaCorrectionConfig,
    OllamaLLMErrorCorrector,
)
from vsf_freq_counter.pipeline.verb_construction_correction_modules.llm_error_detector import (
    PseudoLLMErrorDetector,
)
from vsf_freq_counter.pipeline.verb_construction_correction_modules.rule_based_detector import (
    WhitelistOblRuleBasedDetector,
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
_GT_REQUIRED_COLS = {*_INPUT_COLS, "is_fixed", "construction"}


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
        description="Evaluate OllamaLLMErrorCorrector with expert prompt.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data-path", type=Path, required=True, help="Input CSV (val_input.csv).")
    parser.add_argument("--ground-truth-path", type=Path, required=True, help="Ground truth CSV (val_gt.csv).")
    parser.add_argument(
        "--system-prompt-path",
        type=Path,
        default=Path("src/prompts/error_correction_system_prompt_expert.md"),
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
    df["is_fixed"] = df["is_fixed"].astype(int)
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
    return config.output_dir / f"{stem}_corrector_expert_ckpt.csv"


def _partial_results_path(config: EvalConfig) -> Path:
    stem = config.output_filename or f"{config.data_path.stem}_{_make_model_safe(config.model)}"
    return config.output_dir / f"{stem}_corrector_expert_partial.csv"


_CKPT_COLS_CORRECTOR = ["_batch_idx", "_orig_idx", "is_fixed", "construction", "indexed_token"]


def _load_checkpoint_corrector(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    df = pd.read_csv(path)
    if not set(_CKPT_COLS_CORRECTOR).issubset(df.columns):
        print(f"[WARN] Checkpoint columns mismatch; ignoring {path}", file=sys.stderr)
        return None
    return df


def _append_checkpoint_corrector(
    path: Path,
    batch_idx: int,
    batch_orig_indices: list[int],
    corrected: dict[int, dict],
) -> None:
    rows = []
    for orig_idx in batch_orig_indices:
        if orig_idx in corrected:
            c = corrected[orig_idx]
            rows.append({
                "_batch_idx": batch_idx,
                "_orig_idx": orig_idx,
                "is_fixed": c["is_fixed"],
                "construction": c["construction"],
                "indexed_token": str(c["indexed_token"]),
            })
        else:
            rows.append({
                "_batch_idx": batch_idx,
                "_orig_idx": orig_idx,
                "is_fixed": 0,
                "construction": None,
                "indexed_token": None,
            })
    chunk = pd.DataFrame(rows, columns=_CKPT_COLS_CORRECTOR)
    chunk.to_csv(path, mode="a", index=False, header=not path.exists())


def _save_partial_results_corrector(
    df: pd.DataFrame,
    input_df: pd.DataFrame,
    gt_df: pd.DataFrame,
    ckpt_path: Path,
    partial_path: Path,
) -> None:
    current_ckpt = _load_checkpoint_corrector(ckpt_path)
    correct_indices = df.index[df["is_correct"] == 1].tolist()
    error_done_indices: list[int] = []
    if current_ckpt is not None:
        error_done_indices = current_ckpt["_orig_idx"].astype(int).tolist()
    all_indices = sorted(set(correct_indices) | set(error_done_indices))
    if not all_indices:
        return
    partial = df.loc[all_indices].copy()
    partial["construction_input"] = input_df.loc[all_indices, "construction"].values
    partial["construction_pred"] = partial["construction"]
    partial["construction_gt"] = gt_df.loc[all_indices, "construction"].values
    partial["is_fixed_true"] = gt_df.loc[all_indices, "is_fixed"].values
    partial["is_fixed_pred"] = partial["is_fixed"]
    partial["is_fixed_match"] = partial["is_fixed_true"] == partial["is_fixed_pred"]
    error_mask_p = partial["is_correct"] == 0
    partial["construction_exact_match"] = pd.NA
    partial.loc[error_mask_p, "construction_exact_match"] = (
        partial.loc[error_mask_p, "construction_pred"] == partial.loc[error_mask_p, "construction_gt"]
    ).astype(int)
    partial[
        ["verb", "construction_input", "construction_pred", "construction_gt",
         "sentence", "_is_rule_error", "is_fixed_true", "is_fixed_pred",
         "is_fixed_match", "construction_exact_match"]
    ].to_csv(partial_path, index=False)


def run_pipeline(input_df: pd.DataFrame, gt_df: pd.DataFrame, config: EvalConfig) -> pd.DataFrame:
    """WhitelistOblRuleBasedDetector → PseudoLLMErrorDetector で is_correct を生成し、
    LLM 訂正をバッチ単位で実行する（チェックポイント対応）。"""
    config.output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = _checkpoint_path(config)
    partial_path = _partial_results_path(config)

    if config.no_resume and ckpt_path.exists():
        ckpt_path.unlink()
        print(f"[--no-resume] Deleted checkpoint: {ckpt_path}")

    correction_config = OllamaCorrectionConfig(
        url=config.ollama_url,
        model=config.model,
        batch_size=config.batch_size,
        max_retries=config.max_retries,
        system_prompt_path=config.system_prompt_path,
    )

    df = input_df.copy()

    # Phase 1: WhitelistOblRuleBasedDetector で _is_rule_error を生成
    df = WhitelistOblRuleBasedDetector().detect(df)
    n_rule_errors = int(df["_is_rule_error"].sum())
    print(f"[1/2] WhitelistOblRuleBasedDetector: {n_rule_errors} errors out of {len(df)} rows")

    # Phase 2: PseudoLLMErrorDetector で is_correct を生成（_is_rule_error の反転）
    df = PseudoLLMErrorDetector().detect(df)
    n_errors = int((df["is_correct"] == 0).sum())
    print(f"[2/2] PseudoLLMErrorDetector: {n_errors} rows marked is_correct=0")

    df["is_fixed"] = 0

    error_mask = df["is_correct"] == 0
    error_df = df.loc[error_mask]
    batch_size = config.batch_size
    n_batches = (len(error_df) + batch_size - 1) // batch_size if len(error_df) > 0 else 0

    # チェックポイント読み込み・リプレイ
    ckpt = _load_checkpoint_corrector(ckpt_path)
    completed_batches: set[int] = set()
    if ckpt is not None:
        for _, row in ckpt.iterrows():
            if row["is_fixed"] == 1 and pd.notna(row["construction"]) and pd.notna(row["indexed_token"]):
                orig_idx = int(row["_orig_idx"])
                raw = ast.literal_eval(str(row["indexed_token"]))
                converted = {int(k): v for k, v in raw.items()} if isinstance(raw, dict) else {}
                df.at[orig_idx, "construction"] = row["construction"]
                df.at[orig_idx, "indexed_token"] = converted
                df.at[orig_idx, "is_fixed"] = 1
        completed_batches = set(ckpt["_batch_idx"].astype(int).tolist())
        print(f"[resume] {ckpt_path.name}: {len(completed_batches)} batches already done")
    else:
        print(f"[checkpoint] Writing to {ckpt_path}")

    corrector = OllamaLLMErrorCorrector(correction_config)

    for batch_idx in range(n_batches):
        if batch_idx in completed_batches:
            print(f"  [{batch_idx + 1}/{n_batches}] Skipping (checkpoint)")
            continue

        batch = error_df.iloc[batch_idx * batch_size : (batch_idx + 1) * batch_size]
        batch_orig_indices = list(batch.index)
        print(f"  [{batch_idx + 1}/{n_batches}] LLM correction: {len(batch)} rows...")

        mini_df = df.loc[batch_orig_indices].copy()
        result_mini = corrector.correct(mini_df)

        corrected: dict[int, dict] = {}
        for orig_idx in batch_orig_indices:
            if result_mini.at[orig_idx, "is_fixed"] == 1:
                corrected[orig_idx] = {
                    "is_fixed": 1,
                    "construction": result_mini.at[orig_idx, "construction"],
                    "indexed_token": result_mini.at[orig_idx, "indexed_token"],
                }
                df.at[orig_idx, "construction"] = result_mini.at[orig_idx, "construction"]
                df.at[orig_idx, "indexed_token"] = result_mini.at[orig_idx, "indexed_token"]
                df.at[orig_idx, "is_fixed"] = 1

        _append_checkpoint_corrector(ckpt_path, batch_idx, batch_orig_indices, corrected)
        _save_partial_results_corrector(df, input_df, gt_df, ckpt_path, partial_path)
        n_fixed = len(corrected)
        print(f"  [{batch_idx + 1}/{n_batches}] Done: {n_fixed}/{len(batch)} corrected. Checkpoint + partial updated.")

    if ckpt_path.exists():
        ckpt_path.unlink()
        print("[checkpoint] All batches complete. Checkpoint deleted.")

    n_corrected_total = int((df["is_fixed"] == 1).sum())
    print(f"LLM correction complete: {n_corrected_total}/{len(error_df)} error rows corrected.")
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
    n_error_rows = int((result_df["is_correct"] == 0).sum())

    # is_correct=0 の行のみ（corrector が実際に処理する行）
    error_df = result_df[result_df["is_correct"] == 0]

    y_true_if = error_df["is_fixed_true"].tolist()
    y_pred_if = error_df["is_fixed_pred"].tolist()

    construction_acc = float(error_df["construction_exact_match"].mean())

    return {
        "n_total": n_total,
        "n_rule_errors": n_rule_errors,
        "n_error_rows": n_error_rows,
        "is_fixed": _binary_metrics(y_true_if, y_pred_if, positive_class),
        "construction_exact_match": construction_acc,
    }


def print_metrics(metrics: MetricsDict, positive_class: int) -> None:
    sep = "-" * 55

    def _row(label: str, d: SubMetrics) -> None:
        print(
            f"  {label:<26}  acc={d['accuracy']:.4f}  prec={d['precision']:.4f}"
            f"  rec={d['recall']:.4f}  f1={d['f1']:.4f}"
        )

    print(sep)
    print(f"Evaluation Results  |  positive_class={positive_class}")
    print(sep)
    print(f"  Total rows:    {metrics['n_total']}")
    print(f"  Rule errors:   {metrics['n_rule_errors']}  (WhitelistOblRuleBasedDetector)")
    print(f"  Error rows:    {metrics['n_error_rows']}  (is_correct=0, processed by corrector)")
    print(sep)
    _row("is_fixed (error rows)", metrics["is_fixed"])  # type: ignore[arg-type]
    print(f"  {'construction_exact_match':<26}  acc={metrics['construction_exact_match']:.4f}")
    print(sep)


def save_results(result_df: pd.DataFrame, metrics: MetricsDict, config: EvalConfig) -> Path:
    config.output_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = config.output_filename or ts

    results_path = config.output_dir / f"{stem}_results.csv"
    metrics_path = config.output_dir / f"{stem}_metrics.json"

    result_df[
        [
            "verb",
            "construction_input",
            "construction_pred",
            "construction_gt",
            "sentence",
            "_is_rule_error",
            "is_fixed_true",
            "is_fixed_pred",
            "is_fixed_match",
            "construction_exact_match",
        ]
    ].to_csv(results_path, index=False)

    metrics_path.write_text(
        json.dumps(
            {
                **{k: v for k, v in metrics.items() if k not in ("is_fixed", "construction_exact_match")},
                "is_fixed": metrics["is_fixed"],
                "construction_exact_match": metrics["construction_exact_match"],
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

    print(f"Loaded {len(input_df)} rows.  is_fixed distribution: {gt_df['is_fixed'].value_counts().to_dict()}")

    print("\nBuilding indexed columns...")
    input_df = build_indexed_columns(input_df)

    print("\nRunning pipeline (WhitelistOblRuleBasedDetector → PseudoLLMErrorDetector → LLM correction)...")
    print(f"Model: {config.model}  |  Batch size: {config.batch_size}\n")
    result_df = run_pipeline(input_df, gt_df, config)

    result_df["construction_input"] = input_df["construction"].values
    result_df["construction_pred"] = result_df["construction"]
    result_df["construction_gt"] = gt_df["construction"].values
    result_df["is_fixed_true"] = gt_df["is_fixed"].values
    result_df["is_fixed_pred"] = result_df["is_fixed"]
    result_df["is_fixed_match"] = result_df["is_fixed_true"] == result_df["is_fixed_pred"]

    error_mask = result_df["is_correct"] == 0
    result_df["construction_exact_match"] = pd.NA
    result_df.loc[error_mask, "construction_exact_match"] = (
        result_df.loc[error_mask, "construction_pred"] == result_df.loc[error_mask, "construction_gt"]
    ).astype(int)

    metrics = compute_metrics(result_df, config.positive_class)
    print_metrics(metrics, config.positive_class)
    save_results(result_df, metrics, config)

    partial_path = _partial_results_path(config)
    if partial_path.exists():
        partial_path.unlink()
        print(f"Partial results deleted (final results saved): {partial_path.name}")


if __name__ == "__main__":
    main()

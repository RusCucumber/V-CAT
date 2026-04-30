"""LLM evaluation script for VSF extraction cleaning quality assessment.

Evaluates how well an ollama model cleans verb subcategorization frame (VSF)
extraction errors using few-shot prompting and batch CSV processing.

Usage:
    uv run python scripts/val_eval_dataset_for_llm_cleaning/evaluate_llm.py [OPTIONS]
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

import httpx
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

SplitName = Literal["val", "eval"]

_OLLAMA_CHAT_PATH = "/api/chat"

# Columns required in --data-path (LLM input)
_INPUT_COLS = {"verb", "construction", "tokens", "sentence"}
# Columns required in --ground-truth-path
_GT_COLS = {"verb", "construction", "tokens", "sentence", "is_correct", "is_fixed"}

# Columns sent to the LLM as CSV (annotation_system_prompt.md format)
_LLM_INPUT_COLS = [
    "verb",
    "construction",
    "tokens",
    "token_ids",
    "sentence",
    "sentence_tokens",
    "sentence_token_ids",
    "txt_file",
]


@dataclass
class EvalConfig:
    data_path: Path
    ground_truth_path: Path
    system_prompt_path: Path
    output_dir: Path
    split_target: SplitName
    train_n_per_class: int
    val_n_per_class: int
    positive_class: int
    batch_size: int
    model: str
    ollama_url: str
    seed: int
    max_retries: int
    output_filename: str | None


@dataclass
class SplitDatasets:
    train: pd.DataFrame
    val: pd.DataFrame
    eval: pd.DataFrame


@dataclass
class PredictionRecord:
    verb: str
    construction: str
    tokens_raw: str
    sentence: str
    split: SplitName
    is_correct_true: int
    is_fixed_true: int
    is_correct_pred: int | None
    is_fixed_pred: int | None
    llm_construction: str | None
    is_parse_error: bool
    llm_raw_output: str
    is_correct_match: bool | None
    is_fixed_match: bool | None
    row_exact_match: bool | None  # is_correct AND is_fixed both match


def parse_args() -> EvalConfig:
    parser = argparse.ArgumentParser(
        description="Evaluate LLM cleaning of VSF extractions.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=Path("data/processed/initial_prompt_output.csv"),
        help="Input CSV for LLM inference (verb construction extractions).",
    )
    parser.add_argument(
        "--ground-truth-path",
        type=Path,
        required=True,
        help="CSV with is_correct and is_fixed ground truth labels.",
    )
    parser.add_argument(
        "--system-prompt-path",
        type=Path,
        default=Path("src/prompts/annotation_system_prompt.md"),
        help="Path to the system prompt markdown file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed/val_eval_results/"),
    )
    parser.add_argument("--split-target", choices=["val", "eval"], default="val")
    parser.add_argument("--train-n-per-class", type=int, default=5)
    parser.add_argument("--val-n-per-class", type=int, default=200)
    parser.add_argument("--positive-class", type=int, choices=[0, 1], default=1)
    parser.add_argument("--batch-size", type=int, default=5, help="Rows per LLM call.")
    parser.add_argument("--model", type=str, default="qwen3.5:9b")
    parser.add_argument("--ollama-url", type=str, default="http://localhost:11434")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--output-filename", type=str, default=None)
    args = parser.parse_args()
    return EvalConfig(
        data_path=args.data_path,
        ground_truth_path=args.ground_truth_path,
        system_prompt_path=args.system_prompt_path,
        output_dir=args.output_dir,
        split_target=args.split_target,
        train_n_per_class=args.train_n_per_class,
        val_n_per_class=args.val_n_per_class,
        positive_class=args.positive_class,
        batch_size=args.batch_size,
        model=args.model,
        ollama_url=args.ollama_url,
        seed=args.seed,
        max_retries=args.max_retries,
        output_filename=args.output_filename,
    )


def load_system_prompt(path: Path) -> str:
    if not path.exists():
        raise FileNotFoundError(f"System prompt not found: {path}")
    return path.read_text(encoding="utf-8")


def _normalize_duplicate_col(df: pd.DataFrame) -> pd.DataFrame:
    """Rename duplicate 'construction' column (col index 7, actually txt_file) if present."""
    cols = list(df.columns)
    seen: dict[str, int] = {}
    renamed: list[str] = []
    for col in cols:
        if col in seen:
            seen[col] += 1
            renamed.append(f"{col}.{seen[col]}")
        else:
            seen[col] = 0
            renamed.append(col)
    df = df.copy()
    df.columns = renamed
    if "construction.1" in df.columns:
        df = df.rename(columns={"construction.1": "txt_file"})
    return df


def load_input_dataset(data_path: Path) -> pd.DataFrame:
    """Load input CSV for LLM inference. Ground truth labels are not required."""
    if not data_path.exists():
        raise FileNotFoundError(f"Input dataset not found: {data_path}")
    df = pd.read_csv(data_path, header=0)
    df = _normalize_duplicate_col(df)
    missing = _INPUT_COLS - set(df.columns)
    if missing:
        raise ValueError(f"Input dataset missing required columns: {missing}")
    return df


def load_ground_truth(gt_path: Path) -> pd.DataFrame:
    """Load ground truth CSV with is_correct and is_fixed labels."""
    if not gt_path.exists():
        raise FileNotFoundError(f"Ground truth dataset not found: {gt_path}")
    df = pd.read_csv(gt_path, header=0)
    df = _normalize_duplicate_col(df)
    missing = _GT_COLS - set(df.columns)
    if missing:
        raise ValueError(f"Ground truth dataset missing required columns: {missing}")
    df["is_correct"] = df["is_correct"].astype(int)
    df["is_fixed"] = df["is_fixed"].astype(int)
    return df


def stratified_split(
    input_df: pd.DataFrame,
    gt_df: pd.DataFrame,
    config: EvalConfig,
) -> tuple[SplitDatasets, SplitDatasets]:
    """Split both dataframes using gt_df's is_correct for stratification.

    Both dataframes are aligned by row index. The same shuffle/split indices
    are applied to both.

    Returns:
        Tuple of (input_splits, gt_splits).

    Raises:
        ValueError: If input_df and gt_df have different lengths.
    """
    if len(input_df) != len(gt_df):
        raise ValueError(
            f"Row count mismatch: --data-path has {len(input_df)} rows, --ground-truth-path has {len(gt_df)} rows."
        )

    def _warn_clip(available: int, requested: int, split_name: str, cls: int) -> int:
        if available < requested:
            print(
                f"[WARN] {split_name}: requested {requested}/class for is_correct={cls}, "
                f"only {available} available. Using {available}.",
                file=sys.stderr,
            )
        return min(available, requested)

    # Shuffle both together using a shared index permutation from gt_df
    shuffled_gt = gt_df.sample(frac=1, random_state=config.seed)
    shuffled_idx = shuffled_gt.index
    shuffled_input = input_df.loc[shuffled_idx].reset_index(drop=True)
    shuffled_gt = shuffled_gt.reset_index(drop=True)

    c0_mask = shuffled_gt["is_correct"] == 0
    c1_mask = shuffled_gt["is_correct"] == 1

    gt_c0 = shuffled_gt[c0_mask].reset_index(drop=True)
    gt_c1 = shuffled_gt[c1_mask].reset_index(drop=True)
    in_c0 = shuffled_input[c0_mask.values].reset_index(drop=True)
    in_c1 = shuffled_input[c1_mask.values].reset_index(drop=True)

    train_n0 = _warn_clip(len(gt_c0), config.train_n_per_class, "train", 0)
    train_n1 = _warn_clip(len(gt_c1), config.train_n_per_class, "train", 1)

    rem_gt_c0 = gt_c0.iloc[train_n0:].reset_index(drop=True)
    rem_gt_c1 = gt_c1.iloc[train_n1:].reset_index(drop=True)
    rem_in_c0 = in_c0.iloc[train_n0:].reset_index(drop=True)
    rem_in_c1 = in_c1.iloc[train_n1:].reset_index(drop=True)

    val_n0 = _warn_clip(len(rem_gt_c0), config.val_n_per_class, "val", 0)
    val_n1 = _warn_clip(len(rem_gt_c1), config.val_n_per_class, "val", 1)

    def _concat(*dfs: pd.DataFrame) -> pd.DataFrame:
        return pd.concat(list(dfs)).reset_index(drop=True)

    input_splits = SplitDatasets(
        train=_concat(in_c0.iloc[:train_n0], in_c1.iloc[:train_n1]),
        val=_concat(rem_in_c0.iloc[:val_n0], rem_in_c1.iloc[:val_n1]),
        eval=_concat(rem_in_c0.iloc[val_n0:], rem_in_c1.iloc[val_n1:]),
    )
    gt_splits = SplitDatasets(
        train=_concat(gt_c0.iloc[:train_n0], gt_c1.iloc[:train_n1]),
        val=_concat(rem_gt_c0.iloc[:val_n0], rem_gt_c1.iloc[:val_n1]),
        eval=_concat(rem_gt_c0.iloc[val_n0:], rem_gt_c1.iloc[val_n1:]),
    )
    return input_splits, gt_splits


def _df_to_csv_str(df: pd.DataFrame, cols: list[str]) -> str:
    """Render DataFrame rows as CSV string with only the given columns (if present)."""
    available = [c for c in cols if c in df.columns]
    return df[available].to_csv(index=False)


def _build_few_shot_block(train_input_df: pd.DataFrame, train_gt_df: pd.DataFrame) -> str:
    """Build few-shot CSV examples block for the user message.

    Shows input rows (without labels) and corresponding output rows (with
    is_correct / is_fixed from ground truth). Construction/tokens/token_ids
    are left unchanged because corrected values are not in the ground truth.
    """
    # Build output df: start from input cols, add is_correct/is_fixed from gt
    output_df = train_input_df.copy()
    output_df["is_correct"] = train_gt_df["is_correct"].values
    output_df["is_fixed"] = train_gt_df["is_fixed"].values

    output_cols = _LLM_INPUT_COLS + ["is_correct", "is_fixed"]
    input_csv = _df_to_csv_str(train_input_df, _LLM_INPUT_COLS)
    output_csv = _df_to_csv_str(output_df, output_cols)

    return f"Input:\n{input_csv}\nOutput:\n{output_csv}"


def build_batch_messages(
    train_input_df: pd.DataFrame,
    train_gt_df: pd.DataFrame,
    batch_input_df: pd.DataFrame,
    system_prompt: str,
) -> list[dict[str, str]]:
    """Build ollama messages for a batch of rows.

    Structure:
      system: annotation_system_prompt.md content
      user:   [optional few-shot block] + batch CSV to clean
    """
    batch_csv = _df_to_csv_str(batch_input_df, _LLM_INPUT_COLS)
    user_parts: list[str] = []

    if len(train_input_df) > 0:
        few_shot = _build_few_shot_block(train_input_df, train_gt_df)
        user_parts.append(few_shot)
        user_parts.append("---")

    user_parts.append(f"Now clean the following:\n\n{batch_csv}")
    user_content = "\n\n".join(user_parts)

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]


def _parse_csv_output(raw: str, n_expected: int) -> pd.DataFrame | None:
    """Parse CSV from LLM response and return a DataFrame with exactly n_expected rows.

    Tries three strategies in order:
    1. Extract content from a ```csv ... ``` code block.
    2. Parse the raw string directly as CSV.
    3. Return None (all strategies failed or row count mismatch).

    Args:
        raw: Raw LLM response string.
        n_expected: Expected number of data rows (excluding header).

    Returns:
        DataFrame with at least is_correct and is_fixed columns, or None on failure.
    """

    def _try_parse(text: str) -> pd.DataFrame | None:
        try:
            df = pd.read_csv(io.StringIO(text.strip()))
            required = {"is_correct", "is_fixed"}
            if not required.issubset(df.columns):
                return None
            if len(df) != n_expected:
                return None
            df["is_correct"] = df["is_correct"].astype(int)
            df["is_fixed"] = df["is_fixed"].astype(int)
            return df
        except Exception:
            return None

    # Strategy 1: code block
    m = re.search(r"```(?:csv)?\s*\n(.*?)```", raw, re.DOTALL)
    if m:
        result = _try_parse(m.group(1))
        if result is not None:
            return result

    # Strategy 2: raw text as CSV
    return _try_parse(raw)


def call_ollama_batch(
    messages: list[dict[str, str]],
    n_expected: int,
    config: EvalConfig,
) -> tuple[str, pd.DataFrame | None, bool]:
    """Call ollama REST API for a batch and parse the CSV response.

    Returns:
        (raw_output, parsed_df, is_parse_error)
        parsed_df is None when all retries are exhausted.
    """
    payload = {
        "model": config.model,
        "messages": messages,
        "think": False,
        "stream": False,
        "options": {"temperature": 0},
    }
    raw = ""
    for attempt in range(config.max_retries + 1):
        resp = httpx.post(
            f"{config.ollama_url}{_OLLAMA_CHAT_PATH}",
            json=payload,
            timeout=300.0,
        )
        resp.raise_for_status()
        raw = resp.json().get("message", {}).get("content", "")
        parsed = _parse_csv_output(raw, n_expected)
        if parsed is not None:
            return raw, parsed, False
        if attempt < config.max_retries:
            n = f"{attempt + 1}/{config.max_retries + 1}"
            print(f"  [WARN] CSV parse failed (attempt {n}), retrying...", file=sys.stderr)
    return raw, None, True


def run_inference(
    target_input_df: pd.DataFrame,
    target_gt_df: pd.DataFrame,
    train_input_df: pd.DataFrame,
    train_gt_df: pd.DataFrame,
    split_name: SplitName,
    system_prompt: str,
    config: EvalConfig,
) -> list[PredictionRecord]:
    """Run batch LLM inference over target rows, comparing output against ground truth."""
    records: list[PredictionRecord] = []
    total = len(target_input_df)
    n_batches = (total + config.batch_size - 1) // config.batch_size

    for batch_idx in range(n_batches):
        start = batch_idx * config.batch_size
        end = min(start + config.batch_size, total)
        batch_input = target_input_df.iloc[start:end].reset_index(drop=True)
        batch_gt = target_gt_df.iloc[start:end].reset_index(drop=True)
        n = len(batch_input)

        print(f"[batch {batch_idx + 1}/{n_batches}] rows {start + 1}–{end} / {total}")

        messages = build_batch_messages(train_input_df, train_gt_df, batch_input, system_prompt)
        raw, parsed_df, is_err = call_ollama_batch(messages, n, config)

        for i in range(n):
            row_input = batch_input.iloc[i]
            row_gt = batch_gt.iloc[i]
            is_correct_true = int(row_gt["is_correct"])
            is_fixed_true = int(row_gt["is_fixed"])

            if is_err or parsed_df is None:
                records.append(
                    PredictionRecord(
                        verb=str(row_input["verb"]),
                        construction=str(row_input["construction"]),
                        tokens_raw=str(row_input["tokens"]),
                        sentence=str(row_input["sentence"]),
                        split=split_name,
                        is_correct_true=is_correct_true,
                        is_fixed_true=is_fixed_true,
                        is_correct_pred=None,
                        is_fixed_pred=None,
                        llm_construction=None,
                        is_parse_error=True,
                        llm_raw_output=raw,
                        is_correct_match=None,
                        is_fixed_match=None,
                        row_exact_match=None,
                    )
                )
            else:
                row_pred = parsed_df.iloc[i]
                is_correct_pred = int(row_pred["is_correct"])
                is_fixed_pred = int(row_pred["is_fixed"])
                llm_construction = str(row_pred["construction"]) if "construction" in row_pred.index else None
                is_correct_match = is_correct_pred == is_correct_true
                is_fixed_match = is_fixed_pred == is_fixed_true
                row_exact_match = is_correct_match and is_fixed_match
                records.append(
                    PredictionRecord(
                        verb=str(row_input["verb"]),
                        construction=str(row_input["construction"]),
                        tokens_raw=str(row_input["tokens"]),
                        sentence=str(row_input["sentence"]),
                        split=split_name,
                        is_correct_true=is_correct_true,
                        is_fixed_true=is_fixed_true,
                        is_correct_pred=is_correct_pred,
                        is_fixed_pred=is_fixed_pred,
                        llm_construction=llm_construction,
                        is_parse_error=False,
                        llm_raw_output=raw,
                        is_correct_match=is_correct_match,
                        is_fixed_match=is_fixed_match,
                        row_exact_match=row_exact_match,
                    )
                )
    return records


def _binary_metrics(y_true: list[int], y_pred: list[int], pos_label: int) -> dict[str, float]:
    acc = float(accuracy_score(y_true, y_pred))
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, pos_label=pos_label, average="binary", zero_division=0
    )
    return {"accuracy": acc, "precision": float(prec), "recall": float(rec), "f1": float(f1)}


MetricsDict = dict[str, float | int | dict[str, float]]


def compute_metrics(records: list[PredictionRecord], positive_class: int) -> MetricsDict:
    valid = [r for r in records if not r.is_parse_error]
    n_total = len(records)
    n_err = sum(1 for r in records if r.is_parse_error)
    n_evaluated = len(valid)

    empty: dict[str, float] = {
        "accuracy": float("nan"),
        "precision": float("nan"),
        "recall": float("nan"),
        "f1": float("nan"),
    }
    if n_evaluated == 0:
        return {
            "n_total": n_total,
            "n_evaluated": 0,
            "n_parse_errors": n_err,
            "is_correct": empty,
            "is_fixed": empty,
            "row_exact_match": empty,
        }

    y_true_ic = [r.is_correct_true for r in valid]
    y_pred_ic = [int(r.is_correct_pred) for r in valid]  # type: ignore[arg-type]
    y_true_if = [r.is_fixed_true for r in valid]
    y_pred_if = [int(r.is_fixed_pred) for r in valid]  # type: ignore[arg-type]
    # row_exact_match as binary: 1 = both match, 0 = at least one differs
    y_true_rem = [1] * n_evaluated
    y_pred_rem = [int(r.row_exact_match) for r in valid]  # type: ignore[arg-type]

    return {
        "n_total": n_total,
        "n_evaluated": n_evaluated,
        "n_parse_errors": n_err,
        "is_correct": _binary_metrics(y_true_ic, y_pred_ic, positive_class),
        "is_fixed": _binary_metrics(y_true_if, y_pred_if, positive_class),
        "row_exact_match": _binary_metrics(y_true_rem, y_pred_rem, 1),
    }


def print_metrics(metrics: MetricsDict, positive_class: int, split_name: str) -> None:
    sep = "-" * 55

    def _row(label: str, d: dict[str, float]) -> None:
        print(
            f"  {label:<18}  acc={d['accuracy']:.4f}  prec={d['precision']:.4f}"
            f"  rec={d['recall']:.4f}  f1={d['f1']:.4f}"
        )

    print(sep)
    print(f"Evaluation Results — split: {split_name}  |  positive_class={positive_class}")
    print(sep)
    print(f"  Total rows:    {metrics['n_total']}")
    print(f"  Evaluated:     {metrics['n_evaluated']}")
    print(f"  Parse errors:  {metrics['n_parse_errors']}")
    print(sep)
    _row("is_correct", metrics["is_correct"])  # type: ignore[arg-type]
    _row("is_fixed", metrics["is_fixed"])  # type: ignore[arg-type]
    _row("row_exact_match", metrics["row_exact_match"])  # type: ignore[arg-type]
    print(sep)


def save_results(
    records: list[PredictionRecord],
    metrics: MetricsDict,
    config: EvalConfig,
) -> Path:
    config.output_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = config.output_filename or f"{ts}_{config.split_target}"

    results_path = config.output_dir / f"{stem}_results.csv"
    metrics_path = config.output_dir / f"{stem}_metrics.json"

    pd.DataFrame(
        [
            {
                "verb": r.verb,
                "construction": r.construction,
                "tokens": r.tokens_raw,
                "sentence": r.sentence,
                "split": r.split,
                "is_correct_true": r.is_correct_true,
                "is_fixed_true": r.is_fixed_true,
                "is_correct_pred": r.is_correct_pred,
                "is_fixed_pred": r.is_fixed_pred,
                "llm_construction": r.llm_construction,
                "is_parse_error": r.is_parse_error,
                "is_correct_match": r.is_correct_match,
                "is_fixed_match": r.is_fixed_match,
                "row_exact_match": r.row_exact_match,
                "llm_raw_output": r.llm_raw_output,
            }
            for r in records
        ]
    ).to_csv(results_path, index=False)

    metrics_path.write_text(
        json.dumps(
            {
                **{k: v for k, v in metrics.items() if k not in ("is_correct", "is_fixed", "row_exact_match")},
                "is_correct": metrics["is_correct"],
                "is_fixed": metrics["is_fixed"],
                "row_exact_match": metrics["row_exact_match"],
                "model": config.model,
                "ollama_url": config.ollama_url,
                "split_target": config.split_target,
                "positive_class": config.positive_class,
                "seed": config.seed,
                "batch_size": config.batch_size,
                "train_n_per_class": config.train_n_per_class,
            },
            indent=2,
        )
    )
    print(f"Results saved to: {results_path}")
    print(f"Metrics saved to: {metrics_path}")
    return results_path


def main() -> None:
    config = parse_args()

    system_prompt = load_system_prompt(config.system_prompt_path)
    print(f"System prompt loaded from: {config.system_prompt_path}")

    print(f"Loading input dataset from: {config.data_path}")
    input_df = load_input_dataset(config.data_path)
    print(f"Loading ground truth from:  {config.ground_truth_path}")
    gt_df = load_ground_truth(config.ground_truth_path)
    print(f"Loaded {len(input_df)} rows.  is_correct distribution: {gt_df['is_correct'].value_counts().to_dict()}")

    print("Splitting dataset...")
    input_splits, gt_splits = stratified_split(input_df, gt_df, config)
    print(f"  train: {len(input_splits.train)} rows")
    print(f"  val:   {len(input_splits.val)} rows")
    print(f"  eval:  {len(input_splits.eval)} rows")

    if config.split_target == "val":
        target_input, target_gt = input_splits.val, gt_splits.val
    else:
        target_input, target_gt = input_splits.eval, gt_splits.eval
    split_name: SplitName = config.split_target  # type: ignore[assignment]

    print(f"\nRunning inference on '{config.split_target}' split ({len(target_input)} rows)...")
    print(f"Model: {config.model}  |  Batch size: {config.batch_size}  |  Few-shot rows: {len(input_splits.train)}\n")

    records = run_inference(
        target_input,
        target_gt,
        input_splits.train,
        gt_splits.train,
        split_name,
        system_prompt,
        config,
    )
    metrics = compute_metrics(records, config.positive_class)
    print_metrics(metrics, config.positive_class, config.split_target)
    save_results(records, metrics, config)


if __name__ == "__main__":
    main()

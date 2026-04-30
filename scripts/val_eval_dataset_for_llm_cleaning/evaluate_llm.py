"""LLM evaluation script for VSF extraction cleaning quality assessment.

Evaluates how well an ollama model cleans verb subcategorization frame (VSF)
extraction errors using few-shot prompting.

Usage:
    uv run python scripts/val_eval_dataset_for_llm_cleaning/evaluate_llm.py [OPTIONS]
"""

from __future__ import annotations

import argparse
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

_SYSTEM_PROMPT = """\
You are an expert linguist specializing in English syntax and verb subcategorization frames (VSFs).
A rule-based dependency parser has extracted verb constructions from sentences. Some extractions are \
correct; others contain errors (wrong construction type, spurious tokens, missed arguments, etc.).

Your task: Given a verb, its extracted construction, the extracted tokens, and the source sentence, \
determine whether the extraction is correct.

Respond ONLY with a JSON object in this exact format, with no other text:
{"is_correct": 0}  or  {"is_correct": 1}

Where:
  1 = the extraction correctly identifies the verb's subcategorization frame in this sentence
  0 = the extraction is incorrect (wrong frame type, wrong tokens, or spurious extraction)
"""

_EXPECTED_COLS = {"verb", "construction", "tokens", "sentence", "is_correct"}


_OLLAMA_CHAT_PATH = "/api/chat"


@dataclass
class EvalConfig:
    data_path: Path
    output_dir: Path
    split_target: SplitName
    train_n_per_class: int
    val_n_per_class: int
    positive_class: int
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
    is_correct_pred: int | None
    is_parse_error: bool
    llm_raw_output: str
    match: bool | None


def parse_args() -> EvalConfig:
    parser = argparse.ArgumentParser(
        description="Evaluate LLM cleaning of VSF extractions.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=Path("data/processed/initial_prompt_output.csv"),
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
    parser.add_argument("--model", type=str, default="qwen3.5:9b")
    parser.add_argument("--ollama-url", type=str, default="http://localhost:11434")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--output-filename", type=str, default=None)
    args = parser.parse_args()
    return EvalConfig(
        data_path=args.data_path,
        output_dir=args.output_dir,
        split_target=args.split_target,
        train_n_per_class=args.train_n_per_class,
        val_n_per_class=args.val_n_per_class,
        positive_class=args.positive_class,
        model=args.model,
        ollama_url=args.ollama_url,
        seed=args.seed,
        max_retries=args.max_retries,
        output_filename=args.output_filename,
    )


def load_dataset(data_path: Path) -> pd.DataFrame:
    """Load annotated VSF CSV, rename the duplicate 'construction' column to 'txt_file'."""
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    df = pd.read_csv(data_path, header=0)

    # The raw CSV has a duplicate 'construction' header at column 7 (actually the source txt file).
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
    df.columns = renamed
    if "construction.1" in df.columns:
        df = df.rename(columns={"construction.1": "txt_file"})

    missing = _EXPECTED_COLS - set(df.columns)
    if missing:
        raise ValueError(f"Dataset missing required columns: {missing}")

    df["is_correct"] = df["is_correct"].astype(int)
    return df


def stratified_split(df: pd.DataFrame, config: EvalConfig) -> SplitDatasets:
    """Split into train/val/eval with stratification on is_correct."""

    def _warn_clip(available: int, requested: int, split_name: str, cls: int) -> int:
        if available < requested:
            print(
                f"[WARN] {split_name}: requested {requested}/class for is_correct={cls}, "
                f"only {available} available. Using {available}.",
                file=sys.stderr,
            )
        return min(available, requested)

    shuffled = df.sample(frac=1, random_state=config.seed).reset_index(drop=True)
    c0 = shuffled[shuffled["is_correct"] == 0].reset_index(drop=True)
    c1 = shuffled[shuffled["is_correct"] == 1].reset_index(drop=True)

    train_n0 = _warn_clip(len(c0), config.train_n_per_class, "train", 0)
    train_n1 = _warn_clip(len(c1), config.train_n_per_class, "train", 1)
    train = pd.concat([c0.iloc[:train_n0], c1.iloc[:train_n1]]).reset_index(drop=True)

    rem0, rem1 = c0.iloc[train_n0:].reset_index(drop=True), c1.iloc[train_n1:].reset_index(drop=True)
    val_n0 = _warn_clip(len(rem0), config.val_n_per_class, "val", 0)
    val_n1 = _warn_clip(len(rem1), config.val_n_per_class, "val", 1)
    val = pd.concat([rem0.iloc[:val_n0], rem1.iloc[:val_n1]]).reset_index(drop=True)

    eval_df = pd.concat([rem0.iloc[val_n0:], rem1.iloc[val_n1:]]).reset_index(drop=True)

    return SplitDatasets(train=train, val=val, eval=eval_df)


def _format_example(row: pd.Series, label: int | None = None) -> str:
    block = (
        f"Verb: {row['verb']}\n"
        f"Construction: {row['construction']}\n"
        f"Extracted tokens: {row['tokens']}\n"
        f"Sentence: {row['sentence']}"
    )
    if label is not None:
        block += f'\nAnswer: {{"is_correct": {label}}}'
    return block


def build_messages(train_df: pd.DataFrame, query_row: pd.Series) -> list[dict[str, str]]:
    """Build ollama messages with interleaved few-shot examples followed by the query."""
    c1 = train_df[train_df["is_correct"] == 1].to_dict("records")
    c0 = train_df[train_df["is_correct"] == 0].to_dict("records")
    interleaved: list[dict] = []
    for a, b in zip(c1, c0):
        interleaved.extend([a, b])
    for extra in c1[len(c0) :] + c0[len(c1) :]:
        interleaved.append(extra)

    examples = "\n\n---\n\n".join(_format_example(pd.Series(r), label=r["is_correct"]) for r in interleaved)
    user_content = examples + "\n\n---\n\nNow classify the following:\n\n"
    user_content += _format_example(query_row)
    user_content += "\n\nAnswer:"

    return [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def _parse_is_correct(raw: str) -> int | None:
    stripped = raw.strip()
    # Strategy 1: direct json parse
    try:
        obj = json.loads(stripped)
        val = obj.get("is_correct")
        if val in (0, 1):
            return int(val)
    except (json.JSONDecodeError, AttributeError):
        pass
    # Strategy 2: first JSON block
    m = re.search(r"\{[^{}]*\}", stripped, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group())
            val = obj.get("is_correct")
            if val in (0, 1):
                return int(val)
        except (json.JSONDecodeError, AttributeError):
            pass
    # Strategy 3: bare key-value
    m = re.search(r'"?is_correct"?\s*[:=]\s*([01])', stripped)
    if m:
        return int(m.group(1))
    return None


def call_ollama(messages: list[dict[str, str]], config: EvalConfig) -> tuple[str, int | None, bool]:
    """Call ollama REST API with retries on parse failure. Returns (raw, pred, is_parse_error).

    Uses httpx directly so that the `think` parameter (unsupported in older ollama SDK versions)
    can be passed in the JSON payload to disable chain-of-thought reasoning.
    """
    raw = ""
    payload = {
        "model": config.model,
        "messages": messages,
        "think": False,
        "stream": False,
        "options": {"temperature": 0},
    }
    for attempt in range(config.max_retries + 1):
        resp = httpx.post(
            f"{config.ollama_url}{_OLLAMA_CHAT_PATH}",
            json=payload,
            timeout=120.0,
        )
        resp.raise_for_status()
        raw = resp.json().get("message", {}).get("content", "")
        pred = _parse_is_correct(raw)
        if pred is not None:
            return raw, pred, False
        if attempt < config.max_retries:
            n = f"{attempt + 1}/{config.max_retries + 1}"
            print(f"  [WARN] parse failed (attempt {n}), retrying...", file=sys.stderr)
    return raw, None, True


def run_inference(
    target_df: pd.DataFrame,
    train_df: pd.DataFrame,
    split_name: SplitName,
    config: EvalConfig,
) -> list[PredictionRecord]:
    records: list[PredictionRecord] = []
    total = len(target_df)
    for i, (_, row) in enumerate(target_df.iterrows(), 1):
        print(f"[{i}/{total}] verb={row['verb']!r}  construction={row['construction']!r}")
        messages = build_messages(train_df, row)
        raw, pred, is_err = call_ollama(messages, config)
        match: bool | None = (pred == int(row["is_correct"])) if pred is not None else None
        records.append(
            PredictionRecord(
                verb=str(row["verb"]),
                construction=str(row["construction"]),
                tokens_raw=str(row["tokens"]),
                sentence=str(row["sentence"]),
                split=split_name,
                is_correct_true=int(row["is_correct"]),
                is_correct_pred=pred,
                is_parse_error=is_err,
                llm_raw_output=raw,
                match=match,
            )
        )
    return records


def compute_metrics(records: list[PredictionRecord], positive_class: int) -> dict[str, float | int]:
    valid = [r for r in records if not r.is_parse_error]
    n_total = len(records)
    n_err = sum(1 for r in records if r.is_parse_error)
    n_evaluated = len(valid)

    if n_evaluated == 0:
        return {
            "n_total": n_total,
            "n_evaluated": 0,
            "n_parse_errors": n_err,
            "accuracy": float("nan"),
            "precision": float("nan"),
            "recall": float("nan"),
            "f1": float("nan"),
        }

    y_true = [r.is_correct_true for r in valid]
    # is_correct_pred is always int (not None) for records where is_parse_error=False
    y_pred = [int(r.is_correct_pred) for r in valid]  # type: ignore[arg-type]

    acc = float(accuracy_score(y_true, y_pred))
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, pos_label=positive_class, average="binary", zero_division=0
    )
    return {
        "n_total": n_total,
        "n_evaluated": n_evaluated,
        "n_parse_errors": n_err,
        "accuracy": acc,
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
    }


def print_metrics(metrics: dict[str, float | int], positive_class: int, split_name: str) -> None:
    sep = "-" * 50
    print(sep)
    print(f"Evaluation Results — split: {split_name}")
    print(sep)
    print(f"  Total rows:    {metrics['n_total']}")
    print(f"  Evaluated:     {metrics['n_evaluated']}")
    print(f"  Parse errors:  {metrics['n_parse_errors']}")
    print(sep)
    print(f"  Positive class: is_correct={positive_class}")
    print(f"  Accuracy:      {metrics['accuracy']:.4f}")
    print(f"  Precision:     {metrics['precision']:.4f}")
    print(f"  Recall:        {metrics['recall']:.4f}")
    print(f"  F1:            {metrics['f1']:.4f}")
    print(sep)


def save_results(
    records: list[PredictionRecord],
    metrics: dict[str, float | int],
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
                "is_correct_pred": r.is_correct_pred,
                "is_parse_error": r.is_parse_error,
                "match": r.match,
                "llm_raw_output": r.llm_raw_output,
            }
            for r in records
        ]
    ).to_csv(results_path, index=False)

    metrics_path.write_text(
        json.dumps(
            {
                **metrics,
                "model": config.model,
                "ollama_url": config.ollama_url,
                "split_target": config.split_target,
                "positive_class": config.positive_class,
                "seed": config.seed,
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

    print(f"Loading dataset from: {config.data_path}")
    df = load_dataset(config.data_path)
    print(f"Loaded {len(df)} rows.  is_correct distribution: {df['is_correct'].value_counts().to_dict()}")

    print("Splitting dataset...")
    splits = stratified_split(df, config)
    print(f"  train: {len(splits.train)} rows")
    print(f"  val:   {len(splits.val)} rows")
    print(f"  eval:  {len(splits.eval)} rows")

    target_df = splits.val if config.split_target == "val" else splits.eval
    split_name: SplitName = config.split_target  # type: ignore[assignment]

    print(f"\nRunning inference on '{config.split_target}' split ({len(target_df)} rows)...")
    print(f"Model: {config.model}  |  Few-shot examples: {len(splits.train)}\n")

    records = run_inference(target_df, splits.train, split_name, config)
    metrics = compute_metrics(records, config.positive_class)
    print_metrics(metrics, config.positive_class, config.split_target)
    save_results(records, metrics, config)


if __name__ == "__main__":
    main()

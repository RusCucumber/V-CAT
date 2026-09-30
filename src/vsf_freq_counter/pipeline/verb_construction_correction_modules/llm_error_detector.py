from __future__ import annotations

import json
import re
import sys
import time
from abc import ABCMeta, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

import httpx
import pandas as pd

_OLLAMA_CHAT_PATH = "/api/chat"


@dataclass
class OllamaDetectionConfig:
    url: str = "http://localhost:11434"
    model: str = "qwen3.5:9b"
    temperature: float = 0.7
    top_p: float = 0.8
    top_k: int = 20
    min_p: float = 0.0
    presence_penalty: float = 1.5
    repetition_penalty: float = 1.0
    max_retries: int = 2
    timeout: float = 300.0
    batch_size: int = 5
    system_prompt_path: Path = field(default_factory=lambda: Path("src/prompts/error_detection_system_prompt.md"))


def _parse_json_results(raw: str, n_expected: int) -> list[int] | None:
    """JSON レスポンスから results リストを抽出・検証する。

    コードブロック形式（```json ... ```）を優先してパースし、失敗時は raw 全体をパースする。
    長さ・値域（0 または 1）を検証し、不正な場合は None を返す。
    """
    m = re.search(r"```json\s*(.*?)```", raw, re.DOTALL)
    text = m.group(1) if m else raw

    try:
        data = json.loads(text)
    except Exception:
        return None

    results = data.get("results") if isinstance(data, dict) else None
    if not isinstance(results, list):
        return None
    if len(results) != n_expected:
        return None
    if not all(v in (0, 1) for v in results):
        return None
    return [int(v) for v in results]


class LLMErrorDetector(metaclass=ABCMeta):
    # detect() が indexed_token / indexed_sentence_token 列を参照するか。
    # False の場合、前処理は検出後に is_correct == 0 の行だけ indexed 列を構築する（遅延 parse）。
    requires_indexed_columns: bool = True

    @abstractmethod
    def detect(self, df: pd.DataFrame) -> pd.DataFrame:
        """各行に 'is_correct' 列（int: 0 or 1）を追加した DataFrame を返す。"""
        ...

    def __call__(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.detect(df)


class OllamaLLMErrorDetector(LLMErrorDetector):
    def __init__(self, config: OllamaDetectionConfig) -> None:
        self._config = config
        self._system_prompt = config.system_prompt_path.read_text(encoding="utf-8")

    def detect(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["is_correct"] = 0

        valid_mask = ~df["_is_rule_error"]
        if not valid_mask.any():
            return df

        valid_df = df.loc[valid_mask]
        total = len(valid_df)
        n_batches = (total + self._config.batch_size - 1) // self._config.batch_size

        for batch_idx in range(n_batches):
            start = batch_idx * self._config.batch_size
            end = min(start + self._config.batch_size, total)
            batch = valid_df.iloc[start:end]
            n = len(batch)

            print(f"[2/3] LLM error detection: processing batch {batch_idx + 1}/{n_batches}...")

            messages = self._build_messages(batch)
            results = self._call_with_retry(messages, n)

            for orig_idx, result in zip(batch.index, results):
                df.at[orig_idx, "is_correct"] = result

        n_errors = int((df["is_correct"] == 0).sum())
        print(f"[2/3] LLM error detection: {n_errors} out of {len(df)} rows marked as is_correct=0")
        return df

    def _build_messages(self, batch: pd.DataFrame) -> list[dict[str, str]]:
        rows = []
        for _, row in batch.iterrows():
            rows.append(
                {
                    "verb": row["verb"],
                    "construction": row["construction"],
                    "indexed_token": str(row["indexed_token"]),
                    "indexed_sentence_token": str(row["indexed_sentence_token"]),
                    "sentence": row["sentence"],
                }
            )
        return [
            {"role": "system", "content": self._system_prompt},
            {"role": "user", "content": json.dumps(rows, ensure_ascii=False)},
        ]

    def _call_with_retry(self, messages: list[dict[str, str]], n_expected: int) -> list[int]:
        config = self._config
        payload = {
            "model": config.model,
            "messages": messages,
            "think": False,
            "stream": False,
            "options": {
                "temperature": config.temperature,
                "top_p": config.top_p,
                "top_k": config.top_k,
                "min_p": config.min_p,
                "presence_penalty": config.presence_penalty,
                "repetition_penalty": config.repetition_penalty,
            },
        }
        for attempt in range(config.max_retries + 1):
            try:
                resp = httpx.post(
                    f"{config.url}{_OLLAMA_CHAT_PATH}",
                    json=payload,
                    timeout=config.timeout,
                )
                resp.raise_for_status()
            except (httpx.TimeoutException, httpx.RequestError, httpx.HTTPStatusError) as e:
                if attempt < config.max_retries:
                    n = f"{attempt + 1}/{config.max_retries + 1}"
                    print(f"  [WARN] HTTP error (attempt {n}): {e}, retrying in {2**attempt}s...", file=sys.stderr)
                    time.sleep(2**attempt)
                    continue
                print(f"  [WARN] HTTP error on final attempt: {e}, returning fallback.", file=sys.stderr)
                return [0] * n_expected

            try:
                raw = resp.json().get("message", {}).get("content", "")
            except ValueError:
                raw = ""
            results = _parse_json_results(raw, n_expected)
            if results is not None:
                return results
            if attempt < config.max_retries:
                n = f"{attempt + 1}/{config.max_retries + 1}"
                print(f"  [WARN] JSON parse failed (attempt {n}), retrying in {2**attempt}s...", file=sys.stderr)
                time.sleep(2**attempt)

        return [0] * n_expected


class PseudoLLMErrorDetector(LLMErrorDetector):
    """_is_rule_error 列を反転して is_correct に設定するだけのダミー実装。
    ルールエラーでない行（_is_rule_error=False）を is_correct=1、ルールエラーの行（_is_rule_error=True）を is_correct=0 とする。"""

    requires_indexed_columns = False

    def detect(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["is_correct"] = (~df["_is_rule_error"]).astype(int)
        return df

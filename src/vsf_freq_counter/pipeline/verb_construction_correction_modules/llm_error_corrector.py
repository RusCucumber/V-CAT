from __future__ import annotations

import ast
import io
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
_REQUIRED_CSV_COLUMNS = {"row_id", "construction", "indexed_token"}

_OBL_ELEMENT_RE = re.compile(r"^obl\[([^\]]+)\]$")
_ELEMENT_RE = re.compile(r"[\w:]+(?:\[[^\]]*\])?")
_CORE_ARG_RE = re.compile(r"^ARG\d+$")


def _parse_correction_csv(raw: str, n_expected: int) -> pd.DataFrame | None:
    """LLM が返す row_id, construction, indexed_token の 3 列 CSV を解析・検証する。

    必須列・行数・row_id 連番（0〜N-1）を検証し、row_id でソートした DataFrame を返す。
    検証失敗時は None を返す。
    """

    def _try_parse(text: str) -> pd.DataFrame | None:
        try:
            df = pd.read_csv(io.StringIO(text.strip()))
        except Exception:
            return None

        if not _REQUIRED_CSV_COLUMNS.issubset(df.columns):
            return None
        if len(df) != n_expected:
            return None

        try:
            row_ids = [int(v) for v in df["row_id"]]
        except (ValueError, TypeError):
            return None

        if sorted(row_ids) != list(range(n_expected)):
            return None

        df = df.sort_values("row_id").reset_index(drop=True)
        return df

    m = re.search(r"```(?:csv)?\s*\n(.*?)```", raw, re.DOTALL)
    if m:
        result = _try_parse(m.group(1))
        if result is not None:
            return result

    return _try_parse(raw)


def _convert_indexed_token_str(raw_str: str) -> dict[int, str] | None:
    """indexed_token 文字列を dict[int, str] に変換する。

    JSON キー文字列（{"1": "see"}）も int キーに正規化する。
    変換失敗時は None を返す。
    """
    try:
        d = ast.literal_eval(raw_str)
    except Exception:
        return None

    if not isinstance(d, dict):
        return None

    if not d:
        return {}

    if all(isinstance(k, int) for k in d.keys()):
        return d

    try:
        return {int(k): v for k, v in d.items()}
    except (ValueError, TypeError):
        return None


@dataclass
class OllamaCorrectionConfig:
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
    system_prompt_path: Path = field(default_factory=lambda: Path("src/prompts/error_correction_system_prompt.md"))


def _insert_v_marker(sentence: str, verb_token: str) -> str | None:
    """文中の verb_token の直前に [V] を挿入して返す。見つからなければ None。"""
    pattern = re.compile(r"\b" + re.escape(verb_token) + r"\b", re.IGNORECASE)
    m = pattern.search(sentence)
    if m is None:
        return None
    before = sentence[: m.start()].rstrip()
    after = sentence[m.start() :]
    sep = " " if before else ""
    return f"{before}{sep}[V] {after}".strip()


def _normalize_prep(token: str) -> str:
    """前置詞トークンを正規化する（小文字化、サフィックス除去）。"""
    token = token.strip().lower()
    for sep in ("-", ":", ","):
        if sep in token:
            token = token.split(sep, 1)[0]
    return token


# TODO: 処理を以下のように変更
# 1. 動詞と同じ span に前置詞がある場合 (i.e., word 属性の値に [v] が含まれ、そこに obl が指す前置詞も含まれるとき; e.g., "[v] accuse of raping") → その前置詞は core として残す
# 2. verb-construction で obl が指す名詞・形容詞・動詞が entity group ARG0-4 に属する場合 → その前置詞は core として残す (例: 入力文が I accused him of the crime. のとき、accuse の verb-construction は "v-obj-obl[of]" となり、indexed_token は {1: "accuse", 2: "him", 4: "crime"} である。このとき、of 自体は ARG0-4 のタグが付かないが、of の目的語である crime は ARG0-4 のタグが付くため、of は core として残す。現在の実装では of に ARG0-4 のタグが付与されるかどうかで判定しているため、of 自体にタグが付与されないと obl として削除されてしまう)
# NOTE: 2 のケースは、理想的には BERT SRL のインデックスと、verb-construction のインデックスをアライメントし、文字列一致ではなくインデックスベースで判定するのが望ましい。→ BERT SRL は句読点を直前のトークンに結合する傾向があるが、verb-construction のインデックスは句読点を分割している (i.e., COCA の text のまま); ただし、句読点以外にもトークンに結合される語がある可能性があるため、単純に句読点だけを考慮するのは不十分な可能性。
# 知りたい情報は、indexed_sentence_token ベースで、どの span が ARG0-4 に属するか。これを抽出する補助関数を実装し、上記の 1, 2 に基づいた _is_prep_core_srl の修正を行う
def _is_prep_core_srl(entities: list[dict], prep: str) -> bool:
    """SRL entities 中で prep の最初の語が ARG0-4 に属するかを返す。"""
    for entity in entities:
        first_word = entity.get("word", "").strip().lower().split()[0] if entity.get("word", "").strip() else ""
        if first_word == prep:
            if _CORE_ARG_RE.match(entity.get("entity_group", "")):
                return True
    return False


def _build_pipeline(model: str, device: int) -> object:
    from transformers import pipeline as hf_pipeline  # noqa: PLC0415

    return hf_pipeline("token-classification", model=model, device=device)


class LLMErrorCorrector(metaclass=ABCMeta):
    @abstractmethod
    def correct(self, df: pd.DataFrame) -> pd.DataFrame:
        """is_correct=0 の行を訂正し 'is_fixed' 列（int: 0 or 1）を追加した DataFrame を返す。"""
        ...

    def __call__(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.correct(df)


class OllamaLLMErrorCorrector(LLMErrorCorrector):
    def __init__(self, config: OllamaCorrectionConfig) -> None:
        self._config = config
        self._system_prompt = config.system_prompt_path.read_text(encoding="utf-8")

    def correct(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["is_fixed"] = 0

        error_mask = df["is_correct"] == 0
        if not error_mask.any():
            return df

        error_df = df.loc[error_mask]
        total = len(error_df)
        n_batches = (total + self._config.batch_size - 1) // self._config.batch_size
        n_corrected = 0
        n_fallback = 0

        for batch_idx in range(n_batches):
            start = batch_idx * self._config.batch_size
            end = min(start + self._config.batch_size, total)
            batch = error_df.iloc[start:end]
            n = len(batch)
            batch_orig_indices = list(batch.index)

            print(f"[3/3] LLM error correction: processing batch {batch_idx + 1}/{n_batches}...")

            messages = self._build_messages(batch)
            parsed = self._call_with_retry(messages, n)

            if parsed is None:
                n_fallback += n
                continue

            for _, parsed_row in parsed.iterrows():
                row_id = int(parsed_row["row_id"])
                orig_idx = batch_orig_indices[row_id]
                converted = _convert_indexed_token_str(str(parsed_row["indexed_token"]))
                if converted is None:
                    n_fallback += 1
                else:
                    df.at[orig_idx, "construction"] = parsed_row["construction"]
                    df.at[orig_idx, "indexed_token"] = converted
                    df.at[orig_idx, "is_fixed"] = 1
                    n_corrected += 1

        print(f"[3/3] LLM error correction: {n_corrected} rows corrected. Skipped: {n_fallback} rows (parse error)")
        return df

    def _build_messages(self, batch: pd.DataFrame) -> list[dict[str, object]]:
        rows = []
        for row_id, (_, row) in enumerate(batch.iterrows()):
            rows.append(
                {
                    "row_id": row_id,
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

    def _call_with_retry(self, messages: list[dict[str, object]], n_expected: int) -> pd.DataFrame | None:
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
                return None

            try:
                raw = resp.json().get("message", {}).get("content", "")
            except ValueError:
                raw = ""
            parsed = _parse_correction_csv(raw, n_expected)
            if parsed is not None:
                return parsed
            if attempt < config.max_retries:
                n = f"{attempt + 1}/{config.max_retries + 1}"
                print(f"  [WARN] CSV parse failed (attempt {n}), retrying in {2**attempt}s...", file=sys.stderr)
                time.sleep(2**attempt)
        return None


@dataclass
class BertSrlConfig:
    model: str = "dannashao/bert-base-uncased-finetuned-advanced-srl_arg"
    device: int = -1
    batch_size: int = 8


class BertSrlOblRemover(LLMErrorCorrector):
    def __init__(self, config: BertSrlConfig) -> None:
        self._config = config
        self._pipe = _build_pipeline(config.model, config.device)

    def correct(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["is_fixed"] = 0

        error_mask = df["is_correct"] == 0
        if not error_mask.any():
            return df

        error_df = df.loc[error_mask]
        orig_indices = list(error_df.index)

        marked_sentences: list[str | None] = [
            self._mark_verb(row["sentence"], row["indexed_token"], row["indexed_sentence_token"])
            for _, row in error_df.iterrows()
        ]

        srl_results = self._run_srl_batch(marked_sentences)

        for i, (orig_idx, (_, row)) in enumerate(zip(orig_indices, error_df.iterrows())):
            entities = srl_results[i]
            if entities is None:
                continue
            new_construction = self._apply_srl(str(row["construction"]), entities)
            if new_construction != row["construction"]:
                df.at[orig_idx, "construction"] = new_construction
                df.at[orig_idx, "is_fixed"] = 1

        return df

    def _mark_verb(
        self,
        sentence: str,
        indexed_token: dict[int, str],
        indexed_sentence_token: dict[int, str],
    ) -> str | None:
        verb_idx = min(indexed_token.keys())
        verb_token = indexed_sentence_token.get(verb_idx)
        if verb_token is None:
            return None

        # NOTE: sentence から verb_token を探すのではなく、indexed_sentence_token に [V] を挿入してから sentence を再構築する方法を取る → 複数の同一動詞トークンがあっても正確にマークできる
        return _insert_v_marker(sentence, verb_token)

    def _run_srl_batch(self, marked_sentences: list[str | None]) -> list[list[dict] | None]:
        results: list[list[dict] | None] = [None] * len(marked_sentences)
        valid = [(i, s) for i, s in enumerate(marked_sentences) if s is not None]
        if not valid:
            return results

        valid_indices, valid_sents = zip(*valid)

        for batch_start in range(0, len(valid_sents), self._config.batch_size):
            batch = list(valid_sents[batch_start : batch_start + self._config.batch_size])
            batch_results = self._pipe(batch, aggregation_strategy="simple")
            for j, result in enumerate(batch_results):
                results[valid_indices[batch_start + j]] = result

        return results

    def _apply_srl(self, construction: str, entities: list[dict]) -> str:
        parts = _ELEMENT_RE.findall(construction)
        kept = []
        for part in parts:
            m = _OBL_ELEMENT_RE.match(part)
            if m is None:
                kept.append(part)
            else:
                prep = _normalize_prep(m.group(1))
                if _is_prep_core_srl(entities, prep):
                    kept.append(part)
        return "-".join(kept)

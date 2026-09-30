from __future__ import annotations

import ast
import io
import json
import re
import sys
import time
from abc import ABCMeta, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

_OLLAMA_CHAT_PATH = "/api/chat"
_REQUIRED_CSV_COLUMNS = {"row_id", "construction", "indexed_token"}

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


def _build_token_char_spans(
    indexed_sentence_token: dict[int, str],
    verb_idx: int,
) -> list[tuple[int, int, int]]:
    """marked sentence における各トークンの (token_idx, char_start, char_end) を返す。

    動詞トークンは '[V] ' プレフィックスを含むスパンとして計算する。
    """
    spans = []
    pos = 0
    for idx, token in sorted(indexed_sentence_token.items()):
        full_text = f"[V] {token}" if idx == verb_idx else token
        spans.append((idx, pos, pos + len(full_text)))
        pos += len(full_text) + 1
    return spans


def _align_srl_to_token_indices(
    entities: list[dict],
    indexed_sentence_token: dict[int, str],
    verb_idx: int,
) -> dict[int, set[str]]:
    """SRL エンティティの文字スパンを indexed_sentence_token のインデックスにマップする。

    Returns: {token_idx: set[entity_group_label]}
    """
    token_spans = _build_token_char_spans(indexed_sentence_token, verb_idx)
    token_labels: dict[int, set[str]] = {idx: set() for idx, _, _ in token_spans}
    for entity in entities:
        e_start = entity.get("start", 0)
        e_end = entity.get("end", 0)
        label = entity.get("entity_group", "")
        has_v_marker = "[ v ]" in entity.get("word", "")
        for tok_idx, t_start, t_end in token_spans:
            if max(e_start, t_start) < min(e_end, t_end):
                token_labels[tok_idx].add(label)
                if has_v_marker:
                    token_labels[tok_idx].add("V")
    return token_labels


def _get_tag(entity_name: str) -> tuple[str, str]:
    """HF TokenClassificationPipeline.get_tag と同じ B-/I- 判定。"""
    if entity_name.startswith("B-"):
        return "B", entity_name[2:]
    if entity_name.startswith("I-"):
        return "I", entity_name[2:]
    return "I", entity_name


class _DirectTokenClassifier:
    """HF token-classification pipeline（aggregation_strategy="simple"）と同じ entity を返す直接推論器。

    pipeline は 1 文ずつ tokenize・後処理（softmax・中間 dict の生成）を行うため CPU 側が律速になる。
    ここではバッチ単位で tokenize → forward → GPU 上で argmax し、entity の grouping だけを文ごとに行う。
    返す entity は pipeline と同じ entity_group / word / start / end を持つ（score は下流で使わないので省く）。
    """

    def __init__(self, model: str, device: int) -> None:
        import torch  # noqa: PLC0415
        from transformers import AutoModelForTokenClassification, AutoTokenizer  # noqa: PLC0415

        self._torch = torch
        self._device = torch.device("cpu" if device < 0 else f"cuda:{device}")
        self._tokenizer = AutoTokenizer.from_pretrained(model)
        if not self._tokenizer.is_fast:
            raise ValueError(f"A fast tokenizer is required for offset mapping: {model}")
        self._model = AutoModelForTokenClassification.from_pretrained(model).to(self._device).eval()
        self._id2label: dict[int, str] = self._model.config.id2label
        self._unk_token_id = self._tokenizer.unk_token_id
        max_length = self._tokenizer.model_max_length
        self._truncation = bool(max_length and max_length > 0)

    def __call__(
        self, sentences: list[str], aggregation_strategy: str = "simple", batch_size: int = 8
    ) -> list[list[dict]]:
        if aggregation_strategy != "simple":
            raise ValueError(f"Only aggregation_strategy='simple' is supported: {aggregation_strategy!r}")
        # GPU が batch k の forward を実行している間に、CPU で batch k-1 の grouping と batch k+1 の tokenize を行う
        results: list[list[dict]] = []
        pending = None
        for start in range(0, len(sentences), batch_size):
            launched = self._launch_batch(sentences[start : start + batch_size])
            if pending is not None:
                results.extend(self._finish_batch(*pending))
            pending = launched
        if pending is not None:
            results.extend(self._finish_batch(*pending))
        return results

    def _launch_batch(self, sentences: list[str]) -> tuple[Any, ...]:
        """tokenize して forward・argmax を非同期に投入する。"""
        enc = self._tokenizer(
            sentences,
            padding=True,
            truncation=self._truncation,
            return_tensors="pt",
            return_special_tokens_mask=True,
            return_offsets_mapping=True,
        )
        special_tokens_mask = enc.pop("special_tokens_mask")
        offset_mapping = enc.pop("offset_mapping")
        with self._torch.inference_mode():
            logits = self._model(**{k: v.to(self._device, non_blocking=True) for k, v in enc.items()}).logits
            pred_ids = logits.argmax(dim=-1)
            event = None
            if self._device.type == "cuda":
                pred_ids = pred_ids.to("cpu", non_blocking=True)
                event = self._torch.cuda.Event()
                event.record()
        return sentences, enc, special_tokens_mask, offset_mapping, pred_ids, event

    def _finish_batch(
        self,
        sentences: list[str],
        enc: Any,
        special_tokens_mask: Any,
        offset_mapping: Any,
        pred_ids: Any,
        event: Any,
    ) -> list[list[dict]]:
        """_launch_batch の結果を待ち、文ごとに entity を組み立てる。"""
        if event is not None:
            event.synchronize()
        input_ids = enc["input_ids"].tolist()
        special = special_tokens_mask.tolist()
        offsets = offset_mapping.tolist()
        preds = pred_ids.tolist()
        return [
            self._group_entities(
                sentences[i],
                enc.encodings[i].tokens,
                input_ids[i],
                preds[i],
                offsets[i],
                special[i],
            )
            for i in range(len(sentences))
        ]

    def _group_entities(
        self,
        sentence: str,
        tokens: list[str],
        input_ids: list[int],
        pred_ids: list[int],
        offsets: list[list[int]],
        special_mask: list[int],
    ) -> list[dict]:
        """pipeline の gather_pre_entities → aggregate(simple) → group_entities → "O" 除外を再現する。"""
        entities: list[dict] = []
        group_words: list[str] = []
        group_label = ""
        group_start = group_end = 0

        def flush() -> None:
            entity_group = group_label.split("-")[-1]
            if entity_group != "O":
                entities.append(
                    {
                        "entity_group": entity_group,
                        "word": self._tokenizer.convert_tokens_to_string(group_words),
                        "start": group_start,
                        "end": group_end,
                    }
                )

        for j, is_special in enumerate(special_mask):
            if is_special:
                continue
            label = self._id2label[pred_ids[j]]
            start, end = offsets[j]
            word = sentence[start:end] if input_ids[j] == self._unk_token_id else tokens[j]
            if group_words:
                bi, tag = _get_tag(label)
                if tag == _get_tag(group_label)[1] and bi != "B":
                    group_words.append(word)
                    group_end = end
                    continue
                flush()
            group_words = [word]
            group_label = label
            group_start, group_end = start, end
        if group_words:
            flush()
        return entities


def _build_pipeline(model: str, device: int) -> Callable[..., list[list[dict]]]:
    return _DirectTokenClassifier(model, device)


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


class BertSrlCorrector(LLMErrorCorrector):
    """
    Remove redundant verb arguments (e.g., adjuncts and duplicated core arguments)
    from constructions using a BERT-based SRL model.
    """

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
            self._mark_verb(row["indexed_token"], row["indexed_sentence_token"]) for _, row in error_df.iterrows()
        ]

        srl_results = self._run_srl_batch(marked_sentences)

        for i, (orig_idx, (_, row)) in enumerate(zip(orig_indices, error_df.iterrows())):
            entities = srl_results[i]
            if entities is None:
                continue
            new_construction, new_indexed_token = self._apply_srl(
                str(row["construction"]),
                entities,
                row["indexed_token"],
                row["indexed_sentence_token"],
            )
            if new_construction != str(row["construction"]) or new_indexed_token != dict(row["indexed_token"]):
                df.at[orig_idx, "construction"] = new_construction
                df.at[orig_idx, "indexed_token"] = new_indexed_token
                df.at[orig_idx, "is_fixed"] = 1

        return df

    def _mark_verb(
        self,
        indexed_token: dict[int, str],
        indexed_sentence_token: dict[int, str],
    ) -> str | None:
        verb_idx = min(indexed_token.keys())
        if verb_idx not in indexed_sentence_token:
            return None

        parts = []
        for idx, token in sorted(indexed_sentence_token.items()):
            parts.append(f"[V] {token}" if idx == verb_idx else token)
        return " ".join(parts)

    def _run_srl_batch(self, marked_sentences: list[str | None]) -> list[list[dict] | None]:
        results: list[list[dict] | None] = [None] * len(marked_sentences)
        valid = [(i, s) for i, s in enumerate(marked_sentences) if s is not None]
        if not valid:
            return results

        # 文長でソートしてバッチ内の padding を減らす（結果は valid_indices で元の位置に戻す）
        valid.sort(key=lambda x: len(x[1]))
        valid_indices, valid_sents = zip(*valid)

        # バッチ分割は推論器に任せる（GPU の forward と CPU の後処理をバッチ間で重ねるため 1 回で渡す）
        srl_results = self._pipe(list(valid_sents), aggregation_strategy="simple", batch_size=self._config.batch_size)
        for i, result in zip(valid_indices, srl_results):
            results[i] = result

        return results

    def _apply_srl(
        self,
        construction: str,
        entities: list[dict],
        indexed_token: dict[int, str],
        indexed_sentence_token: dict[int, str],
    ) -> tuple[str, dict[int, str]]:
        verb_idx = min(indexed_token.keys())
        token_labels = _align_srl_to_token_indices(entities, indexed_sentence_token, verb_idx)
        parts = _ELEMENT_RE.findall(construction)
        sorted_keys = sorted(indexed_token.keys())
        seen_arg_parts: set[tuple[str, str]] = set()
        kept_parts: list[str] = []
        kept_keys: list[int] = []
        for i, part in enumerate(parts):
            if i >= len(sorted_keys):
                kept_parts.append(part)
                continue
            tok_key = sorted_keys[i]
            labels = token_labels.get(tok_key, set())
            core_args = {lbl for lbl in labels if _CORE_ARG_RE.match(lbl)}
            if "V" not in labels and not core_args:
                continue  # adjunct
            if "V" not in labels and all((arg, part) in seen_arg_parts for arg in core_args):
                continue  # 同一 (ARGn, tag) ペアが既出 → 重複
            kept_parts.append(part)
            kept_keys.append(tok_key)
            for arg in core_args:
                seen_arg_parts.add((arg, part))
        return "-".join(kept_parts), {k: indexed_token[k] for k in kept_keys}

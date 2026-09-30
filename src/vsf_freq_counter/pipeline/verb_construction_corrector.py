from __future__ import annotations

import argparse
from abc import ABCMeta, abstractmethod
from pathlib import Path

import pandas as pd

from vsf_freq_counter.common.eval import int_safe_literal_list_eval, str_safe_literal_list_eval
from vsf_freq_counter.common.value_checker import validate_all_lengths_same
from vsf_freq_counter.pipeline.verb_construction_correction_modules.llm_error_corrector import LLMErrorCorrector
from vsf_freq_counter.pipeline.verb_construction_correction_modules.llm_error_detector import LLMErrorDetector
from vsf_freq_counter.pipeline.verb_construction_correction_modules.rule_based_corrector import RuleBasedCorrector
from vsf_freq_counter.pipeline.verb_construction_correction_modules.rule_based_detector import RuleBasedDetector

_REQUIRED_COLUMNS = frozenset(
    ["verb", "construction", "tokens", "token_ids", "sentence", "sentence_tokens", "sentence_token_ids", "txt_file"]
)
_OUTPUT_COLUMNS = [
    "verb",
    "construction",
    "tokens",
    "token_ids",
    "sentence",
    "sentence_tokens",
    "sentence_token_ids",
    "txt_file",
    "is_correct",
    "is_fixed",
]


def _build_indexed_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    tokens/token_ids と sentence_tokens/sentence_token_ids から indexed_token, indexed_sentence_token 列を生成する。
    """
    df = df.copy()

    def _to_indexed(tokens_str: str, token_ids_str: str) -> dict[int, str]:
        tokens = str_safe_literal_list_eval(tokens_str)
        token_ids = int_safe_literal_list_eval(token_ids_str)

        validate_all_lengths_same(tokens, token_ids)

        return dict(zip(token_ids, tokens))

    df["indexed_token"] = df.apply(lambda row: _to_indexed(row["tokens"], row["token_ids"]), axis=1)
    df["indexed_sentence_token"] = df.apply(
        lambda row: _to_indexed(row["sentence_tokens"], row["sentence_token_ids"]), axis=1
    )
    return df


def _restore_columns(df: pd.DataFrame) -> pd.DataFrame:
    """indexed_token 列から tokens と token_ids を復元する。tokens/token_ids を更新する唯一の箇所。

    indexed_token が dict の行だけを復元する。それ以外の行（遅延 parse で parse されなかった行）は
    元の tokens/token_ids の値をそのまま残す。
    """
    df = df.copy()
    parsed = df["indexed_token"].apply(lambda d: isinstance(d, dict))
    if not parsed.any():
        return df
    for col in ("tokens", "token_ids"):
        df[col] = (
            df[col].astype(object) if col in df.columns else pd.Series([None] * len(df), index=df.index, dtype=object)
        )
    for col, extract in (("tokens", lambda d: list(d.values())), ("token_ids", lambda d: list(d.keys()))):
        restored = df.loc[parsed, "indexed_token"].apply(extract)
        df.loc[parsed, col] = restored
    return df


def preprocess_token_table(
    df: pd.DataFrame,
    rule_based_detector: RuleBasedDetector,
    llm_error_detector: LLMErrorDetector,
    *,
    verbose: bool = False,
) -> pd.DataFrame:
    """必須列の検証 → rule 検出 → LLM 検出 → indexed 列の構築を行う（SRL モデル不要の CPU 前処理）。

    llm_error_detector.requires_indexed_columns が False の場合は検出を先に行い、
    is_correct == 0 の行だけ indexed 列を構築する（それ以外の行は None）。

    Raises:
        ValueError: 必須列が不足している場合
    """
    missing = _REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Input CSV is missing required columns: {sorted(missing)}")

    lazy = not llm_error_detector.requires_indexed_columns
    if not lazy:
        df = _build_indexed_columns(df)

    df = rule_based_detector.detect(df)
    if verbose:
        n_rule_errors = int(df["_is_rule_error"].sum())
        print(f"[1/4] Rule-based detection: {n_rule_errors} errors detected out of {len(df)} rows")

    df = llm_error_detector.detect(df)
    if verbose:
        n_llm_errors = len(df) - int(df["is_correct"].sum())
        print(f"[2/4] LLM-based detection: {n_llm_errors} errors detected out of {len(df)} rows")

    if lazy:
        df = _build_indexed_columns_for_errors(df)
    return df


def _build_indexed_columns_for_errors(df: pd.DataFrame) -> pd.DataFrame:
    """is_correct == 0 の行だけ indexed 列を構築する。それ以外の行は None にする。"""
    df = df.copy()
    error_mask = (df["is_correct"] == 0).to_numpy()
    indexed_token: list[object] = [None] * len(df)
    indexed_sentence_token: list[object] = [None] * len(df)
    if error_mask.any():
        built = _build_indexed_columns(df.loc[error_mask])
        positions = error_mask.nonzero()[0]
        for pos, tok, sent_tok in zip(positions, built["indexed_token"], built["indexed_sentence_token"]):
            indexed_token[pos] = tok
            indexed_sentence_token[pos] = sent_tok
    df["indexed_token"] = pd.Series(indexed_token, index=df.index, dtype=object)
    df["indexed_sentence_token"] = pd.Series(indexed_sentence_token, index=df.index, dtype=object)
    return df


def postprocess_token_table(
    df: pd.DataFrame,
    llm_error_corrector: LLMErrorCorrector,
    rule_based_corrector: RuleBasedCorrector,
    *,
    verbose: bool = False,
) -> pd.DataFrame:
    """LLM 訂正 → rule 訂正 → tokens/token_ids の復元 → 出力列の選択を行う。"""
    n_llm_errors = len(df) - int(df["is_correct"].sum())
    n_rule_errors = int(df["_is_rule_error"].sum())

    df = llm_error_corrector.correct(df)
    n_llm_fixed = int(df["is_fixed"].sum())
    if verbose:
        print(f"[3/4] LLM-based correction: {n_llm_fixed} errors fixed out of {n_llm_errors} detected errors")

    df = rule_based_corrector.correct(df)
    if verbose:
        n_rule_fixed = int(df["is_fixed"].sum()) - n_llm_fixed
        print(f"[4/4] Rule-based correction: {n_rule_fixed} errors fixed out of {n_rule_errors} detected errors")

    df = _restore_columns(df)
    return df[_OUTPUT_COLUMNS]


class VerbConstructionCorrector(metaclass=ABCMeta):
    @property
    @abstractmethod
    def rule_based_detector(self) -> RuleBasedDetector: ...

    @property
    @abstractmethod
    def rule_based_corrector(self) -> RuleBasedCorrector: ...

    @property
    @abstractmethod
    def llm_error_detector(self) -> LLMErrorDetector: ...

    @property
    @abstractmethod
    def llm_error_corrector(self) -> LLMErrorCorrector: ...

    @abstractmethod
    def correct(self, input_path: Path, output_path: Path) -> pd.DataFrame:
        """入力 CSV を処理して出力 CSV を保存し、出力 DataFrame を返す。

        Raises:
            FileNotFoundError: input_path が存在しない場合
            ValueError: 必須列が不足している場合
        """
        ...

    def __call__(self, input_path: Path, output_path: Path) -> pd.DataFrame:
        return self.correct(input_path, output_path)


class BasicVerbConstructionCorrector(VerbConstructionCorrector):
    def __init__(
        self,
        rule_based_detector: RuleBasedDetector,
        rule_based_corrector: RuleBasedCorrector,
        llm_error_detector: LLMErrorDetector,
        llm_error_corrector: LLMErrorCorrector,
    ) -> None:
        self._rule_based_detector = rule_based_detector
        self._rule_based_corrector = rule_based_corrector
        self._llm_error_detector = llm_error_detector
        self._llm_error_corrector = llm_error_corrector

    @property
    def rule_based_detector(self) -> RuleBasedDetector:
        return self._rule_based_detector

    @property
    def rule_based_corrector(self) -> RuleBasedCorrector:
        return self._rule_based_corrector

    @property
    def llm_error_detector(self) -> LLMErrorDetector:
        return self._llm_error_detector

    @property
    def llm_error_corrector(self) -> LLMErrorCorrector:
        return self._llm_error_corrector

    def preprocess(self, df: pd.DataFrame, *, verbose: bool = False) -> pd.DataFrame:
        """必須列の検証 → rule 検出 → LLM 検出 → indexed 列の構築。"""
        return preprocess_token_table(df, self._rule_based_detector, self._llm_error_detector, verbose=verbose)

    def postprocess(self, df: pd.DataFrame, *, verbose: bool = False) -> pd.DataFrame:
        """LLM 訂正 → rule 訂正 → tokens/token_ids の復元 → 出力列の選択。"""
        return postprocess_token_table(df, self._llm_error_corrector, self._rule_based_corrector, verbose=verbose)

    def correct(self, input_path: Path, output_path: Path) -> pd.DataFrame:
        df = pd.read_csv(input_path)
        df = self.preprocess(df, verbose=True)
        df = self.postprocess(df, verbose=True)

        df.to_csv(output_path, index=False)
        print(f"Done: {len(df)} rows saved to {output_path}")

        return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Verb construction error correction pipeline")
    parser.add_argument("--input", required=True, type=Path, help="Input CSV path")
    parser.add_argument("--output", required=True, type=Path, help="Output CSV path")
    args = parser.parse_args()

    from vsf_freq_counter.pipeline.verb_construction_correction_modules.llm_error_corrector import (
        OllamaCorrectionConfig,
        OllamaLLMErrorCorrector,
    )
    from vsf_freq_counter.pipeline.verb_construction_correction_modules.llm_error_detector import (
        OllamaDetectionConfig,
        OllamaLLMErrorDetector,
    )
    from vsf_freq_counter.pipeline.verb_construction_correction_modules.rule_based_corrector import (
        OvertaggedElementRemover,
    )
    from vsf_freq_counter.pipeline.verb_construction_correction_modules.rule_based_detector import (
        WhitelistRuleBasedDetector,
    )

    corrector = BasicVerbConstructionCorrector(
        rule_based_detector=WhitelistRuleBasedDetector(),
        rule_based_corrector=OvertaggedElementRemover(),
        llm_error_detector=OllamaLLMErrorDetector(OllamaDetectionConfig()),
        llm_error_corrector=OllamaLLMErrorCorrector(OllamaCorrectionConfig()),
    )
    corrector.correct(args.input, args.output)


if __name__ == "__main__":
    main()

from __future__ import annotations

from abc import ABCMeta, abstractmethod
from pathlib import Path

import pandas as pd

from vsf_freq_counter.common.eval import int_safe_literal_list_eval, str_safe_literal_list_eval


def _build_indexed_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    tokens/token_ids と sentence_tokens/sentence_token_ids から indexed_token, indexed_sentence_token 列を生成する。
    """
    df = df.copy()

    def _to_indexed(tokens_str: str, token_ids_str: str) -> dict[int, str]:
        tokens = str_safe_literal_list_eval(tokens_str)
        token_ids = int_safe_literal_list_eval(token_ids_str)
        return dict(zip(token_ids, tokens))

    df["indexed_token"] = df.apply(lambda row: _to_indexed(row["tokens"], row["token_ids"]), axis=1)
    df["indexed_sentence_token"] = df.apply(
        lambda row: _to_indexed(row["sentence_tokens"], row["sentence_token_ids"]), axis=1
    )
    return df


def _restore_columns(df: pd.DataFrame) -> pd.DataFrame:
    """indexed_token 列から tokens と token_ids を復元する。tokens/token_ids を更新する唯一の箇所。"""
    df = df.copy()
    df["tokens"] = df["indexed_token"].apply(lambda d: list(d.values()))
    df["token_ids"] = df["indexed_token"].apply(lambda d: list(d.keys()))
    return df


class VerbConstructionCorrector(metaclass=ABCMeta):
    @property
    @abstractmethod
    def rule_based_detector(self): ...

    @property
    @abstractmethod
    def llm_error_detector(self): ...

    @property
    @abstractmethod
    def llm_error_corrector(self): ...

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

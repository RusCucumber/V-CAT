from __future__ import annotations

import ast
import io
import re
from abc import ABCMeta, abstractmethod

import pandas as pd

_REQUIRED_CSV_COLUMNS = {"row_id", "construction", "indexed_token"}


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


class LLMErrorCorrector(metaclass=ABCMeta):
    @abstractmethod
    def correct(self, df: pd.DataFrame) -> pd.DataFrame:
        """is_correct=0 の行を訂正し 'is_fixed' 列（int: 0 or 1）を追加した DataFrame を返す。"""
        ...

    def __call__(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.correct(df)

from __future__ import annotations

import re
from abc import abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass

import pandas as pd

from vsf_freq_counter.pipeline.verb_construction_correction_modules.llm_error_corrector import LLMErrorCorrector
from vsf_freq_counter.pipeline.verb_construction_correction_modules.rule_based_detector import (
    _split_syntax_elements,
)

_OBL_ELEMENT_PATTERN: re.Pattern[str] = re.compile(r"obl\[([a-z]+)\]")

_REQUIRED_COLUMNS: frozenset[str] = frozenset({"verb", "construction", "indexed_token", "is_correct"})


class OblFilterCorrector(LLMErrorCorrector):
    """`_keeps()` の判定結果に基づき obl[前置詞] 要素とトークンを同期削除する corrector の共通基盤。

    is_correct==0 の行のみを対象とし、construction を要素分割したうえで、小文字前置詞の
    obl[prep] 要素（`re.fullmatch` で完全一致するもの）だけを `_keeps(verb, prep)` の判定に
    かける。それ以外の要素（v, obj, comp[...], 大文字前置詞の obl[WITH] など）は判定にかけず
    常に保持する。`_keeps` が False を返した要素は construction および対応する indexed_token
    のトークンから同期して除去する。
    """

    @abstractmethod
    def _keeps(self, verb: str, preposition: str) -> bool:
        """verb に対する obl[preposition] を保持する場合 True を返す。"""
        ...

    def correct(self, df: pd.DataFrame) -> pd.DataFrame:
        missing = _REQUIRED_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")

        df = df.copy()
        df["is_fixed"] = 0

        error_mask = df["is_correct"] == 0
        if not error_mask.any():
            return df

        for orig_idx, row in df.loc[error_mask].iterrows():
            elements = _split_syntax_elements(str(row["construction"]))
            sorted_keys = sorted(dict(row["indexed_token"]).keys())

            keep_positions: list[int] = []
            for i, element in enumerate(elements):
                m = _OBL_ELEMENT_PATTERN.fullmatch(element)
                if m is not None and not self._keeps(str(row["verb"]), m.group(1)):
                    continue
                keep_positions.append(i)

            if len(keep_positions) == len(elements):
                continue

            df.at[orig_idx, "construction"] = "-".join(elements[i] for i in keep_positions)
            df.at[orig_idx, "indexed_token"] = {
                sorted_keys[i]: row["indexed_token"][sorted_keys[i]] for i in keep_positions if i < len(sorted_keys)
            }
            df.at[orig_idx, "is_fixed"] = 1

        return df


@dataclass(frozen=True)
class PmiCoverage:
    """PMI による obl 参照可能性の集計結果。

    `PmiOblCorrector.summarize_coverage()` の戻り値。obl 要素を含む行のみを対象とし、
    is_correct 列の値に関わらず全行を対象とする（補正対象行に限らないデータ全体に対する
    PMI の参照可能性を表す統計量であるため）。
    """

    n_obl_rows: int
    n_rows_all_resolved: int
    n_rows_with_unresolved: int


class PmiOblCorrector(OblFilterCorrector):
    """(verb, 前置詞) の PMI が閾値未満の obl[前置詞] を除去する corrector。

    PMI テーブルに存在しない組、PMI が欠損値（NaN）の組、および小文字前置詞のパターンに
    一致しない obl 要素（大文字前置詞の obl[WITH] など）は `_keeps` の判定にかけられず常に
    保持される（`OblFilterCorrector.correct()` 側の仕様）。閾値と同値の PMI も除去しない
    （strict less-than。rule_based_corrector.py の `_remove_low_pmi_obls` と同じ境界）。

    Args:
        pmi_table: (verb, 前置詞) をキー、PMI を値とするマッピング。コンストラクタで
            コピーを保持するため、渡した後に呼び出し側でこのマッピングを変更しても
            corrector の判定には影響しない。
        threshold: この値 **未満** の PMI を持つ obl[前置詞] を除去する。
    """

    def __init__(self, pmi_table: Mapping[tuple[str, str], float], threshold: float) -> None:
        self._pmi_table: dict[tuple[str, str], float] = dict(pmi_table)
        self._threshold = threshold

    @property
    def threshold(self) -> float:
        return self._threshold

    def _keeps(self, verb: str, preposition: str) -> bool:
        pmi = self._pmi_table.get((verb, preposition), float("nan"))
        if pd.isna(pmi):
            return True
        return not (float(pmi) < self._threshold)

    def summarize_coverage(self, df: pd.DataFrame) -> PmiCoverage:
        """obl 要素を含む行について、全 obl の PMI を参照できた行数とできなかった行数を集計する。

        「obl 要素」は `_split_syntax_elements` で分割した要素のうち "obl[" で始まるものと定義し、
        大文字前置詞の obl[WITH] のような要素も obl 要素としてカウントする（obl を含む行として
        数えるが、パターン不一致のため未解決扱いになる）。ある行が「全解決」と判定されるのは、
        その行の全ての obl 要素が小文字前置詞パターン（`_OBL_ELEMENT_PATTERN`）に完全一致し、
        かつ対応する (verb, 前置詞) の組が pmi_table に存在し PMI が欠損値でない場合のみである。
        それ以外は「未解決」としてカウントする。obl 要素を1つも含まない行は集計対象外とする。

        is_correct 列の値に関わらず df の全行を対象とする点に注意（`correct()` が is_correct==0
        の行のみを補正対象とするのに対し、本メソッドはデータ全体に対する PMI の参照可能性を表す
        統計量を算出するため）。

        Raises:
            ValueError: df に verb または construction 列が無い場合。
        """
        missing = {"verb", "construction"} - set(df.columns)
        if missing:
            raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")

        n_all_resolved = 0
        n_with_unresolved = 0

        for _, row in df.iterrows():
            elements = _split_syntax_elements(str(row["construction"]))
            obl_elements = [element for element in elements if element.startswith("obl[")]
            if not obl_elements:
                continue

            all_resolved = True
            for element in obl_elements:
                m = _OBL_ELEMENT_PATTERN.fullmatch(element)
                if m is None:
                    all_resolved = False
                    continue
                pmi = self._pmi_table.get((str(row["verb"]), m.group(1)), float("nan"))
                if pd.isna(pmi):
                    all_resolved = False

            if all_resolved:
                n_all_resolved += 1
            else:
                n_with_unresolved += 1

        return PmiCoverage(
            n_obl_rows=n_all_resolved + n_with_unresolved,
            n_rows_all_resolved=n_all_resolved,
            n_rows_with_unresolved=n_with_unresolved,
        )

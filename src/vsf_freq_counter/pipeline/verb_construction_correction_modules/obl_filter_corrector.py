from __future__ import annotations

import re
from abc import abstractmethod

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

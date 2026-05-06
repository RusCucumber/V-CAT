from __future__ import annotations

import re
from abc import ABCMeta, abstractmethod

import pandas as pd

from vsf_freq_counter.pipeline.verb_construction_association_calculator import (
    VerbPrepositionMutualInformationCalculator,
)
from vsf_freq_counter.pipeline.verb_construction_correction_modules.rule_based_detector import _split_syntax_elements

_OBL_ELEMENT_PATTERN: re.Pattern[str] = re.compile(r"^obl\[([a-z]+)\]$")

_REQUIRED_COLUMNS: frozenset[str] = frozenset(
    {"verb_construction_frequency", "verb_frequency", "construction_frequency"}
)


def _remove_low_pmi_obls(construction: str, row: pd.Series, threshold: float) -> str:  # type: ignore[type-arg]
    """enriched テーブルの1行から PMI < threshold の obl[prep] 要素を除去した construction を返す。

    NaN PMI の obl[prep] は除去しない。threshold と同値の場合も除去しない（strict less-than）。
    """
    elements = _split_syntax_elements(construction)
    keep: list[str] = []
    obl_count = 0

    for element in elements:
        if _OBL_ELEMENT_PATTERN.match(element):
            obl_count += 1
            pmi_val = row.get(f"pmi_{obl_count}", float("nan"))
            if not pd.isna(pmi_val) and float(pmi_val) < threshold:
                continue
        keep.append(element)

    return "-".join(keep)


class RuleBasedCorrector(metaclass=ABCMeta):
    @abstractmethod
    def correct(self, freq_table: pd.DataFrame) -> pd.DataFrame:
        """入力の頻度テーブルを規則ベースで補正した新しい DataFrame を返す。

        実装は `freq_table` を入力として受け取り、各補正規則に従って値の修正や再集計を行った
        頻度テーブルを返す。補正内容の詳細（例: PMI に基づく除去）は各具象クラスで定義する。
        呼び出し側は、入力 DataFrame が破壊的に変更されないことを前提に、返り値を補正結果として
        扱う。
        """
        ...

    def __call__(self, freq_table: pd.DataFrame) -> pd.DataFrame:
        return self.correct(freq_table)


class PMIBasedOblRemover(RuleBasedCorrector):
    """PMI が閾値より低い obl[prep] を頻度テーブルの construction から取り除く補正クラス。

    VerbPrepositionMutualInformationCalculator で計算した PMI が threshold 未満の obl[prep] を
    construction および verb_construction から除去し、(verb, construction, verb_construction) で
    再集計した頻度テーブルを返す。

    Args:
        threshold: この値 **未満** の PMI を持つ obl[prep] を除去する。同値は除去しない。
        use_ppmi: True の場合、内部で PPMI（負値を 0 にクリップ）を使用する。
    """

    def __init__(self, threshold: float, use_ppmi: bool = False) -> None:
        self._threshold = threshold
        self._use_ppmi = use_ppmi

    @property
    def threshold(self) -> float:
        return self._threshold

    @property
    def use_ppmi(self) -> bool:
        return self._use_ppmi

    def correct(self, freq_table: pd.DataFrame) -> pd.DataFrame:
        missing = _REQUIRED_COLUMNS - set(freq_table.columns)
        if missing:
            raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")

        calc = VerbPrepositionMutualInformationCalculator(use_ppmi=self._use_ppmi)
        enriched = calc.calculate(freq_table)

        constructions = enriched.index.get_level_values("construction")
        verbs = enriched.index.get_level_values("verb")

        new_constructions = [
            _remove_low_pmi_obls(c, enriched.iloc[i], self._threshold) for i, c in enumerate(constructions)
        ]
        new_verb_constructions = [f"{v}_{c}" for v, c in zip(verbs, new_constructions)]

        work = enriched[["verb_construction_frequency"]].reset_index()
        work["construction"] = new_constructions
        work["verb_construction"] = new_verb_constructions

        aggregated = (
            work.groupby(["verb", "construction", "verb_construction"], sort=True)["verb_construction_frequency"]
            .sum()
            .to_frame()
        )

        aggregated["verb_frequency"] = aggregated.groupby("verb")["verb_construction_frequency"].transform("sum")
        aggregated["construction_frequency"] = aggregated.groupby("construction")[
            "verb_construction_frequency"
        ].transform("sum")

        return aggregated[["verb_construction_frequency", "verb_frequency", "construction_frequency"]]

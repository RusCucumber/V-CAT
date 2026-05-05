import re
from abc import ABCMeta, abstractmethod

import numpy as np
import pandas as pd

_OBL_PATTERN: re.Pattern[str] = re.compile(r"\bobl\[([a-z]+)\]")


class VerbConstructionAssociationMeasureCalculator(metaclass=ABCMeta):
    @abstractmethod
    def calculate(self, freq_table: pd.DataFrame) -> pd.DataFrame:
        raise NotImplementedError

    def __call__(self, freq_table: pd.DataFrame) -> pd.DataFrame:
        return self.calculate(freq_table)


class DeltaPCalculator(VerbConstructionAssociationMeasureCalculator):
    def calculate(self, freq_table: pd.DataFrame) -> pd.DataFrame:
        """Compute Delta P for each verb–construction pair.

        Args:
            freq_table: Complete (unfiltered) frequency table produced by
                VSFFrequencyTableSummarizer. Filtering rows before calling
                this method will make N inconsistent with verb_frequency and
                construction_frequency, leading to incorrect ΔP values.
        """
        required = {"verb_construction_frequency", "verb_frequency", "construction_frequency"}
        missing = required - set(freq_table.columns)
        if missing:
            raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")

        result = freq_table.copy()
        n = result["verb_construction_frequency"].sum()

        p_cv = result["verb_construction_frequency"] / result["verb_frequency"]

        # verb_frequency == N → denominator = 0 → replaced with NaN → no exception raised
        denominator = (n - result["verb_frequency"]).replace(0, float("nan"))
        numerator = result["construction_frequency"] - result["verb_construction_frequency"]
        p_cnv = numerator / denominator

        result["delta_p"] = p_cv - p_cnv
        return result


class VerbPrepositionMutualInformationCalculator(VerbConstructionAssociationMeasureCalculator):
    """動詞と obl スロット内前置詞の間の相互情報量（PMI）を計算する。

    PMI(v, p) = log2(f(v,p) · N / (f(v) · f(p)))
      - f(v,p) = verb_construction_frequency（当該行の値）
      - f(v)   = verb_frequency（当該行の値）
      - f(p)   = 同一前置詞を持つ全行の verb_construction_frequency の合計
      - N      = 全行の verb_construction_frequency の合計

    追加列:
        verb_preposition_frequency : f(v, p)（verb_construction_frequency と同値）
        preposition_frequency      : f(p)
        pmi                        : PMI 値（前置詞なし行・分母ゼロ行は NaN）

    Args:
        use_ppmi: True の場合 PMI の負値を 0 にクリップ（PPMI）。デフォルト False。
    """

    def __init__(self, use_ppmi: bool = False) -> None:
        self._use_ppmi = use_ppmi

    @property
    def use_ppmi(self) -> bool:
        return self._use_ppmi

    def calculate(self, freq_table: pd.DataFrame) -> pd.DataFrame:
        required = {"verb_construction_frequency", "verb_frequency"}
        missing = required - set(freq_table.columns)
        if missing:
            raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")

        result = freq_table.copy()

        constructions = result.index.get_level_values("construction")
        result["_preposition"] = [m.group(1) if (m := _OBL_PATTERN.search(c)) else None for c in constructions]

        result["verb_preposition_frequency"] = result["verb_construction_frequency"]

        # 同一前置詞を持つ行の vcf 合計（dropna=True で _preposition=None の行はスキップ）
        result["preposition_frequency"] = result.groupby("_preposition", dropna=True)[
            "verb_construction_frequency"
        ].transform("sum")

        n = result["verb_construction_frequency"].sum()
        denominator = (result["verb_frequency"] * result["preposition_frequency"]).replace(0, float("nan"))
        result["pmi"] = np.log2((result["verb_preposition_frequency"] * n) / denominator)

        if self._use_ppmi:
            result["pmi"] = result["pmi"].clip(lower=0)

        return result.drop(columns=["_preposition"])

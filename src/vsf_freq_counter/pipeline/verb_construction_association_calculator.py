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
      - f(p)   = 全行・全 obl スロットを通じた前置詞 p の合計頻度（位置非依存）
      - N      = 全行の verb_construction_frequency の合計

    obl[prep] 要素が k 個ある場合、_1 〜 _k のサフィックス列を生成する:
        verb_preposition_frequency_i : i 番目の前置詞との共起頻度（obl なし行は NaN）
        preposition_frequency_i      : f(p_i)（位置非依存で全 obl スロットを集計）
        pmi_i                        : PMI 値（obl なし行・分母ゼロ行は NaN）

    Note:
        複数の obl[prep] を含む構文（例: v-obl[to]-obl[for]）は各前置詞について
        独立に PMI を計算する。preposition_frequency_i は位置に依存せず、
        同一前置詞が複数スロットに現れる場合もすべてカウントする。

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

        all_preps_per_row = [_OBL_PATTERN.findall(c) for c in constructions]
        max_n = max(max((len(p) for p in all_preps_per_row), default=0), 1)

        # 位置非依存の前置詞頻度 f(p) を全 obl スロットから集計
        prep_freq: dict[str, int] = {}
        for preps, vcf in zip(all_preps_per_row, result["verb_construction_frequency"]):
            for p in preps:
                prep_freq[p] = prep_freq.get(p, 0) + vcf

        n = result["verb_construction_frequency"].sum()

        for i in range(1, max_n + 1):
            i_th_preps = [preps[i - 1] if len(preps) >= i else None for preps in all_preps_per_row]
            has_prep = pd.Series([p is not None for p in i_th_preps], index=result.index)

            result[f"verb_preposition_frequency_{i}"] = result["verb_construction_frequency"].where(has_prep)
            result[f"preposition_frequency_{i}"] = pd.Series(
                [prep_freq[p] if p is not None else None for p in i_th_preps],
                index=result.index,
                dtype="float64",
            )
            denominator = (result["verb_frequency"] * result[f"preposition_frequency_{i}"]).replace(0, float("nan"))
            result[f"pmi_{i}"] = np.log2((result[f"verb_preposition_frequency_{i}"] * n) / denominator)

            if self._use_ppmi:
                result[f"pmi_{i}"] = result[f"pmi_{i}"].clip(lower=0)

        return result

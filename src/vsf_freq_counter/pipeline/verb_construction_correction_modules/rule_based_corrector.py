from __future__ import annotations

import re
from abc import ABCMeta, abstractmethod

import pandas as pd

from vsf_freq_counter.pipeline.verb_construction_association_calculator import (
    VerbPrepositionMutualInformationCalculator,
)
from vsf_freq_counter.pipeline.verb_construction_correction_modules.rule_based_detector import (
    VERB_ARG_ELEMENTS,
    _split_syntax_elements,
)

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


def _get_base_type(element: str) -> str:
    """obl[in] → "obl", comp[bare-inf] → "comp", v → "v"."""
    return element.split("[")[0]


def _apply_overtag_reduction(elements: list[str]) -> list[int]:
    """削減後に保持すべき要素インデックスのリストを返す。

    verb arguments (obj/comp/obl) が3つ未満なら全インデックスを返す。
    3つ以上の場合:
      Rule a: 全て同一 base type → 最初の2つの verb arg を保持
      Rule b: 複数種の base type → 各 base type の最初の1つのみ保持し、2種収集時点で終了
    compound:prt は verb argument に含めない。
    """
    verb_arg_positions = [i for i, e in enumerate(elements) if _get_base_type(e) in VERB_ARG_ELEMENTS]
    if len(verb_arg_positions) < 3:
        return list(range(len(elements)))

    bases = [_get_base_type(elements[i]) for i in verb_arg_positions]
    all_same = len(set(bases)) == 1

    if all_same:
        keep_verb_arg: set[int] = set(verb_arg_positions[:2])
    else:
        keep_verb_arg = set()
        seen: set[str] = set()
        for i in verb_arg_positions:
            b = _get_base_type(elements[i])
            if b not in seen:
                seen.add(b)
                keep_verb_arg.add(i)
                if len(keep_verb_arg) == 2:
                    break

    return [i for i, e in enumerate(elements) if _get_base_type(e) not in VERB_ARG_ELEMENTS or i in keep_verb_arg]


class OvertaggedElementRemover(RuleBasedCorrector):
    """is_correct==0 の行から過剰タグ付き verb arguments を除去する。

    verb arguments (obj/comp/obl) が3つ以上の construction を2つ以下に削減し、
    indexed_token のキーも同期して修正する。
    """

    def correct(self, freq_table: pd.DataFrame) -> pd.DataFrame:
        df = freq_table.copy()
        df["is_fixed"] = 0

        error_mask = df["is_correct"] == 0
        if not error_mask.any():
            return df

        for orig_idx, row in df.loc[error_mask].iterrows():
            elements = _split_syntax_elements(str(row["construction"]))
            keep = _apply_overtag_reduction(elements)
            if len(keep) == len(elements):
                continue

            sorted_keys = sorted(dict(row["indexed_token"]).keys())
            df.at[orig_idx, "construction"] = "-".join(elements[i] for i in keep)
            df.at[orig_idx, "indexed_token"] = {  # type: ignore[call-overload]
                sorted_keys[i]: row["indexed_token"][sorted_keys[i]]
                for i in keep
                if i < len(sorted_keys)
            }
            df.at[orig_idx, "is_fixed"] = 1

        return df

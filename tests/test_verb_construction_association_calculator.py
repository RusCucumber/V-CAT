import math
from abc import ABCMeta

import pandas as pd
import pytest

from vsf_freq_counter.pipeline.verb_construction_association_calculator import (
    DeltaPCalculator,
    VerbConstructionAssociationMeasureCalculator,
    VerbPrepositionMutualInformationCalculator,
)

# ---------------------------------------------------------------------------
# Task 3.1: VerbConstructionAssociationMeasureCalculator の契約テスト
# ---------------------------------------------------------------------------


def test_uses_abcmeta():
    """ABCMeta を metaclass として使用していることを確認する"""
    assert isinstance(VerbConstructionAssociationMeasureCalculator, ABCMeta)


def test_cannot_be_instantiated_directly():
    """直接インスタンス化すると TypeError が発生することを確認する"""
    with pytest.raises(TypeError):
        VerbConstructionAssociationMeasureCalculator()  # type: ignore[abstract]


def test_calculate_is_abstract():
    """`calculate` が __abstractmethods__ に含まれることを確認する"""
    assert "calculate" in VerbConstructionAssociationMeasureCalculator.__abstractmethods__


def test_call_is_not_abstract():
    """`__call__` は抽象メソッドでないことを確認する（基底クラスが非抽象で提供）"""
    assert "__call__" not in VerbConstructionAssociationMeasureCalculator.__abstractmethods__


def test_concrete_subclass_can_be_instantiated():
    """calculate を実装した具体サブクラスはインスタンス化できることを確認する"""

    class ConcreteCalculator(VerbConstructionAssociationMeasureCalculator):
        def calculate(self, freq_table: pd.DataFrame) -> pd.DataFrame:
            return freq_table.copy()

    calc = ConcreteCalculator()
    assert calc is not None


def test_call_delegates_to_calculate():
    """`__call__` が `calculate` と同じ結果を返すことを確認する"""

    class ConcreteCalculator(VerbConstructionAssociationMeasureCalculator):
        def calculate(self, freq_table: pd.DataFrame) -> pd.DataFrame:
            result = freq_table.copy()
            result["marker"] = 42
            return result

    calc = ConcreteCalculator()
    df = pd.DataFrame({"a": [1, 2, 3]})

    result_calculate = calc.calculate(df)
    result_call = calc(df)

    pd.testing.assert_frame_equal(result_calculate, result_call)


# ---------------------------------------------------------------------------
# Task 3.2: DeltaPCalculator の計算ロジック・境界値テスト
# ---------------------------------------------------------------------------


def _make_freq_table() -> pd.DataFrame:
    """4行の MultiIndex freq_table フィクスチャ (N=7)
    Row 0 (eat, nsubj-v-obj): vcf=2, vf=5, cf=3  → ΔP = 0.4 - 0.5 = -0.1
    Row 1 (eat, v-obj):       vcf=3, vf=5, cf=4  → ΔP = 0.6 - 0.5 =  0.1
    Row 2 (drink, nsubj-v-obj): vcf=1, vf=2, cf=3 → ΔP = 0.5 - 0.4 =  0.1
    Row 3 (drink, v-obj):     vcf=1, vf=2, cf=4  → ΔP = 0.5 - 0.6 = -0.1
    """
    index = pd.MultiIndex.from_tuples(
        [
            ("eat", "nsubj-v-obj", "eat_nsubj-v-obj"),
            ("eat", "v-obj", "eat_v-obj"),
            ("drink", "nsubj-v-obj", "drink_nsubj-v-obj"),
            ("drink", "v-obj", "drink_v-obj"),
        ],
        names=["verb", "construction", "verb_construction"],
    )
    return pd.DataFrame(
        {
            "verb_construction_frequency": [2, 3, 1, 1],
            "verb_frequency": [5, 5, 2, 2],
            "construction_frequency": [3, 4, 3, 4],
        },
        index=index,
    )


def test_delta_p_calculator_is_subclass_of_abstract():
    """`DeltaPCalculator` が `VerbConstructionAssociationMeasureCalculator` のサブクラスであることを確認する"""
    assert issubclass(DeltaPCalculator, VerbConstructionAssociationMeasureCalculator)


def test_calculate_adds_delta_p_column():
    """正常入力で `delta_p` 列が追加された DataFrame が返されることを確認する"""
    calc = DeltaPCalculator()
    result = calc.calculate(_make_freq_table())
    assert "delta_p" in result.columns


def test_calculate_correct_values():
    """具体的な数値で `ΔP(c|v) = P(c|v) − P(c|¬v)` の計算値を検証する"""
    calc = DeltaPCalculator()
    result = calc.calculate(_make_freq_table())

    expected = [-0.1, 0.1, 0.1, -0.1]
    for i, exp in enumerate(expected):
        assert result["delta_p"].iloc[i] == pytest.approx(exp, abs=1e-9)


def test_calculate_nan_when_verb_frequency_equals_n():
    """`verb_frequency == N` の行で `delta_p` が `NaN` であることを確認する"""
    index = pd.MultiIndex.from_tuples(
        [("eat", "nsubj-v-obj", "eat_nsubj-v-obj")],
        names=["verb", "construction", "verb_construction"],
    )
    df = pd.DataFrame(
        {
            "verb_construction_frequency": [3],
            "verb_frequency": [3],
            "construction_frequency": [3],
        },
        index=index,
    )
    calc = DeltaPCalculator()
    result = calc.calculate(df)
    import math

    assert math.isnan(result["delta_p"].iloc[0])


def test_calculate_does_not_modify_input():
    """入力 DataFrame が変更されないことを確認する"""
    df = _make_freq_table()
    original_columns = list(df.columns)
    calc = DeltaPCalculator()
    _ = calc.calculate(df)
    assert list(df.columns) == original_columns
    assert "delta_p" not in df.columns


def test_calculate_raises_value_error_missing_columns():
    """必要列が欠損する場合に `ValueError` が発生することを確認する"""
    calc = DeltaPCalculator()
    df = pd.DataFrame({"verb_construction_frequency": [1], "verb_frequency": [1]})
    with pytest.raises(ValueError):
        calc.calculate(df)


def test_calculate_raises_value_error_all_columns_missing():
    """全必要列が欠損する場合に `ValueError` が発生することを確認する"""
    calc = DeltaPCalculator()
    df = pd.DataFrame({"unrelated": [1, 2]})
    with pytest.raises(ValueError):
        calc.calculate(df)


def test_call_same_as_calculate():
    """`__call__` が `calculate` と同じ結果を返すことを確認する"""
    calc = DeltaPCalculator()
    df = _make_freq_table()
    result_calculate = calc.calculate(df)
    result_call = calc(df)
    pd.testing.assert_frame_equal(result_calculate, result_call)


# ---------------------------------------------------------------------------
# Task 4.1: VerbPrepositionMutualInformationCalculator の契約テスト
# ---------------------------------------------------------------------------


def test_vp_mi_is_subclass_of_abstract():
    """`VerbPrepositionMutualInformationCalculator` が抽象基底クラスのサブクラスであることを確認する"""
    assert issubclass(VerbPrepositionMutualInformationCalculator, VerbConstructionAssociationMeasureCalculator)


# ---------------------------------------------------------------------------
# Task 4.2: VerbPrepositionMutualInformationCalculator の計算ロジック・境界値テスト
# ---------------------------------------------------------------------------


def _make_vp_freq_table() -> pd.DataFrame:
    """4行の MultiIndex freq_table フィクスチャ (N=10)

    Row 0 (eat,   v-obl[to]):      vcf=2, vf=6  → preposition="to",  pf(to)=3
    Row 1 (eat,   v-obj-obl[for]): vcf=3, vf=6  → preposition="for", pf(for)=7
    Row 2 (drink, v-obl[to]):      vcf=1, vf=5  → preposition="to",  pf(to)=3
    Row 3 (drink, v-obl[for]):     vcf=4, vf=5  → preposition="for", pf(for)=7

    PMI(eat,   to)  = log2(2*10 / (6*3))  = log2(20/18)
    PMI(eat,   for) = log2(3*10 / (6*7))  = log2(30/42)
    PMI(drink, to)  = log2(1*10 / (5*3))  = log2(10/15)
    PMI(drink, for) = log2(4*10 / (5*7))  = log2(40/35)
    """
    index = pd.MultiIndex.from_tuples(
        [
            ("eat", "v-obl[to]", "eat_v-obl[to]"),
            ("eat", "v-obj-obl[for]", "eat_v-obj-obl[for]"),
            ("drink", "v-obl[to]", "drink_v-obl[to]"),
            ("drink", "v-obl[for]", "drink_v-obl[for]"),
        ],
        names=["verb", "construction", "verb_construction"],
    )
    return pd.DataFrame(
        {
            "verb_construction_frequency": [2, 3, 1, 4],
            "verb_frequency": [6, 6, 5, 5],
            "construction_frequency": [3, 7, 3, 7],
        },
        index=index,
    )


def test_vp_mi_calculate_adds_pmi_column():
    """正常入力で `pmi` 列が追加された DataFrame が返されることを確認する"""
    calc = VerbPrepositionMutualInformationCalculator()
    result = calc.calculate(_make_vp_freq_table())
    assert "pmi" in result.columns


def test_vp_mi_calculate_adds_verb_preposition_frequency_column():
    """`verb_preposition_frequency` 列が追加されることを確認する"""
    calc = VerbPrepositionMutualInformationCalculator()
    result = calc.calculate(_make_vp_freq_table())
    assert "verb_preposition_frequency" in result.columns


def test_vp_mi_calculate_adds_preposition_frequency_column():
    """`preposition_frequency` 列が追加されることを確認する"""
    calc = VerbPrepositionMutualInformationCalculator()
    result = calc.calculate(_make_vp_freq_table())
    assert "preposition_frequency" in result.columns


def test_vp_mi_calculate_correct_pmi_values():
    """具体的な数値で PMI = log2(f(v,p)·N / (f(v)·f(p))) の計算値を検証する"""
    import numpy as np

    calc = VerbPrepositionMutualInformationCalculator()
    result = calc.calculate(_make_vp_freq_table())

    expected = [
        np.log2(20 / 18),
        np.log2(30 / 42),
        np.log2(10 / 15),
        np.log2(40 / 35),
    ]
    for i, exp in enumerate(expected):
        assert result["pmi"].iloc[i] == pytest.approx(exp, abs=1e-9)


def test_vp_mi_calculate_correct_preposition_frequency():
    """preposition_frequency が同一前置詞を持つ行の vcf 合計と一致することを確認する"""
    calc = VerbPrepositionMutualInformationCalculator()
    result = calc.calculate(_make_vp_freq_table())

    # pf(to) = 2 + 1 = 3, pf(for) = 3 + 4 = 7
    assert result["preposition_frequency"].iloc[0] == pytest.approx(3)   # "to"
    assert result["preposition_frequency"].iloc[1] == pytest.approx(7)   # "for"
    assert result["preposition_frequency"].iloc[2] == pytest.approx(3)   # "to"
    assert result["preposition_frequency"].iloc[3] == pytest.approx(7)   # "for"


def test_vp_mi_calculate_nan_when_no_obl_preposition():
    """`obl[prep]` を含まない construction 行の pmi が NaN になることを確認する"""
    index = pd.MultiIndex.from_tuples(
        [("eat", "v-obj", "eat_v-obj")],
        names=["verb", "construction", "verb_construction"],
    )
    df = pd.DataFrame(
        {
            "verb_construction_frequency": [3],
            "verb_frequency": [5],
            "construction_frequency": [4],
        },
        index=index,
    )
    calc = VerbPrepositionMutualInformationCalculator()
    result = calc.calculate(df)
    assert math.isnan(result["pmi"].iloc[0])


def test_vp_mi_calculate_nan_when_denominator_zero():
    """分母がゼロになる行（verb_frequency=0）で pmi が NaN になることを確認する"""
    index = pd.MultiIndex.from_tuples(
        [("eat", "v-obl[to]", "eat_v-obl[to]")],
        names=["verb", "construction", "verb_construction"],
    )
    df = pd.DataFrame(
        {
            "verb_construction_frequency": [1],
            "verb_frequency": [0],
            "construction_frequency": [1],
        },
        index=index,
    )
    calc = VerbPrepositionMutualInformationCalculator()
    result = calc.calculate(df)
    assert math.isnan(result["pmi"].iloc[0])


def test_vp_mi_calculate_does_not_modify_input():
    """入力 DataFrame が変更されないことを確認する"""
    df = _make_vp_freq_table()
    original_columns = list(df.columns)
    calc = VerbPrepositionMutualInformationCalculator()
    _ = calc.calculate(df)
    assert list(df.columns) == original_columns
    assert "pmi" not in df.columns


def test_vp_mi_calculate_raises_value_error_missing_columns():
    """必要列が欠損する場合に `ValueError` が発生することを確認する"""
    calc = VerbPrepositionMutualInformationCalculator()
    df = pd.DataFrame({"verb_construction_frequency": [1]})
    with pytest.raises(ValueError):
        calc.calculate(df)


def test_vp_mi_no_temp_preposition_column_in_output():
    """内部作業列 `_preposition` が出力 DataFrame に残らないことを確認する"""
    calc = VerbPrepositionMutualInformationCalculator()
    result = calc.calculate(_make_vp_freq_table())
    assert "_preposition" not in result.columns


def test_vp_mi_ppmi_clips_negative_values():
    """`use_ppmi=True` のとき負の PMI が 0 にクリップされることを確認する"""
    calc = VerbPrepositionMutualInformationCalculator(use_ppmi=True)
    result = calc.calculate(_make_vp_freq_table())
    assert (result["pmi"].dropna() >= 0).all()


def test_vp_mi_ppmi_preserves_positive_values():
    """`use_ppmi=True` のとき正の PMI 値が変化しないことを確認する"""
    import numpy as np

    calc_pmi = VerbPrepositionMutualInformationCalculator(use_ppmi=False)
    calc_ppmi = VerbPrepositionMutualInformationCalculator(use_ppmi=True)
    df = _make_vp_freq_table()
    pmi_result = calc_pmi.calculate(df)
    ppmi_result = calc_ppmi.calculate(df)

    positive_mask = pmi_result["pmi"] > 0
    for i in pmi_result[positive_mask].index:
        assert ppmi_result.loc[i, "pmi"] == pytest.approx(pmi_result.loc[i, "pmi"], abs=1e-9)


def test_vp_mi_call_same_as_calculate():
    """`__call__` が `calculate` と同じ結果を返すことを確認する"""
    calc = VerbPrepositionMutualInformationCalculator()
    df = _make_vp_freq_table()
    result_calculate = calc.calculate(df)
    result_call = calc(df)
    pd.testing.assert_frame_equal(result_calculate, result_call)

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
    """正常入力で `pmi_1` 列が追加された DataFrame が返されることを確認する"""
    calc = VerbPrepositionMutualInformationCalculator()
    result = calc.calculate(_make_vp_freq_table())
    assert "pmi_1" in result.columns


def test_vp_mi_calculate_adds_verb_preposition_frequency_column():
    """`verb_preposition_frequency_1` 列が追加されることを確認する"""
    calc = VerbPrepositionMutualInformationCalculator()
    result = calc.calculate(_make_vp_freq_table())
    assert "verb_preposition_frequency_1" in result.columns


def test_vp_mi_calculate_adds_preposition_frequency_column():
    """`preposition_frequency_1` 列が追加されることを確認する"""
    calc = VerbPrepositionMutualInformationCalculator()
    result = calc.calculate(_make_vp_freq_table())
    assert "preposition_frequency_1" in result.columns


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
        assert result["pmi_1"].iloc[i] == pytest.approx(exp, abs=1e-9)


def test_vp_mi_calculate_correct_preposition_frequency():
    """preposition_frequency_1 が同一前置詞を持つ行の vcf 合計と一致することを確認する"""
    calc = VerbPrepositionMutualInformationCalculator()
    result = calc.calculate(_make_vp_freq_table())

    # pf(to) = 2 + 1 = 3, pf(for) = 3 + 4 = 7
    assert result["preposition_frequency_1"].iloc[0] == pytest.approx(3)  # "to"
    assert result["preposition_frequency_1"].iloc[1] == pytest.approx(7)  # "for"
    assert result["preposition_frequency_1"].iloc[2] == pytest.approx(3)  # "to"
    assert result["preposition_frequency_1"].iloc[3] == pytest.approx(7)  # "for"


def test_vp_mi_calculate_nan_when_no_obl_preposition():
    """`obl[prep]` を含まない construction 行の `pmi_1` が NaN になることを確認する"""
    index = pd.MultiIndex.from_tuples(
        [
            ("eat", "v-obl[to]", "eat_v-obl[to]"),
            ("eat", "v-obj", "eat_v-obj"),
        ],
        names=["verb", "construction", "verb_construction"],
    )
    df = pd.DataFrame(
        {
            "verb_construction_frequency": [3, 2],
            "verb_frequency": [5, 5],
            "construction_frequency": [3, 2],
        },
        index=index,
    )
    calc = VerbPrepositionMutualInformationCalculator()
    result = calc.calculate(df)
    assert "pmi_1" in result.columns
    assert math.isnan(result["pmi_1"].iloc[1])


def test_vp_mi_calculate_keeps_pmi_columns_when_input_has_no_obl_preposition():
    """入力全体に `obl[prep]` が存在しない場合でも `pmi_1` 列が作られ、すべて NaN になることを確認する"""
    index = pd.MultiIndex.from_tuples(
        [
            ("eat", "v-obj", "eat_v-obj"),
            ("give", "v-iobj-obj", "give_v-iobj-obj"),
        ],
        names=["verb", "construction", "verb_construction"],
    )
    df = pd.DataFrame(
        {
            "verb_construction_frequency": [2, 4],
            "verb_frequency": [5, 7],
            "construction_frequency": [2, 4],
        },
        index=index,
    )
    calc = VerbPrepositionMutualInformationCalculator()
    result = calc.calculate(df)

    assert "pmi_1" in result.columns
    assert result["pmi_1"].isna().all()
    assert "preposition_frequency_1" in result.columns
    assert result["preposition_frequency_1"].isna().all()


def test_vp_mi_calculate_keeps_pmi_columns_when_input_has_obl_w_o_preposition():
    """入力全体に `obl` が存在するが、補助タグがない場合でも `pmi_1` 列が作られ、すべて NaN になることを確認する"""
    index = pd.MultiIndex.from_tuples(
        [
            ("eat", "v-obl", "eat_v-obl"),
            ("give", "v-iobj-obl", "give_v-iobj-obl"),
        ],
        names=["verb", "construction", "verb_construction"],
    )
    df = pd.DataFrame(
        {
            "verb_construction_frequency": [2, 4],
            "verb_frequency": [5, 7],
            "construction_frequency": [2, 4],
        },
        index=index,
    )
    calc = VerbPrepositionMutualInformationCalculator()
    result = calc.calculate(df)

    assert "pmi_1" in result.columns
    assert result["pmi_1"].isna().all()
    assert "preposition_frequency_1" in result.columns
    assert result["preposition_frequency_1"].isna().all()


def test_vp_mi_calculate_nan_when_denominator_zero():
    """分母がゼロになる行（verb_frequency=0）で `pmi_1` が NaN になることを確認する"""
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
    assert math.isnan(result["pmi_1"].iloc[0])


def test_vp_mi_calculate_does_not_modify_input():
    """入力 DataFrame が変更されないことを確認する"""
    df = _make_vp_freq_table()
    original_columns = list(df.columns)
    calc = VerbPrepositionMutualInformationCalculator()
    _ = calc.calculate(df)
    assert list(df.columns) == original_columns
    assert "pmi_1" not in df.columns


def test_vp_mi_calculate_raises_value_error_missing_columns():
    """必要列が欠損する場合に `ValueError` が発生することを確認する"""
    calc = VerbPrepositionMutualInformationCalculator()
    df = pd.DataFrame({"verb_construction_frequency": [1]})
    with pytest.raises(ValueError):
        calc.calculate(df)


def test_vp_mi_ppmi_clips_negative_values():
    """`use_ppmi=True` のとき負の PMI が 0 にクリップされることを確認する"""
    calc = VerbPrepositionMutualInformationCalculator(use_ppmi=True)
    result = calc.calculate(_make_vp_freq_table())
    assert (result["pmi_1"].dropna() >= 0).all()


def test_vp_mi_ppmi_preserves_positive_values():
    """`use_ppmi=True` のとき正の PMI 値が変化しないことを確認する"""

    calc_pmi = VerbPrepositionMutualInformationCalculator(use_ppmi=False)
    calc_ppmi = VerbPrepositionMutualInformationCalculator(use_ppmi=True)
    df = _make_vp_freq_table()
    pmi_result = calc_pmi.calculate(df)
    ppmi_result = calc_ppmi.calculate(df)

    positive_mask = pmi_result["pmi_1"] > 0
    for idx in pmi_result[positive_mask].index:
        assert ppmi_result.loc[idx, "pmi_1"] == pytest.approx(pmi_result.loc[idx, "pmi_1"], abs=1e-9)


def test_vp_mi_call_same_as_calculate():
    """`__call__` が `calculate` と同じ結果を返すことを確認する"""
    calc = VerbPrepositionMutualInformationCalculator()
    df = _make_vp_freq_table()
    result_calculate = calc.calculate(df)
    result_call = calc(df)
    pd.testing.assert_frame_equal(result_calculate, result_call)


def test_vp_mi_single_obl_rows_have_no_pmi_2_column():
    """単一 obl のみの入力では `pmi_2` 列が生成されないことを確認する"""
    calc = VerbPrepositionMutualInformationCalculator()
    result = calc.calculate(_make_vp_freq_table())
    assert "pmi_2" not in result.columns


# ---------------------------------------------------------------------------
# Task 4.3: VerbPrepositionMutualInformationCalculator の multi-obl テスト
# ---------------------------------------------------------------------------


def _make_multi_obl_freq_table() -> pd.DataFrame:
    """multi-obl 構文を含む 3 行フィクスチャ (N=9)

    Row 0 (eat,   v-obl[to]-obl[for]): vcf=2, vf=8  → preps=["to", "for"]
    Row 1 (eat,   v-obl[for]):          vcf=4, vf=8  → preps=["for"]
    Row 2 (drink, v-obl[to]):           vcf=3, vf=5  → preps=["to"]

    位置非依存の前置詞頻度:
      f("to")  = 2 (Row 0) + 3 (Row 2) = 5
      f("for") = 2 (Row 0) + 4 (Row 1) = 6

    calculate_verb_preposition_table による construction 非依存の (動詞, 前置詞) 頻度:
      f(eat, to)  = 2                (Row 0 のみ)
      f(eat, for) = 2 (Row 0) + 4 (Row 1) = 6   ← 複数 construction にまたがって合算
      f(drink, to) = 3               (Row 2 のみ)

    pmi_i は calculate_verb_preposition_table の (動詞, 前置詞) 単位の値をそのまま参照する。
    Row 0 と Row 1 はいずれも (eat, for) を含むため、pmi_2(Row 0) == pmi_1(Row 1) になる。

    pmi_1 (1番目の obl):
      Row 0 → "to":  f(eat,to)=2  → log2(2*9 / (8*5)) = log2(18/40)
      Row 1 → "for": f(eat,for)=6 → log2(6*9 / (8*6)) = log2(54/48) = log2(9/8)
      Row 2 → "to":  f(drink,to)=3 → log2(3*9 / (5*5)) = log2(27/25)

    pmi_2 (2番目の obl, Row 0 のみ存在):
      Row 0 → "for": f(eat,for)=6 → log2(6*9 / (8*6)) = log2(54/48) = log2(9/8)
      Row 1 → NaN   (2番目の obl なし)
      Row 2 → NaN   (2番目の obl なし)
    """
    index = pd.MultiIndex.from_tuples(
        [
            ("eat", "v-obl[to]-obl[for]", "eat_v-obl[to]-obl[for]"),
            ("eat", "v-obl[for]", "eat_v-obl[for]"),
            ("drink", "v-obl[to]", "drink_v-obl[to]"),
        ],
        names=["verb", "construction", "verb_construction"],
    )
    return pd.DataFrame(
        {
            "verb_construction_frequency": [2, 4, 3],
            "verb_frequency": [8, 8, 5],
            "construction_frequency": [2, 4, 3],
        },
        index=index,
    )


def test_vp_mi_multi_obl_adds_pmi_2_column():
    """multi-obl フィクスチャで `pmi_2` 列が追加されることを確認する"""
    calc = VerbPrepositionMutualInformationCalculator()
    result = calc.calculate(_make_multi_obl_freq_table())
    assert "pmi_2" in result.columns


def test_vp_mi_multi_obl_correct_preposition_frequency():
    """f("to")=5, f("for")=6 が preposition_frequency_1/2 に正しく反映されることを確認する"""
    calc = VerbPrepositionMutualInformationCalculator()
    result = calc.calculate(_make_multi_obl_freq_table())

    # Row 0 (v-obl[to]-obl[for]): pf_1=f("to")=5, pf_2=f("for")=6
    assert result["preposition_frequency_1"].iloc[0] == pytest.approx(5)  # "to"
    assert result["preposition_frequency_2"].iloc[0] == pytest.approx(6)  # "for"
    # Row 1 (v-obl[for]): pf_1=f("for")=6
    assert result["preposition_frequency_1"].iloc[1] == pytest.approx(6)  # "for"
    # Row 2 (v-obl[to]): pf_1=f("to")=5
    assert result["preposition_frequency_1"].iloc[2] == pytest.approx(5)  # "to"


def test_vp_mi_multi_obl_correct_pmi_1_values():
    """`pmi_1` の 3 行が正しい PMI 値であることを確認する"""
    import numpy as np

    calc = VerbPrepositionMutualInformationCalculator()
    result = calc.calculate(_make_multi_obl_freq_table())

    expected_pmi_1 = [
        np.log2(18 / 40),  # Row 0: (eat, to)  → f(eat,to)=2  → log2(2*9 / (8*5))
        np.log2(9 / 8),  # Row 1: (eat, for) → f(eat,for)=6 → log2(6*9 / (8*6)) = log2(54/48)
        np.log2(27 / 25),  # Row 2: (drink, to) → f(drink,to)=3 → log2(3*9 / (5*5))
    ]
    for i, exp in enumerate(expected_pmi_1):
        assert result["pmi_1"].iloc[i] == pytest.approx(exp, abs=1e-9)


def test_vp_mi_multi_obl_correct_pmi_2_values():
    """`pmi_2`: Row 0 のみ値あり、Row 1-2 は NaN であることを確認する"""
    import numpy as np

    calc = VerbPrepositionMutualInformationCalculator()
    result = calc.calculate(_make_multi_obl_freq_table())

    # Row 0: (eat, for) → f(eat,for)=6 (Row 0 の 2 + Row 1 の 4 を合算) → log2(6*9 / (8*6)) = log2(54/48)
    assert result["pmi_2"].iloc[0] == pytest.approx(np.log2(9 / 8), abs=1e-9)
    assert math.isnan(result["pmi_2"].iloc[1])
    assert math.isnan(result["pmi_2"].iloc[2])


# ---------------------------------------------------------------------------
# Task 1.2: calculate が calculate_verb_preposition_table を参照することの追加テスト
# ---------------------------------------------------------------------------


def test_vp_mi_calculate_same_pair_across_constructions_matches_table():
    """同一 (verb, preposition) が複数 construction に現れる場合、全ての行で
    pmi_i が一致し、かつ calculate_verb_preposition_table の値と一致することを確認する"""
    calc = VerbPrepositionMutualInformationCalculator()
    df = _make_multi_obl_freq_table()
    result = calc.calculate(df)
    table = calc.calculate_verb_preposition_table(df)

    table_row = table[(table["verb"] == "eat") & (table["preposition"] == "for")]
    assert len(table_row) == 1
    expected_pmi = table_row["pmi"].iloc[0]

    # Row 0 の pmi_2 (eat, for) と Row 1 の pmi_1 (eat, for) は同じ (動詞, 前置詞) の組を参照する
    assert result["pmi_2"].iloc[0] == pytest.approx(expected_pmi, abs=1e-9)
    assert result["pmi_1"].iloc[1] == pytest.approx(expected_pmi, abs=1e-9)
    assert result["pmi_2"].iloc[0] == pytest.approx(result["pmi_1"].iloc[1], abs=1e-9)


def _make_duplicated_prep_single_row_table() -> pd.DataFrame:
    """1 construction 内で同じ前置詞が重複する 1 行フィクスチャ (N=4)

    Row 0 (wait, v-obl[during]-obl[during]): vcf=4, vf=15

    construction 内の重複前置詞は1回のみ数えるため:
      f(wait, during) = 4 (8 にはならない)
      f(during)        = 4
    """
    index = pd.MultiIndex.from_tuples(
        [("wait", "v-obl[during]-obl[during]", "wait_v-obl[during]-obl[during]")],
        names=["verb", "construction", "verb_construction"],
    )
    return pd.DataFrame(
        {
            "verb_construction_frequency": [4],
            "verb_frequency": [15],
            "construction_frequency": [4],
        },
        index=index,
    )


def test_vp_mi_calculate_duplicated_prep_within_construction():
    """obl[during]-obl[during] のように同じ前置詞が1行内で重複する場合、
    pmi_1 == pmi_2 かつ頻度が重複排除されていることを確認する"""
    calc = VerbPrepositionMutualInformationCalculator()
    df = _make_duplicated_prep_single_row_table()
    result = calc.calculate(df)
    table = calc.calculate_verb_preposition_table(df)

    table_row = table[(table["verb"] == "wait") & (table["preposition"] == "during")]
    assert len(table_row) == 1
    # 重複排除: f(wait, during) = 4 (vcf そのまま、2倍にならない)
    assert table_row["verb_preposition_frequency"].iloc[0] == pytest.approx(4)

    assert result["verb_preposition_frequency_1"].iloc[0] == pytest.approx(4)
    assert result["verb_preposition_frequency_2"].iloc[0] == pytest.approx(4)
    assert result["preposition_frequency_1"].iloc[0] == pytest.approx(4)
    assert result["preposition_frequency_2"].iloc[0] == pytest.approx(4)
    assert result["pmi_1"].iloc[0] == pytest.approx(result["pmi_2"].iloc[0], abs=1e-9)
    assert result["pmi_1"].iloc[0] == pytest.approx(table_row["pmi"].iloc[0], abs=1e-9)


def test_vp_mi_calculate_different_preps_independent_values_match_table():
    """1行に異なる前置詞が複数存在する場合、各前置詞が独立した値を持ち、
    それぞれ calculate_verb_preposition_table の値と一致することを確認する"""
    calc = VerbPrepositionMutualInformationCalculator()
    df = _make_multi_obl_freq_table()
    result = calc.calculate(df)
    table = calc.calculate_verb_preposition_table(df)

    to_row = table[(table["verb"] == "eat") & (table["preposition"] == "to")]
    for_row = table[(table["verb"] == "eat") & (table["preposition"] == "for")]

    # Row 0 (eat, v-obl[to]-obl[for]): pmi_1 は "to" 、pmi_2 は "for" の値を独立に持つ
    assert result["pmi_1"].iloc[0] == pytest.approx(to_row["pmi"].iloc[0], abs=1e-9)
    assert result["pmi_2"].iloc[0] == pytest.approx(for_row["pmi"].iloc[0], abs=1e-9)
    assert result["pmi_1"].iloc[0] != pytest.approx(result["pmi_2"].iloc[0], abs=1e-9)


# ---------------------------------------------------------------------------
# Task 1.1: calculate_verb_preposition_table の (verb, preposition) 単位 PMI テスト
# ---------------------------------------------------------------------------


def _make_vp_pair_table() -> pd.DataFrame:
    """construction 非依存の (verb, preposition) 集計を検証するための 6 行フィクスチャ (N=21)

    Row 0 (rely,  v-obl[on]):                  vcf=5, vf=20
    Row 1 (rely,  v-obl[on]-obl[in]):           vcf=2, vf=20
    Row 2 (rely,  v-obl[on]-comp[to-inf]):      vcf=1, vf=20
    Row 3 (look,  v-obl[at]):                   vcf=3, vf=10
    Row 4 (wait,  v-obl[during]-obl[during]):   vcf=4, vf=15  (同一前置詞が1 construction 内で重複)
    Row 5 (count, v-obl[on]):                   vcf=6, vf=12

    集計結果 (construction 非依存):
      f(rely, on)    = 5 + 2 + 1 = 8   (複数 construction にまたがって合算)
      f(rely, in)    = 2
      f(look, at)    = 3
      f(wait, during)= 4               (重複前置詞は1回のみカウント)
      f(count, on)   = 6

      f(on)     = f(rely,on) + f(count,on) = 8 + 6 = 14  (verb をまたいで合算)
      f(in)     = 2
      f(at)     = 3
      f(during) = 4

      N = 5+2+1+3+4+6 = 21
    """
    index = pd.MultiIndex.from_tuples(
        [
            ("rely", "v-obl[on]", "rely_v-obl[on]"),
            ("rely", "v-obl[on]-obl[in]", "rely_v-obl[on]-obl[in]"),
            ("rely", "v-obl[on]-comp[to-inf]", "rely_v-obl[on]-comp[to-inf]"),
            ("look", "v-obl[at]", "look_v-obl[at]"),
            ("wait", "v-obl[during]-obl[during]", "wait_v-obl[during]-obl[during]"),
            ("count", "v-obl[on]", "count_v-obl[on]"),
        ],
        names=["verb", "construction", "verb_construction"],
    )
    return pd.DataFrame(
        {
            "verb_construction_frequency": [5, 2, 1, 3, 4, 6],
            "verb_frequency": [20, 20, 20, 10, 15, 12],
        },
        index=index,
    )


def test_vp_table_aggregates_same_pair_across_constructions():
    """複数 construction にまたがる同一 (verb, preposition) の頻度が合算されることを確認する"""
    calc = VerbPrepositionMutualInformationCalculator()
    result = calc.calculate_verb_preposition_table(_make_vp_pair_table())

    row = result[(result["verb"] == "rely") & (result["preposition"] == "on")]
    assert len(row) == 1
    assert row["verb_preposition_frequency"].iloc[0] == pytest.approx(8)

    # 手計算: PMI(rely, on) = log2(8*21 / (20*14)) = log2(168/280) = log2(0.6)
    expected_pmi = math.log2(8 * 21 / (20 * 14))
    assert row["pmi"].iloc[0] == pytest.approx(expected_pmi, abs=1e-9)


def test_vp_table_deduplicates_repeated_preposition_within_construction():
    """1つの construction 内で同じ前置詞が重複する場合、1回のみカウントされることを確認する"""
    calc = VerbPrepositionMutualInformationCalculator()
    result = calc.calculate_verb_preposition_table(_make_vp_pair_table())

    row = result[(result["verb"] == "wait") & (result["preposition"] == "during")]
    assert len(row) == 1
    # v-obl[during]-obl[during] は1回のみカウント: f(wait,during) = 4 (vcf そのまま、2倍にならない)
    assert row["verb_preposition_frequency"].iloc[0] == pytest.approx(4)
    assert row["preposition_frequency"].iloc[0] == pytest.approx(4)

    expected_pmi = math.log2(4 * 21 / (15 * 4))
    assert row["pmi"].iloc[0] == pytest.approx(expected_pmi, abs=1e-9)


def test_vp_table_columns_one_row_per_pair_and_preposition_frequency_across_verbs():
    """出力列・(verb, preposition) ごとに1行・f(p) が verb をまたいで集計されることを確認する"""
    calc = VerbPrepositionMutualInformationCalculator()
    result = calc.calculate_verb_preposition_table(_make_vp_pair_table())

    expected_columns = [
        "verb",
        "preposition",
        "verb_preposition_frequency",
        "verb_frequency",
        "preposition_frequency",
        "pmi",
    ]
    assert list(result.columns) == expected_columns

    # 観測された (verb, preposition) の組: (rely,on) (rely,in) (look,at) (wait,during) (count,on)
    assert len(result) == 5
    assert not result.duplicated(subset=["verb", "preposition"]).any()

    # f(on) = f(rely,on) + f(count,on) = 8 + 6 = 14 は verb をまたいで両方の行に反映される
    rely_on = result[(result["verb"] == "rely") & (result["preposition"] == "on")]
    count_on = result[(result["verb"] == "count") & (result["preposition"] == "on")]
    assert rely_on["preposition_frequency"].iloc[0] == pytest.approx(14)
    assert count_on["preposition_frequency"].iloc[0] == pytest.approx(14)

    # RangeIndex かつ (verb, preposition) でソート済みであることを確認する
    assert list(result.index) == list(range(len(result)))
    sorted_pairs = list(zip(result["verb"], result["preposition"]))
    assert sorted_pairs == sorted(sorted_pairs)


def test_vp_table_nan_when_denominator_zero():
    """分母がゼロ（verb_frequency=0）になる組で `pmi` が NaN になることを確認する"""
    index = pd.MultiIndex.from_tuples(
        [("eat", "v-obl[to]", "eat_v-obl[to]")],
        names=["verb", "construction", "verb_construction"],
    )
    df = pd.DataFrame(
        {
            "verb_construction_frequency": [1],
            "verb_frequency": [0],
        },
        index=index,
    )
    calc = VerbPrepositionMutualInformationCalculator()
    result = calc.calculate_verb_preposition_table(df)

    assert len(result) == 1
    assert math.isnan(result["pmi"].iloc[0])
    assert result["verb_preposition_frequency"].iloc[0] == pytest.approx(1)


def test_vp_table_ppmi_clips_negative_values():
    """`use_ppmi=True` のとき負の PMI が 0 にクリップされ、既定では負値のままであることを確認する"""
    calc_pmi = VerbPrepositionMutualInformationCalculator(use_ppmi=False)
    calc_ppmi = VerbPrepositionMutualInformationCalculator(use_ppmi=True)
    df = _make_vp_pair_table()

    pmi_result = calc_pmi.calculate_verb_preposition_table(df)
    ppmi_result = calc_ppmi.calculate_verb_preposition_table(df)

    # PMI(rely, on) = log2(0.6) は負値 (既定 PMI で確認)
    rely_on_pmi = pmi_result[(pmi_result["verb"] == "rely") & (pmi_result["preposition"] == "on")]["pmi"].iloc[0]
    assert rely_on_pmi < 0

    assert (ppmi_result["pmi"].dropna() >= 0).all()

    rely_on_ppmi = ppmi_result[(ppmi_result["verb"] == "rely") & (ppmi_result["preposition"] == "on")]["pmi"].iloc[0]
    assert rely_on_ppmi == pytest.approx(0.0, abs=1e-9)


def test_vp_table_raises_value_error_missing_columns():
    """必要列が欠損する場合に `ValueError` が発生することを確認する"""
    calc = VerbPrepositionMutualInformationCalculator()
    df = pd.DataFrame({"verb_construction_frequency": [1]})
    with pytest.raises(ValueError):
        calc.calculate_verb_preposition_table(df)


def test_vp_table_does_not_mutate_input():
    """入力 DataFrame が変更されないことを確認する"""
    df = _make_vp_pair_table()
    original_columns = list(df.columns)
    original_values = df.copy(deep=True)
    calc = VerbPrepositionMutualInformationCalculator()

    _ = calc.calculate_verb_preposition_table(df)

    assert list(df.columns) == original_columns
    pd.testing.assert_frame_equal(df, original_values)


def test_vp_table_empty_when_no_obl_present():
    """obl がどの行にも存在しない場合、指定列を持つ空の DataFrame が返されることを確認する"""
    index = pd.MultiIndex.from_tuples(
        [("eat", "v-obj", "eat_v-obj")],
        names=["verb", "construction", "verb_construction"],
    )
    df = pd.DataFrame(
        {
            "verb_construction_frequency": [2],
            "verb_frequency": [5],
        },
        index=index,
    )
    calc = VerbPrepositionMutualInformationCalculator()
    result = calc.calculate_verb_preposition_table(df)

    expected_columns = [
        "verb",
        "preposition",
        "verb_preposition_frequency",
        "verb_frequency",
        "preposition_frequency",
        "pmi",
    ]
    assert list(result.columns) == expected_columns
    assert len(result) == 0

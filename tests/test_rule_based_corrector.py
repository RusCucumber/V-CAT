"""RuleBasedCorrector / PMIBasedOblRemover / OvertaggedElementRemover のユニットテスト"""

from __future__ import annotations

import math
from abc import ABCMeta

import pandas as pd
import pytest

from vsf_freq_counter.pipeline.verb_construction_correction_modules.rule_based_corrector import (
    PMIBasedOblRemover,
    RuleBasedCorrector,
)
from vsf_freq_counter.pipeline.verb_construction_correction_modules.rule_based_corrector import (
    OvertaggedElementRemover,
    _apply_overtag_reduction,
    _get_base_type,
)


# ---------------------------------------------------------------------------
# フィクスチャ
# ---------------------------------------------------------------------------


def _make_obl_freq_table() -> pd.DataFrame:
    """4行の MultiIndex 頻度テーブル (N=9)

    Row 0 (eat, v-obl[to]):     vcf=2, vf=5, cf=2
    Row 1 (eat, v-obl[for]):    vcf=3, vf=5, cf=3
    Row 2 (drink, v-obl[to]):   vcf=1, vf=4, cf=2
    Row 3 (drink, v-obl[about]):vcf=3, vf=4, cf=3

    N = 9
    f(to)    = 2 + 1 = 3
    f(for)   = 3
    f(about) = 3

    PMI(eat,   to)    = log2(2*9 / (5*3)) = log2(18/15) ≈ +0.263
    PMI(eat,   for)   = log2(3*9 / (5*3)) = log2(27/15) ≈ +0.848
    PMI(drink, to)    = log2(1*9 / (4*3)) = log2( 9/12) ≈ -0.415
    PMI(drink, about) = log2(3*9 / (4*3)) = log2(27/12) ≈ +1.170
    """
    index = pd.MultiIndex.from_tuples(
        [
            ("eat", "v-obl[to]", "eat_v-obl[to]"),
            ("eat", "v-obl[for]", "eat_v-obl[for]"),
            ("drink", "v-obl[to]", "drink_v-obl[to]"),
            ("drink", "v-obl[about]", "drink_v-obl[about]"),
        ],
        names=["verb", "construction", "verb_construction"],
    )
    return pd.DataFrame(
        {
            "verb_construction_frequency": [2, 3, 1, 3],
            "verb_frequency": [5, 5, 4, 4],
            "construction_frequency": [2, 3, 2, 3],
        },
        index=index,
    )


def _make_multi_obl_freq_table() -> pd.DataFrame:
    """複数 obl を持つ行を含む頻度テーブル (N=4)

    construction 非依存の (動詞, 前置詞) 単位 PMI では、"go" のみの2行だと
    f(to)=f(go,to), f(for)=f(go,for) となり、pmi(go,to)=pmi(go,for)=log2(N/vf)
    に退化してしまう（前置詞ごとに独立した値にならない）。前置詞 "to" に競合する
    別動詞 "run" の行を加えることで、"to" と "for" とで異なる PMI 値を持たせる。

    Row 0 (go,  v-obl[to]-obl[for]): vcf=1, vf=3, cf=1
    Row 1 (go,  v-obl[to]):           vcf=1, vf=3, cf=1
    Row 2 (run, v-obl[to]):           vcf=2, vf=2, cf=2

    N = 1 + 1 + 2 = 4
    f(go, to)  = 1 (Row 0) + 1 (Row 1) = 2
    f(go, for) = 1 (Row 0)
    f(to)  = f(go,to) + f(run,to) = 2 + 2 = 4
    f(for) = 1

    pmi_1 (go, v-obl[to]-obl[for]) = pmi(go, to)  = log2(2*4 / (3*4)) = log2(8/12)  ≈ -0.585
    pmi_2 (go, v-obl[to]-obl[for]) = pmi(go, for) = log2(1*4 / (3*1)) = log2(4/3)   ≈ +0.415
    pmi_1 (go, v-obl[to])          = pmi(go, to)  = log2(2*4 / (3*4)) = log2(8/12)  ≈ -0.585 (Row 0 の pmi_1 と同じ)
    pmi_1 (run, v-obl[to])         = pmi(run, to) = log2(2*4 / (2*4)) = log2(1)     =  0.0
    """
    index = pd.MultiIndex.from_tuples(
        [
            ("go", "v-obl[to]-obl[for]", "go_v-obl[to]-obl[for]"),
            ("go", "v-obl[to]", "go_v-obl[to]"),
            ("run", "v-obl[to]", "run_v-obl[to]"),
        ],
        names=["verb", "construction", "verb_construction"],
    )
    return pd.DataFrame(
        {
            "verb_construction_frequency": [1, 1, 2],
            "verb_frequency": [3, 3, 2],
            "construction_frequency": [1, 1, 2],
        },
        index=index,
    )


def _make_mixed_freq_table() -> pd.DataFrame:
    """obl なし行を含む頻度テーブル

    Row 0 (eat, v-obj):     vcf=4, vf=6, cf=5  ← obl なし → NaN PMI
    Row 1 (eat, v-obl[to]): vcf=2, vf=6, cf=2
    """
    index = pd.MultiIndex.from_tuples(
        [
            ("eat", "v-obj", "eat_v-obj"),
            ("eat", "v-obl[to]", "eat_v-obl[to]"),
        ],
        names=["verb", "construction", "verb_construction"],
    )
    return pd.DataFrame(
        {
            "verb_construction_frequency": [4, 2],
            "verb_frequency": [6, 6],
            "construction_frequency": [5, 2],
        },
        index=index,
    )


# ---------------------------------------------------------------------------
# Task 1: RuleBasedCorrector 抽象クラスの契約テスト
# ---------------------------------------------------------------------------


class TestRuleBasedCorrectorContract:
    def test_uses_abcmeta(self):
        """ABCMeta を metaclass として使用していることを確認する"""
        assert isinstance(RuleBasedCorrector, ABCMeta)

    def test_cannot_instantiate_directly(self):
        """直接インスタンス化すると TypeError が発生することを確認する"""
        with pytest.raises(TypeError):
            RuleBasedCorrector()  # type: ignore[abstract]

    def test_correct_is_abstract(self):
        """`correct` が __abstractmethods__ に含まれることを確認する"""
        assert "correct" in RuleBasedCorrector.__abstractmethods__

    def test_call_is_not_abstract(self):
        """`__call__` は抽象メソッドでないことを確認する"""
        assert "__call__" not in RuleBasedCorrector.__abstractmethods__

    def test_concrete_subclass_can_instantiate(self):
        """correct を実装した具体サブクラスはインスタンス化できることを確認する"""

        class Concrete(RuleBasedCorrector):
            def correct(self, freq_table: pd.DataFrame) -> pd.DataFrame:
                return freq_table.copy()

        assert Concrete() is not None

    def test_call_delegates_to_correct(self):
        """`__call__` が `correct` と同じ結果を返すことを確認する"""

        class Concrete(RuleBasedCorrector):
            def correct(self, freq_table: pd.DataFrame) -> pd.DataFrame:
                result = freq_table.copy()
                result["marker"] = 42
                return result

        c = Concrete()
        df = _make_obl_freq_table()
        pd.testing.assert_frame_equal(c.correct(df), c(df))


# ---------------------------------------------------------------------------
# Task 2: PMIBasedOblRemover プロパティテスト
# ---------------------------------------------------------------------------


class TestPMIBasedOblRemoverProperties:
    def test_threshold_stored(self):
        """`threshold` が正しく保持されることを確認する"""
        r = PMIBasedOblRemover(threshold=0.5)
        assert r.threshold == 0.5

    def test_use_ppmi_default_false(self):
        """`use_ppmi` のデフォルトが False であることを確認する"""
        r = PMIBasedOblRemover(threshold=1.0)
        assert r.use_ppmi is False

    def test_use_ppmi_stored(self):
        """`use_ppmi=True` が正しく保持されることを確認する"""
        r = PMIBasedOblRemover(threshold=1.0, use_ppmi=True)
        assert r.use_ppmi is True

    def test_threshold_negative(self):
        """負の閾値も正しく保持されることを確認する"""
        r = PMIBasedOblRemover(threshold=-1.0)
        assert r.threshold == -1.0

    def test_threshold_zero(self):
        """閾値 0.0 が正しく保持されることを確認する"""
        r = PMIBasedOblRemover(threshold=0.0)
        assert r.threshold == 0.0

    def test_is_subclass_of_rule_based_corrector(self):
        """`PMIBasedOblRemover` が `RuleBasedCorrector` のサブクラスであることを確認する"""
        assert issubclass(PMIBasedOblRemover, RuleBasedCorrector)


# ---------------------------------------------------------------------------
# Task 3: obl 除去の正常ケーステスト
# ---------------------------------------------------------------------------


class TestPMIBasedOblRemoverOblRemoval:
    def test_single_obl_removed_when_pmi_below_threshold(self):
        """PMI < threshold の obl[prep] が construction から除去されることを確認する

        PMI(drink, to) ≈ -0.415 < 0.0 → v-obl[to] → v
        """
        remover = PMIBasedOblRemover(threshold=0.0)
        result = remover.correct(_make_obl_freq_table())

        drink_constructions = [
            result.index.get_level_values("construction")[i]
            for i in range(len(result))
            if result.index.get_level_values("verb")[i] == "drink"
        ]
        assert "v-obl[to]" not in drink_constructions
        assert "v" in drink_constructions

    def test_obl_kept_when_pmi_above_threshold(self):
        """PMI > threshold の obl[prep] は除去されないことを確認する

        PMI(eat, to) ≈ +0.263 > 0.0 → v-obl[to] はそのまま
        """
        remover = PMIBasedOblRemover(threshold=0.0)
        result = remover.correct(_make_obl_freq_table())

        eat_constructions = [
            result.index.get_level_values("construction")[i]
            for i in range(len(result))
            if result.index.get_level_values("verb")[i] == "eat"
        ]
        assert "v-obl[to]" in eat_constructions

    def test_all_obls_kept_with_very_low_threshold(self):
        """非常に低い閾値では全行の construction が変化しないことを確認する"""
        remover = PMIBasedOblRemover(threshold=-999.0)
        original = _make_obl_freq_table()
        result = remover.correct(original)

        assert set(result.index) == set(original.index)

    def test_all_obls_removed_with_very_high_threshold(self):
        """非常に高い閾値では全 obl が除去されることを確認する

        全行の construction が "v" になり、verb ごとに集約される
        """
        remover = PMIBasedOblRemover(threshold=999.0)
        result = remover.correct(_make_obl_freq_table())

        constructions = set(result.index.get_level_values("construction"))
        assert constructions == {"v"}

    def test_all_obls_removed_vcf_summed_per_verb(self):
        """全 obl 除去後、同一 verb の vcf が合算されることを確認する

        eat の vcf = 2 + 3 = 5, drink の vcf = 1 + 3 = 4
        """
        remover = PMIBasedOblRemover(threshold=999.0)
        result = remover.correct(_make_obl_freq_table())

        assert result.loc[("eat", "v", "eat_v"), "verb_construction_frequency"] == 5
        assert result.loc[("drink", "v", "drink_v"), "verb_construction_frequency"] == 4

    def test_multi_obl_partial_removal(self):
        """複数 obl のうち閾値以下の obl だけ除去されることを確認する

        go の v-obl[to]-obl[for] に対して threshold=0.0 の場合:
          pmi_1 (go, to)  ≈ -0.585 < 0 → 除去
          pmi_2 (go, for) ≈ +0.415 > 0 → 保持
          結果: v-obl[for]
        """
        remover = PMIBasedOblRemover(threshold=0.0)
        result = remover.correct(_make_multi_obl_freq_table())

        constructions = set(result.index.get_level_values("construction"))
        assert "v-obl[for]" in constructions
        assert "v-obl[to]-obl[for]" not in constructions

    def test_non_obl_construction_unchanged(self):
        """obl を含まない construction (v-obj) は変更されないことを確認する"""
        remover = PMIBasedOblRemover(threshold=999.0)
        result = remover.correct(_make_mixed_freq_table())

        constructions = set(result.index.get_level_values("construction"))
        assert "v-obj" in constructions

    def test_verb_construction_index_updated(self):
        """construction 変更後、verb_construction も verb_construction=verb_construction の形式になることを確認する"""
        remover = PMIBasedOblRemover(threshold=0.0)
        result = remover.correct(_make_obl_freq_table())

        for idx in result.index:
            verb, construction, verb_construction = idx
            assert verb_construction == f"{verb}_{construction}"


# ---------------------------------------------------------------------------
# Task 4: 境界値テスト
# ---------------------------------------------------------------------------


class TestPMIBasedOblRemoverBoundary:
    def test_threshold_exactly_equals_pmi_not_removed(self):
        """PMI == threshold の場合、obl は除去されないことを確認する（strict less-than）

        PMI(eat, to) = log2(18/15) — 同値を閾値に設定すると保持される
        """
        exact_pmi = math.log2(18 / 15)
        remover = PMIBasedOblRemover(threshold=exact_pmi)
        result = remover.correct(_make_obl_freq_table())

        eat_constructions = [
            result.index.get_level_values("construction")[i]
            for i in range(len(result))
            if result.index.get_level_values("verb")[i] == "eat"
        ]
        assert "v-obl[to]" in eat_constructions

    def test_nan_pmi_row_not_removed(self):
        """NaN PMI (obl のない行) の obl は除去されないことを確認する

        v-obj の construction は PMI が NaN → 変更されず
        """
        remover = PMIBasedOblRemover(threshold=999.0)
        result = remover.correct(_make_mixed_freq_table())

        constructions = set(result.index.get_level_values("construction"))
        assert "v-obj" in constructions


# ---------------------------------------------------------------------------
# Task 5: 再集計テスト
# ---------------------------------------------------------------------------


class TestPMIBasedOblRemoverReaggregation:
    def test_reaggregation_sums_verb_construction_frequency(self):
        """再集計で同一キーの verb_construction_frequency が合算されることを確認する"""
        remover = PMIBasedOblRemover(threshold=999.0)
        result = remover.correct(_make_obl_freq_table())

        assert result.loc[("eat", "v", "eat_v"), "verb_construction_frequency"] == 5

    def test_verb_frequency_recomputed(self):
        """再集計後の verb_frequency が verb 単位の vcf 合計と一致することを確認する

        全 obl 除去後: eat の verb_frequency = 5, drink の verb_frequency = 4
        """
        remover = PMIBasedOblRemover(threshold=999.0)
        result = remover.correct(_make_obl_freq_table())

        assert result.loc[("eat", "v", "eat_v"), "verb_frequency"] == 5
        assert result.loc[("drink", "v", "drink_v"), "verb_frequency"] == 4

    def test_construction_frequency_recomputed(self):
        """再集計後の construction_frequency が construction 単位の vcf 合計と一致することを確認する

        全 obl 除去後: construction="v" に全行が集約される
        construction_frequency("v") = 5 + 4 = 9
        """
        remover = PMIBasedOblRemover(threshold=999.0)
        result = remover.correct(_make_obl_freq_table())

        assert result.loc[("eat", "v", "eat_v"), "construction_frequency"] == 9
        assert result.loc[("drink", "v", "drink_v"), "construction_frequency"] == 9

    def test_output_column_order(self):
        """出力列が [verb_construction_frequency, verb_frequency, construction_frequency] の順であることを確認する"""
        remover = PMIBasedOblRemover(threshold=0.0)
        result = remover.correct(_make_obl_freq_table())

        assert list(result.columns) == ["verb_construction_frequency", "verb_frequency", "construction_frequency"]

    def test_output_contains_no_pmi_columns(self):
        """出力に PMI 関連列が含まれないことを確認する"""
        remover = PMIBasedOblRemover(threshold=0.0)
        result = remover.correct(_make_obl_freq_table())

        for col in result.columns:
            assert not col.startswith("pmi_")
            assert not col.startswith("verb_preposition_frequency_")
            assert not col.startswith("preposition_frequency_")


# ---------------------------------------------------------------------------
# Task 6: 入力バリデーションテスト
# ---------------------------------------------------------------------------


class TestPMIBasedOblRemoverValidation:
    def _make_minimal_index(self) -> pd.MultiIndex:
        return pd.MultiIndex.from_tuples(
            [("go", "v", "go_v")],
            names=["verb", "construction", "verb_construction"],
        )

    def test_raises_on_missing_verb_construction_frequency(self):
        """verb_construction_frequency が欠けている場合 ValueError が発生することを確認する"""
        df = pd.DataFrame(
            {"verb_frequency": [1], "construction_frequency": [1]},
            index=self._make_minimal_index(),
        )
        with pytest.raises(ValueError, match="verb_construction_frequency"):
            PMIBasedOblRemover(threshold=0.0).correct(df)

    def test_raises_on_missing_verb_frequency(self):
        """verb_frequency が欠けている場合 ValueError が発生することを確認する"""
        df = pd.DataFrame(
            {"verb_construction_frequency": [1], "construction_frequency": [1]},
            index=self._make_minimal_index(),
        )
        with pytest.raises(ValueError, match="verb_frequency"):
            PMIBasedOblRemover(threshold=0.0).correct(df)

    def test_raises_on_missing_construction_frequency(self):
        """construction_frequency が欠けている場合 ValueError が発生することを確認する"""
        df = pd.DataFrame(
            {"verb_construction_frequency": [1], "verb_frequency": [1]},
            index=self._make_minimal_index(),
        )
        with pytest.raises(ValueError, match="construction_frequency"):
            PMIBasedOblRemover(threshold=0.0).correct(df)

    def test_raises_when_all_required_columns_missing(self):
        """全必須列が欠けている場合 ValueError が発生することを確認する"""
        df = pd.DataFrame({"other": [1]}, index=self._make_minimal_index())
        with pytest.raises(ValueError):
            PMIBasedOblRemover(threshold=0.0).correct(df)


# ---------------------------------------------------------------------------
# Task 7: 入力不変性テスト
# ---------------------------------------------------------------------------


class TestPMIBasedOblRemoverImmutability:
    def test_original_df_columns_not_modified(self):
        """元の DataFrame に PMI 列が追加されないことを確認する"""
        df = _make_obl_freq_table()
        original_columns = list(df.columns)
        PMIBasedOblRemover(threshold=0.0).correct(df)
        assert list(df.columns) == original_columns

    def test_original_df_index_not_modified(self):
        """元の DataFrame のインデックスが変更されないことを確認する"""
        df = _make_obl_freq_table()
        original_index = df.index.tolist()
        PMIBasedOblRemover(threshold=0.0).correct(df)
        assert df.index.tolist() == original_index

    def test_original_df_values_not_modified(self):
        """元の DataFrame の値が変更されないことを確認する"""
        df = _make_obl_freq_table()
        original_vcf = df["verb_construction_frequency"].tolist()
        PMIBasedOblRemover(threshold=0.0).correct(df)
        assert df["verb_construction_frequency"].tolist() == original_vcf


# ---------------------------------------------------------------------------
# Task 8: __call__ エイリアステスト
# ---------------------------------------------------------------------------


class TestPMIBasedOblRemoverCallAlias:
    def test_call_equals_correct(self):
        """`__call__` が `correct` と同一の結果を返すことを確認する"""
        remover = PMIBasedOblRemover(threshold=0.0)
        df = _make_obl_freq_table()
        pd.testing.assert_frame_equal(remover.correct(df), remover(df))


# ---------------------------------------------------------------------------
# OvertaggedElementRemover テスト用フィクスチャ
# ---------------------------------------------------------------------------


def _make_correction_df(
    constructions: list[str],
    indexed_tokens: list[dict],
    is_correct: list[int],
    verbs: list[str] | None = None,
) -> pd.DataFrame:
    n = len(constructions)
    return pd.DataFrame(
        {
            "verb": verbs if verbs is not None else ["go"] * n,
            "construction": constructions,
            "indexed_token": indexed_tokens,
            "is_correct": is_correct,
        }
    )


# ---------------------------------------------------------------------------
# Task A: _get_base_type 単体テスト
# ---------------------------------------------------------------------------


class TestGetBaseType:
    def test_element_without_bracket(self):
        assert _get_base_type("obj") == "obj"

    def test_element_with_simple_bracket(self):
        assert _get_base_type("obl[in]") == "obl"

    def test_element_with_hyphenated_bracket(self):
        assert _get_base_type("comp[bare-inf]") == "comp"

    def test_compound_prt(self):
        assert _get_base_type("compound:prt") == "compound:prt"

    def test_verb_element(self):
        assert _get_base_type("v") == "v"

    def test_comp_with_dash_prefix(self):
        assert _get_base_type("comp[-ing]") == "comp"

    def test_vcop(self):
        assert _get_base_type("vcop") == "vcop"

    def test_obl_with_preposition(self):
        assert _get_base_type("obl[on]") == "obl"


# ---------------------------------------------------------------------------
# Task B: _apply_overtag_reduction — 変化なしケース
# ---------------------------------------------------------------------------


class TestApplyOvertagReductionNoChange:
    def test_only_verb_element(self):
        assert _apply_overtag_reduction(["v"]) == [0]

    def test_one_verb_arg(self):
        assert _apply_overtag_reduction(["v", "obj"]) == [0, 1]

    def test_two_verb_args_same_type(self):
        assert _apply_overtag_reduction(["v", "obl[in]", "obl[on]"]) == [0, 1, 2]

    def test_two_verb_args_different_types(self):
        assert _apply_overtag_reduction(["v", "obj", "comp"]) == [0, 1, 2]

    def test_compound_prt_not_counted_as_verb_arg(self):
        """compound:prt は verb arg にカウントしないため、obj+obl の2つで変化なし"""
        result = _apply_overtag_reduction(["v", "compound:prt", "obj", "obl[in]"])
        assert result == [0, 1, 2, 3]

    def test_compound_prt_with_two_verb_args(self):
        result = _apply_overtag_reduction(["v", "obj", "compound:prt", "comp"])
        assert result == [0, 1, 2, 3]

    def test_empty_elements(self):
        assert _apply_overtag_reduction([]) == []

    def test_vcop_not_a_verb_arg(self):
        """vcop は verb arg でないため、obj+comp の2つで変化なし"""
        assert _apply_overtag_reduction(["vcop", "obj", "comp"]) == [0, 1, 2]


# ---------------------------------------------------------------------------
# Task C: _apply_overtag_reduction — Rule a（同一 base type）
# ---------------------------------------------------------------------------


class TestApplyOvertagReductionRuleA:
    def test_three_obj_keeps_first_two(self):
        """v-obj-obj-obj → v-obj-obj"""
        result = _apply_overtag_reduction(["v", "obj", "obj", "obj"])
        assert result == [0, 1, 2]

    def test_four_obj_keeps_first_two(self):
        """v-obj-obj-obj-obj → v-obj-obj"""
        result = _apply_overtag_reduction(["v", "obj", "obj", "obj", "obj"])
        assert result == [0, 1, 2]

    def test_three_obl_with_brackets(self):
        """v-obl[on]-obl[in]-obl[up] → v-obl[on]-obl[in]"""
        result = _apply_overtag_reduction(["v", "obl[on]", "obl[in]", "obl[up]"])
        assert result == [0, 1, 2]

    def test_four_comp_with_brackets(self):
        """v-comp[-ing]-comp[that]-comp-comp[bare-inf] → v-comp[-ing]-comp[that]"""
        result = _apply_overtag_reduction(["v", "comp[-ing]", "comp[that]", "comp", "comp[bare-inf]"])
        assert result == [0, 1, 2]

    def test_verb_element_always_preserved(self):
        result = _apply_overtag_reduction(["v", "obj", "obj", "obj"])
        assert 0 in result

    def test_compound_prt_preserved_in_rule_a(self):
        """compound:prt は除去されない"""
        result = _apply_overtag_reduction(["v", "obj", "compound:prt", "obj", "obj"])
        # obj は3つ → Rule a: 最初の2つを保持 → idx 1, 3 を保持。compound:prt (idx 2) は常に保持
        assert 0 in result  # v
        assert 1 in result  # 1st obj
        assert 2 in result  # compound:prt
        assert 3 in result  # 2nd obj
        assert 4 not in result  # 3rd obj は削除

    def test_result_length_reduced(self):
        result = _apply_overtag_reduction(["v", "obj", "obj", "obj"])
        assert len(result) == 3  # v + 2 obj

    def test_three_comp(self):
        """v-comp-comp-comp → v-comp-comp"""
        result = _apply_overtag_reduction(["v", "comp", "comp", "comp"])
        assert result == [0, 1, 2]


# ---------------------------------------------------------------------------
# Task D: _apply_overtag_reduction — Rule b（異種 base type）
# ---------------------------------------------------------------------------


class TestApplyOvertagReductionRuleB:
    def test_obj_obj_comp_comp(self):
        """v-obj-obj-comp-comp → v-obj-comp"""
        result = _apply_overtag_reduction(["v", "obj", "obj", "comp", "comp"])
        assert result == [0, 1, 3]

    def test_obj_obj_obl_obl(self):
        """v-obj-obj-obl[in]-obl[on] → v-obj-obl[in]"""
        result = _apply_overtag_reduction(["v", "obj", "obj", "obl[in]", "obl[on]"])
        assert result == [0, 1, 3]

    def test_obl_obl_comp_comp(self):
        """v-obl[in]-obl[on]-comp-comp[that] → v-obl[in]-comp"""
        result = _apply_overtag_reduction(["v", "obl[in]", "obl[on]", "comp", "comp[that]"])
        assert result == [0, 1, 3]

    def test_three_distinct_types_keeps_first_two(self):
        """v-obj-comp-obl → v-obj-comp（3種 → 最初の2種のみ）"""
        result = _apply_overtag_reduction(["v", "obj", "comp", "obl"])
        assert result == [0, 1, 2]

    def test_stops_after_two_distinct_types(self):
        """v-obj-comp-obl[in]-obl[on] → v-obj-comp"""
        result = _apply_overtag_reduction(["v", "obj", "comp", "obl[in]", "obl[on]"])
        assert result == [0, 1, 2]

    def test_result_has_exactly_two_verb_args(self):
        result = _apply_overtag_reduction(["v", "obj", "obj", "comp", "comp"])
        kept_elements = ["v", "obj", "obj", "comp", "comp"]
        kept = [kept_elements[i] for i in result]
        verb_args = [e for e in kept if _get_base_type(e) in {"obj", "comp", "obl"}]
        assert len(verb_args) == 2

    def test_order_preserved(self):
        """保持するインデックスは昇順"""
        result = _apply_overtag_reduction(["v", "obj", "obj", "comp", "comp"])
        assert result == sorted(result)

    def test_obj_comp_obl_with_duplicates(self):
        """v-obj-obj-comp-obl → v-obj-comp"""
        result = _apply_overtag_reduction(["v", "obj", "obj", "comp", "obl"])
        assert result == [0, 1, 3]


# ---------------------------------------------------------------------------
# Task E: OvertaggedElementRemover — correct() 結合テスト
# ---------------------------------------------------------------------------


class TestOvertaggedElementRemoverCorrect:
    def _make_df(self) -> pd.DataFrame:
        return _make_correction_df(
            constructions=[
                "v-obj-comp",         # is_correct=1: 変化なし
                "v-obj-obj-obj",      # Rule a: → v-obj-obj
                "v-obj-obj-comp-comp",  # Rule b: → v-obj-comp
                "v-obl[in]-obl[on]",  # verb args=2: 変化なし
            ],
            indexed_tokens=[
                {1: "see", 2: "him", 3: "break"},
                {1: "eat", 2: "a", 3: "b", 4: "c"},
                {1: "put", 2: "it", 3: "x", 4: "y", 5: "z"},
                {1: "go", 2: "in", 3: "on"},
            ],
            is_correct=[1, 0, 0, 0],
            verbs=["see", "eat", "put", "go"],
        )

    def test_adds_is_fixed_column(self):
        df = self._make_df()
        result = OvertaggedElementRemover().correct(df)
        assert "is_fixed" in result.columns

    def test_is_correct_1_row_not_modified(self):
        df = self._make_df()
        result = OvertaggedElementRemover().correct(df)
        assert result.iloc[0]["construction"] == "v-obj-comp"
        assert result.iloc[0]["is_fixed"] == 0

    def test_rule_a_construction_reduced(self):
        df = self._make_df()
        result = OvertaggedElementRemover().correct(df)
        assert result.iloc[1]["construction"] == "v-obj-obj"
        assert result.iloc[1]["is_fixed"] == 1

    def test_rule_b_construction_reduced(self):
        df = self._make_df()
        result = OvertaggedElementRemover().correct(df)
        assert result.iloc[2]["construction"] == "v-obj-comp"
        assert result.iloc[2]["is_fixed"] == 1

    def test_no_overtag_row_unchanged(self):
        """verb args=2 の行は変化なし"""
        df = self._make_df()
        result = OvertaggedElementRemover().correct(df)
        assert result.iloc[3]["construction"] == "v-obl[in]-obl[on]"
        assert result.iloc[3]["is_fixed"] == 0

    def test_row_count_preserved(self):
        df = self._make_df()
        result = OvertaggedElementRemover().correct(df)
        assert len(result) == len(df)

    def test_does_not_modify_input_df(self):
        df = self._make_df()
        original_constructions = df["construction"].tolist()
        OvertaggedElementRemover().correct(df)
        assert df["construction"].tolist() == original_constructions
        assert "is_fixed" not in df.columns

    def test_call_alias_equals_correct(self):
        remover = OvertaggedElementRemover()
        df = self._make_df()
        pd.testing.assert_frame_equal(remover.correct(df), remover(df))

    def test_all_is_correct_1_no_modification(self):
        df = _make_correction_df(
            constructions=["v-obj-obj-obj", "v-comp-comp-comp"],
            indexed_tokens=[{1: "a", 2: "b", 3: "c", 4: "d"}, {1: "x", 2: "y", 3: "z", 4: "w"}],
            is_correct=[1, 1],
        )
        result = OvertaggedElementRemover().correct(df)
        assert result["is_fixed"].tolist() == [0, 0]
        assert result["construction"].tolist() == ["v-obj-obj-obj", "v-comp-comp-comp"]


# ---------------------------------------------------------------------------
# Task F: OvertaggedElementRemover — indexed_token 同期テスト
# ---------------------------------------------------------------------------


class TestOvertaggedElementRemoverIndexedTokenSync:
    def test_rule_a_token_keys_reduced(self):
        """v-obj-obj-obj → v-obj-obj: indexed_token のキーが3つに減る"""
        df = _make_correction_df(
            constructions=["v-obj-obj-obj"],
            indexed_tokens=[{1: "v_tok", 2: "a", 3: "b", 4: "c"}],
            is_correct=[0],
        )
        result = OvertaggedElementRemover().correct(df)
        it = result.iloc[0]["indexed_token"]
        assert len(it) == 3
        assert set(it.keys()) == {1, 2, 3}

    def test_rule_b_token_keys_reduced(self):
        """v-obj-obj-comp → v-obj-comp: インデックス 1, 2, 4 が保持される"""
        df = _make_correction_df(
            constructions=["v-obj-obj-comp"],
            indexed_tokens=[{1: "v_tok", 2: "obj1", 3: "obj2", 4: "comp1"}],
            is_correct=[0],
        )
        result = OvertaggedElementRemover().correct(df)
        it = result.iloc[0]["indexed_token"]
        assert len(it) == 3
        assert set(it.keys()) == {1, 2, 4}

    def test_compound_prt_key_preserved(self):
        """compound:prt のキーは除去されない"""
        df = _make_correction_df(
            constructions=["v-obj-compound:prt-obj-obj"],
            indexed_tokens=[{1: "v_tok", 2: "obj1", 3: "prt", 4: "obj2", 5: "obj3"}],
            is_correct=[0],
        )
        result = OvertaggedElementRemover().correct(df)
        it = result.iloc[0]["indexed_token"]
        assert 3 in it  # compound:prt のキー

    def test_token_values_unchanged(self):
        """保持されるキーのトークン値は変わらない"""
        df = _make_correction_df(
            constructions=["v-obj-obj-obj"],
            indexed_tokens=[{1: "see", 2: "him", 3: "dance", 4: "away"}],
            is_correct=[0],
        )
        result = OvertaggedElementRemover().correct(df)
        it = result.iloc[0]["indexed_token"]
        assert it[1] == "see"
        assert it[2] == "him"
        assert it[3] == "dance"


# ---------------------------------------------------------------------------
# Task G: OvertaggedElementRemover — エッジケーステスト
# ---------------------------------------------------------------------------


class TestOvertaggedElementRemoverEdgeCases:
    def test_construction_with_only_v(self):
        df = _make_correction_df(
            constructions=["v"],
            indexed_tokens=[{1: "go"}],
            is_correct=[0],
        )
        result = OvertaggedElementRemover().correct(df)
        assert result.iloc[0]["construction"] == "v"
        assert result.iloc[0]["is_fixed"] == 0

    def test_compound_prt_not_counted_as_verb_arg(self):
        """v-compound:prt-obj-comp は verb args=2 のため変化なし"""
        df = _make_correction_df(
            constructions=["v-compound:prt-obj-comp"],
            indexed_tokens=[{1: "take", 2: "off", 3: "the", 4: "hat"}],
            is_correct=[0],
        )
        result = OvertaggedElementRemover().correct(df)
        assert result.iloc[0]["construction"] == "v-compound:prt-obj-comp"
        assert result.iloc[0]["is_fixed"] == 0

    def test_vcop_prefix_not_removed(self):
        """vcop は verb arg でなく、除去対象にならない"""
        df = _make_correction_df(
            constructions=["vcop-obj-obj-obj"],
            indexed_tokens=[{1: "be", 2: "a", 3: "b", 4: "c"}],
            is_correct=[0],
        )
        result = OvertaggedElementRemover().correct(df)
        assert result.iloc[0]["construction"].startswith("vcop")

    def test_is_correct_0_with_two_verb_args_not_fixed(self):
        """is_correct=0 でも verb args=2 なら is_fixed=0"""
        df = _make_correction_df(
            constructions=["v-obj-comp"],
            indexed_tokens=[{1: "see", 2: "him", 3: "go"}],
            is_correct=[0],
        )
        result = OvertaggedElementRemover().correct(df)
        assert result.iloc[0]["is_fixed"] == 0

    def test_is_subclass_of_rule_based_corrector(self):
        assert issubclass(OvertaggedElementRemover, RuleBasedCorrector)

"""RuleBasedCorrector / PMIBasedOblRemover のユニットテスト"""

from __future__ import annotations

import math
from abc import ABCMeta

import pandas as pd
import pytest

from vsf_freq_counter.pipeline.verb_construction_correction_modules.rule_based_corrector import (
    PMIBasedOblRemover,
    RuleBasedCorrector,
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
    """複数 obl を持つ行を含む頻度テーブル (N=6)

    Row 0 (go, v-obl[to]-obl[for]): vcf=2, vf=5, cf=2
    Row 1 (go, v-obl[to]):           vcf=3, vf=5, cf=3

    N = 6
    f(to)  = 2 + 3 = 5
    f(for) = 2

    pmi_1 (go, v-obl[to]-obl[for]): log2(2*6 / (5*5)) = log2(12/25) ≈ -1.058
    pmi_2 (go, v-obl[to]-obl[for]): log2(2*6 / (5*2)) = log2(12/10) ≈ +0.263
    pmi_1 (go, v-obl[to]):           log2(3*6 / (5*5)) = log2(18/25) ≈ -0.474
    """
    index = pd.MultiIndex.from_tuples(
        [
            ("go", "v-obl[to]-obl[for]", "go_v-obl[to]-obl[for]"),
            ("go", "v-obl[to]", "go_v-obl[to]"),
        ],
        names=["verb", "construction", "verb_construction"],
    )
    return pd.DataFrame(
        {
            "verb_construction_frequency": [2, 3],
            "verb_frequency": [5, 5],
            "construction_frequency": [2, 3],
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

        v-obl[to]-obl[for] に対して threshold=0.0 の場合:
          pmi_1 (to) ≈ -1.058 < 0 → 除去
          pmi_2 (for) ≈ +0.263 > 0 → 保持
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

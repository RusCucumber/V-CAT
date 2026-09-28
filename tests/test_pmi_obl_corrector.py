"""PmiOblCorrector / PmiCoverage のユニットテスト"""

from __future__ import annotations

import math

import pandas as pd
import pytest

from vsf_freq_counter.pipeline.verb_construction_correction_modules.obl_filter_corrector import (
    OblFilterCorrector,
    PmiCoverage,
    PmiOblCorrector,
)

# ---------------------------------------------------------------------------
# テスト用ヘルパー
# ---------------------------------------------------------------------------


def _make_df(
    verbs: list[str],
    constructions: list[str],
    indexed_tokens: list[dict],
    is_correct: list[int],
    index: list[int] | None = None,
) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "verb": verbs,
            "construction": constructions,
            "indexed_token": indexed_tokens,
            "is_correct": is_correct,
        }
    )
    if index is not None:
        df.index = pd.Index(index)
    return df


# ---------------------------------------------------------------------------
# 契約テスト
# ---------------------------------------------------------------------------


class TestPmiOblCorrectorContract:
    def test_is_subclass_of_obl_filter_corrector(self) -> None:
        assert issubclass(PmiOblCorrector, OblFilterCorrector)

    def test_threshold_property(self) -> None:
        corrector = PmiOblCorrector(pmi_table={}, threshold=0.5)
        assert corrector.threshold == 0.5

    def test_pmi_table_defensive_copy(self) -> None:
        table = {("go", "to"): -1.0}
        corrector = PmiOblCorrector(pmi_table=table, threshold=0.0)
        table[("go", "to")] = 10.0
        table[("talk", "with")] = 5.0
        # 外部の table を後から変更しても corrector 内部の判定結果は変わらない
        assert corrector._keeps("go", "to") is False  # -1.0 < 0.0 のまま除去対象


# ---------------------------------------------------------------------------
# _keeps 閾値境界テスト
# ---------------------------------------------------------------------------


class TestPmiOblCorrectorKeepsThreshold:
    def test_pmi_below_threshold_not_kept(self) -> None:
        corrector = PmiOblCorrector(pmi_table={("go", "to"): -1.0}, threshold=0.0)
        assert corrector._keeps("go", "to") is False

    def test_pmi_equal_threshold_kept(self) -> None:
        corrector = PmiOblCorrector(pmi_table={("go", "to"): 0.0}, threshold=0.0)
        assert corrector._keeps("go", "to") is True

    def test_pmi_above_threshold_kept(self) -> None:
        corrector = PmiOblCorrector(pmi_table={("go", "to"): 1.0}, threshold=0.0)
        assert corrector._keeps("go", "to") is True


class TestPmiOblCorrectorKeepsUnresolved:
    def test_pair_missing_from_table_kept(self) -> None:
        corrector = PmiOblCorrector(pmi_table={}, threshold=0.0)
        assert corrector._keeps("go", "to") is True

    def test_nan_pmi_kept(self) -> None:
        corrector = PmiOblCorrector(pmi_table={("go", "to"): float("nan")}, threshold=0.0)
        assert corrector._keeps("go", "to") is True

    def test_uppercase_preposition_not_looked_up_and_kept(self) -> None:
        """obl[WITH] は OblFilterCorrector.correct() 側で _keeps に渡されないため常に保持される。"""
        corrector = PmiOblCorrector(pmi_table={("go", "with"): -999.0}, threshold=0.0)
        df = _make_df(
            verbs=["go"],
            constructions=["v-obl[WITH]"],
            indexed_tokens=[{1: "go", 2: "with"}],
            is_correct=[0],
        )
        result = corrector.correct(df)
        assert result.iloc[0]["construction"] == "v-obl[WITH]"
        assert result.iloc[0]["is_fixed"] == 0


# ---------------------------------------------------------------------------
# correct() 経由の除去テスト
# ---------------------------------------------------------------------------


class TestPmiOblCorrectorCorrect:
    def test_multi_obl_row_only_low_pmi_removed(self) -> None:
        corrector = PmiOblCorrector(
            pmi_table={("put", "in"): -5.0, ("put", "on"): 3.0, ("put", "at"): 0.0},
            threshold=0.0,
        )
        df = _make_df(
            verbs=["put"],
            constructions=["v-obj-obl[in]-obl[on]-obl[at]"],
            indexed_tokens=[{1: "put", 2: "it", 3: "in", 4: "on", 5: "at"}],
            is_correct=[0],
        )
        result = corrector.correct(df)
        assert result.iloc[0]["construction"] == "v-obj-obl[on]-obl[at]"
        assert result.iloc[0]["indexed_token"] == {1: "put", 2: "it", 4: "on", 5: "at"}
        assert result.iloc[0]["is_fixed"] == 1

    def test_no_low_pmi_obl_row_is_fixed_0(self) -> None:
        corrector = PmiOblCorrector(pmi_table={("go", "to"): 5.0}, threshold=0.0)
        df = _make_df(
            verbs=["go"],
            constructions=["v-obl[to]"],
            indexed_tokens=[{1: "go", 2: "to"}],
            is_correct=[0],
        )
        result = corrector.correct(df)
        assert result.iloc[0]["construction"] == "v-obl[to]"
        assert result.iloc[0]["is_fixed"] == 0

    def test_is_correct_1_row_untouched(self) -> None:
        corrector = PmiOblCorrector(pmi_table={("go", "to"): -100.0}, threshold=0.0)
        df = _make_df(
            verbs=["go"],
            constructions=["v-obl[to]"],
            indexed_tokens=[{1: "go", 2: "to"}],
            is_correct=[1],
        )
        result = corrector.correct(df)
        assert result.iloc[0]["construction"] == "v-obl[to]"
        assert result.iloc[0]["indexed_token"] == {1: "go", 2: "to"}
        assert result.iloc[0]["is_fixed"] == 0


# ---------------------------------------------------------------------------
# summarize_coverage テスト
# ---------------------------------------------------------------------------


class TestPmiOblCorrectorSummarizeCoverage:
    def test_mixed_rows_exact_counts(self) -> None:
        """no obl / all resolved / missing pair / NaN / uppercase obl の混在ケース"""
        corrector = PmiOblCorrector(
            pmi_table={("go", "to"): 1.0, ("talk", "with"): float("nan")},
            threshold=0.0,
        )
        df = _make_df(
            verbs=["see", "go", "put", "talk", "run"],
            constructions=[
                "v-obj",  # obl なし -> 対象外
                "v-obl[to]",  # 解決済み
                "v-obl[in]",  # pmi_table に無い -> 未解決
                "v-obl[with]",  # NaN -> 未解決
                "v-obl[WITH]",  # 大文字 -> 未解決（パターン不一致）
            ],
            indexed_tokens=[
                {1: "see", 2: "it"},
                {1: "go", 2: "to"},
                {1: "put", 2: "in"},
                {1: "talk", 2: "with"},
                {1: "run", 2: "with"},
            ],
            is_correct=[1, 0, 0, 0, 1],
        )
        coverage = corrector.summarize_coverage(df)
        assert coverage == PmiCoverage(n_obl_rows=4, n_rows_all_resolved=1, n_rows_with_unresolved=3)

    def test_all_obl_must_resolve_for_row_to_count_as_resolved(self) -> None:
        corrector = PmiOblCorrector(pmi_table={("put", "in"): 1.0}, threshold=0.0)
        df = _make_df(
            verbs=["put"],
            constructions=["v-obl[in]-obl[on]"],
            indexed_tokens=[{1: "put", 2: "in", 3: "on"}],
            is_correct=[0],
        )
        coverage = corrector.summarize_coverage(df)
        assert coverage == PmiCoverage(n_obl_rows=1, n_rows_all_resolved=0, n_rows_with_unresolved=1)

    def test_coverage_considers_is_correct_1_rows_too(self) -> None:
        """is_correct に関わらず全行が対象になるデータレベルの統計であることを確認する"""
        corrector = PmiOblCorrector(pmi_table={}, threshold=0.0)
        df = _make_df(
            verbs=["go"],
            constructions=["v-obl[to]"],
            indexed_tokens=[{1: "go", 2: "to"}],
            is_correct=[1],
        )
        coverage = corrector.summarize_coverage(df)
        assert coverage == PmiCoverage(n_obl_rows=1, n_rows_all_resolved=0, n_rows_with_unresolved=1)

    def test_no_obl_rows_all_zero(self) -> None:
        corrector = PmiOblCorrector(pmi_table={}, threshold=0.0)
        df = _make_df(
            verbs=["see"],
            constructions=["v-obj"],
            indexed_tokens=[{1: "see", 2: "it"}],
            is_correct=[1],
        )
        coverage = corrector.summarize_coverage(df)
        assert coverage == PmiCoverage(n_obl_rows=0, n_rows_all_resolved=0, n_rows_with_unresolved=0)

    def test_raises_on_missing_verb_column(self) -> None:
        corrector = PmiOblCorrector(pmi_table={}, threshold=0.0)
        df = pd.DataFrame({"construction": ["v"]})
        with pytest.raises(ValueError, match="verb"):
            corrector.summarize_coverage(df)

    def test_raises_on_missing_construction_column(self) -> None:
        corrector = PmiOblCorrector(pmi_table={}, threshold=0.0)
        df = pd.DataFrame({"verb": ["go"]})
        with pytest.raises(ValueError, match="construction"):
            corrector.summarize_coverage(df)

    def test_error_message_lists_missing_columns(self) -> None:
        corrector = PmiOblCorrector(pmi_table={}, threshold=0.0)
        df = pd.DataFrame({"other": [1]})
        with pytest.raises(ValueError) as excinfo:
            corrector.summarize_coverage(df)
        message = str(excinfo.value)
        assert "verb" in message
        assert "construction" in message


# ---------------------------------------------------------------------------
# PmiCoverage dataclass テスト
# ---------------------------------------------------------------------------


class TestPmiCoverage:
    def test_is_frozen_dataclass(self) -> None:
        coverage = PmiCoverage(n_obl_rows=1, n_rows_all_resolved=1, n_rows_with_unresolved=0)
        with pytest.raises(Exception):  # noqa: B017 - FrozenInstanceError はサブクラス
            coverage.n_obl_rows = 2  # type: ignore[misc]

    def test_fields(self) -> None:
        coverage = PmiCoverage(n_obl_rows=3, n_rows_all_resolved=2, n_rows_with_unresolved=1)
        assert coverage.n_obl_rows == 3
        assert coverage.n_rows_all_resolved == 2
        assert coverage.n_rows_with_unresolved == 1
        assert not math.isnan(coverage.n_obl_rows)

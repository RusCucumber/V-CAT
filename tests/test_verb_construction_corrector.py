"""VerbConstructionCorrector の _build_indexed_columns / _restore_columns / OllamaVerbConstructionCorrector ユニットテスト"""

from __future__ import annotations

import pandas as pd
import pytest

from vsf_freq_counter.pipeline.verb_construction_correction_modules.llm_error_corrector import LLMErrorCorrector
from vsf_freq_counter.pipeline.verb_construction_correction_modules.llm_error_detector import LLMErrorDetector
from vsf_freq_counter.pipeline.verb_construction_correction_modules.rule_based_detector import RuleBasedDetector
from vsf_freq_counter.pipeline.verb_construction_corrector import (
    OllamaVerbConstructionCorrector,
    _build_indexed_columns,
    _restore_columns,
)

# --------------------------------------------------------------------------- #
# タスク 4.2 テスト用ヘルパー
# --------------------------------------------------------------------------- #

_REQUIRED_COLS = [
    "verb",
    "construction",
    "tokens",
    "token_ids",
    "sentence",
    "sentence_tokens",
    "sentence_token_ids",
    "txt_file",
]

_OUTPUT_COLS = _REQUIRED_COLS + ["is_correct", "is_fixed"]


def _sample_row(**overrides: object) -> dict:
    row: dict = {
        "verb": "see",
        "construction": "v-obj",
        "tokens": str(["see", "him"]),
        "token_ids": str([1, 2]),
        "sentence": "I see him",
        "sentence_tokens": str(["I", "see", "him"]),
        "sentence_token_ids": str([0, 1, 2]),
        "txt_file": "file.txt",
    }
    row.update(overrides)
    return row


def _write_input_csv(tmp_path, rows: list[dict] | None = None):
    if rows is None:
        rows = [_sample_row()]
    path = tmp_path / "input.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


class _MockRuleBasedDetector(RuleBasedDetector):
    def detect(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["_is_rule_error"] = False
        return df


class _MockLLMErrorDetector(LLMErrorDetector):
    def detect(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["is_correct"] = 1
        return df


class _MockLLMErrorCorrector(LLMErrorCorrector):
    def correct(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["is_fixed"] = 0
        return df


def _make_corrector() -> OllamaVerbConstructionCorrector:
    return OllamaVerbConstructionCorrector(
        rule_based_detector=_MockRuleBasedDetector(),
        llm_error_detector=_MockLLMErrorDetector(),
        llm_error_corrector=_MockLLMErrorCorrector(),
    )


def _make_input_df(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


_SINGLE_ROW = {
    "tokens": "['see', 'him', 'break']",
    "token_ids": "[1, 2, 3]",
    "sentence_tokens": "['I', 'want', 'to', 'see', 'him', 'break']",
    "sentence_token_ids": "[10, 11, 12, 1, 2, 3]",
}


# --------------------------------------------------------------------------- #
# _build_indexed_columns のユニットテスト
# --------------------------------------------------------------------------- #


class TestBuildIndexedColumns:
    """_build_indexed_columns() の正常系とエッジケース"""

    def test_indexed_token_created(self) -> None:
        df = _make_input_df([_SINGLE_ROW])
        result = _build_indexed_columns(df)
        assert result["indexed_token"].iloc[0] == {1: "see", 2: "him", 3: "break"}

    def test_indexed_sentence_token_created(self) -> None:
        df = _make_input_df([_SINGLE_ROW])
        result = _build_indexed_columns(df)
        assert result["indexed_sentence_token"].iloc[0] == {
            10: "I",
            11: "want",
            12: "to",
            1: "see",
            2: "him",
            3: "break",
        }

    def test_original_columns_preserved(self) -> None:
        df = _make_input_df([_SINGLE_ROW])
        result = _build_indexed_columns(df)
        assert "tokens" in result.columns
        assert "token_ids" in result.columns
        assert "sentence_tokens" in result.columns
        assert "sentence_token_ids" in result.columns

    def test_does_not_mutate_original(self) -> None:
        df = _make_input_df([_SINGLE_ROW])
        _build_indexed_columns(df)
        assert "indexed_token" not in df.columns
        assert "indexed_sentence_token" not in df.columns

    def test_multiple_rows(self) -> None:
        df = _make_input_df(
            [
                {
                    "tokens": "['see']",
                    "token_ids": "[1]",
                    "sentence_tokens": "['see']",
                    "sentence_token_ids": "[1]",
                },
                {
                    "tokens": "['talk', 'to']",
                    "token_ids": "[5, 6]",
                    "sentence_tokens": "['I', 'talk', 'to', 'him']",
                    "sentence_token_ids": "[0, 5, 6, 7]",
                },
            ]
        )
        result = _build_indexed_columns(df)
        assert result["indexed_token"].iloc[0] == {1: "see"}
        assert result["indexed_token"].iloc[1] == {5: "talk", 6: "to"}

    def test_single_token(self) -> None:
        df = _make_input_df(
            [
                {
                    "tokens": "['run']",
                    "token_ids": "[42]",
                    "sentence_tokens": "['run']",
                    "sentence_token_ids": "[42]",
                }
            ]
        )
        result = _build_indexed_columns(df)
        assert result["indexed_token"].iloc[0] == {42: "run"}


# --------------------------------------------------------------------------- #
# _restore_columns のユニットテスト
# --------------------------------------------------------------------------- #


class TestRestoreColumns:
    """_restore_columns() の正常系とエッジケース"""

    def test_tokens_restored_correctly(self) -> None:
        df = pd.DataFrame([{"indexed_token": {1: "see", 2: "him", 3: "break"}}])
        result = _restore_columns(df)
        assert result["tokens"].iloc[0] == ["see", "him", "break"]

    def test_token_ids_restored_correctly(self) -> None:
        df = pd.DataFrame([{"indexed_token": {1: "see", 2: "him", 3: "break"}}])
        result = _restore_columns(df)
        assert result["token_ids"].iloc[0] == [1, 2, 3]

    def test_does_not_mutate_original(self) -> None:
        df = pd.DataFrame([{"indexed_token": {1: "see"}}])
        _restore_columns(df)
        assert "tokens" not in df.columns
        assert "token_ids" not in df.columns

    def test_multiple_rows(self) -> None:
        df = pd.DataFrame(
            [
                {"indexed_token": {1: "see"}},
                {"indexed_token": {5: "talk", 6: "to"}},
            ]
        )
        result = _restore_columns(df)
        assert result["tokens"].iloc[0] == ["see"]
        assert result["tokens"].iloc[1] == ["talk", "to"]
        assert result["token_ids"].iloc[0] == [1]
        assert result["token_ids"].iloc[1] == [5, 6]

    def test_single_token(self) -> None:
        df = pd.DataFrame([{"indexed_token": {42: "run"}}])
        result = _restore_columns(df)
        assert result["tokens"].iloc[0] == ["run"]
        assert result["token_ids"].iloc[0] == [42]


# --------------------------------------------------------------------------- #
# ラウンドトリップテスト
# --------------------------------------------------------------------------- #


class TestRoundTrip:
    """_build_indexed_columns -> _restore_columns の完全ラウンドトリップ"""

    def test_roundtrip_tokens_and_token_ids(self) -> None:
        original_tokens = ["see", "him", "break"]
        original_token_ids = [1, 2, 3]
        df = _make_input_df(
            [
                {
                    "tokens": str(original_tokens),
                    "token_ids": str(original_token_ids),
                    "sentence_tokens": str(original_tokens),
                    "sentence_token_ids": str(original_token_ids),
                }
            ]
        )
        restored = _restore_columns(_build_indexed_columns(df))
        assert restored["tokens"].iloc[0] == original_tokens
        assert restored["token_ids"].iloc[0] == original_token_ids

    def test_roundtrip_multiple_rows(self) -> None:
        rows_input = [
            {
                "tokens": str(["see", "him"]),
                "token_ids": str([1, 2]),
                "sentence_tokens": str(["I", "see", "him"]),
                "sentence_token_ids": str([0, 1, 2]),
            },
            {
                "tokens": str(["talk", "to"]),
                "token_ids": str([5, 6]),
                "sentence_tokens": str(["I", "talk", "to", "him"]),
                "sentence_token_ids": str([0, 5, 6, 7]),
            },
        ]
        df = _make_input_df(rows_input)
        restored = _restore_columns(_build_indexed_columns(df))
        assert restored["tokens"].iloc[0] == ["see", "him"]
        assert restored["token_ids"].iloc[0] == [1, 2]
        assert restored["tokens"].iloc[1] == ["talk", "to"]
        assert restored["token_ids"].iloc[1] == [5, 6]

    def test_roundtrip_preserves_order(self) -> None:
        original_tokens = ["c", "a", "b"]
        original_token_ids = [3, 1, 2]
        df = _make_input_df(
            [
                {
                    "tokens": str(original_tokens),
                    "token_ids": str(original_token_ids),
                    "sentence_tokens": str(original_tokens),
                    "sentence_token_ids": str(original_token_ids),
                }
            ]
        )
        restored = _restore_columns(_build_indexed_columns(df))
        assert restored["tokens"].iloc[0] == original_tokens
        assert restored["token_ids"].iloc[0] == original_token_ids


# --------------------------------------------------------------------------- #
# OllamaVerbConstructionCorrector のテスト（タスク 4.2）
# --------------------------------------------------------------------------- #


class TestOllamaVerbConstructionCorrectorValidation:
    """入力バリデーションのテスト"""

    def test_raises_value_error_on_missing_column(self, tmp_path) -> None:
        rows = [{col: "x" for col in _REQUIRED_COLS if col != "verb"}]
        path = tmp_path / "input.csv"
        pd.DataFrame(rows).to_csv(path, index=False)
        with pytest.raises(ValueError):
            _make_corrector().correct(path, tmp_path / "out.csv")

    def test_raises_value_error_on_multiple_missing_columns(self, tmp_path) -> None:
        rows = [{"verb": "see", "construction": "v-obj"}]
        path = tmp_path / "input.csv"
        pd.DataFrame(rows).to_csv(path, index=False)
        with pytest.raises(ValueError):
            _make_corrector().correct(path, tmp_path / "out.csv")

    def test_no_error_when_all_required_columns_present(self, tmp_path) -> None:
        path = _write_input_csv(tmp_path)
        result = _make_corrector().correct(path, tmp_path / "out.csv")
        assert isinstance(result, pd.DataFrame)


class TestOllamaVerbConstructionCorrectorOutput:
    """出力形式のテスト"""

    def test_output_has_10_columns(self, tmp_path) -> None:
        path = _write_input_csv(tmp_path)
        result = _make_corrector().correct(path, tmp_path / "out.csv")
        assert len(result.columns) == 10

    def test_output_column_order(self, tmp_path) -> None:
        path = _write_input_csv(tmp_path)
        result = _make_corrector().correct(path, tmp_path / "out.csv")
        assert list(result.columns) == _OUTPUT_COLS

    def test_internal_columns_not_in_output(self, tmp_path) -> None:
        path = _write_input_csv(tmp_path)
        result = _make_corrector().correct(path, tmp_path / "out.csv")
        assert "indexed_token" not in result.columns
        assert "indexed_sentence_token" not in result.columns
        assert "_is_rule_error" not in result.columns

    def test_row_count_preserved(self, tmp_path) -> None:
        rows = [_sample_row(txt_file=f"f{i}.txt") for i in range(5)]
        path = _write_input_csv(tmp_path, rows)
        result = _make_corrector().correct(path, tmp_path / "out.csv")
        assert len(result) == 5

    def test_row_order_preserved(self, tmp_path) -> None:
        rows = [_sample_row(verb=v) for v in ["run", "talk", "walk"]]
        path = _write_input_csv(tmp_path, rows)
        result = _make_corrector().correct(path, tmp_path / "out.csv")
        assert list(result["verb"]) == ["run", "talk", "walk"]

    def test_output_csv_saved(self, tmp_path) -> None:
        path = _write_input_csv(tmp_path)
        output_path = tmp_path / "out.csv"
        _make_corrector().correct(path, output_path)
        assert output_path.exists()

    def test_output_csv_has_correct_columns(self, tmp_path) -> None:
        path = _write_input_csv(tmp_path)
        output_path = tmp_path / "out.csv"
        _make_corrector().correct(path, output_path)
        saved = pd.read_csv(output_path)
        assert list(saved.columns) == _OUTPUT_COLS

    def test_returns_dataframe(self, tmp_path) -> None:
        path = _write_input_csv(tmp_path)
        result = _make_corrector().correct(path, tmp_path / "out.csv")
        assert isinstance(result, pd.DataFrame)

    def test_call_alias_works(self, tmp_path) -> None:
        path = _write_input_csv(tmp_path)
        corrector = _make_corrector()
        result = corrector(path, tmp_path / "out.csv")
        assert isinstance(result, pd.DataFrame)

    def test_is_correct_in_output(self, tmp_path) -> None:
        path = _write_input_csv(tmp_path)
        result = _make_corrector().correct(path, tmp_path / "out.csv")
        assert "is_correct" in result.columns
        assert set(result["is_correct"].unique()).issubset({0, 1})

    def test_is_fixed_in_output(self, tmp_path) -> None:
        path = _write_input_csv(tmp_path)
        result = _make_corrector().correct(path, tmp_path / "out.csv")
        assert "is_fixed" in result.columns
        assert set(result["is_fixed"].unique()).issubset({0, 1})


class TestOllamaVerbConstructionCorrectorProperties:
    """@property アクセサのテスト"""

    def test_rule_based_detector_property(self) -> None:
        rbd = _MockRuleBasedDetector()
        corrector = OllamaVerbConstructionCorrector(
            rule_based_detector=rbd,
            llm_error_detector=_MockLLMErrorDetector(),
            llm_error_corrector=_MockLLMErrorCorrector(),
        )
        assert corrector.rule_based_detector is rbd

    def test_llm_error_detector_property(self) -> None:
        led = _MockLLMErrorDetector()
        corrector = OllamaVerbConstructionCorrector(
            rule_based_detector=_MockRuleBasedDetector(),
            llm_error_detector=led,
            llm_error_corrector=_MockLLMErrorCorrector(),
        )
        assert corrector.llm_error_detector is led

    def test_llm_error_corrector_property(self) -> None:
        lec = _MockLLMErrorCorrector()
        corrector = OllamaVerbConstructionCorrector(
            rule_based_detector=_MockRuleBasedDetector(),
            llm_error_detector=_MockLLMErrorDetector(),
            llm_error_corrector=lec,
        )
        assert corrector.llm_error_corrector is lec

"""VerbConstructionCorrector の _build_indexed_columns / _restore_columns ユニットテスト"""

from __future__ import annotations

import pandas as pd
import pytest  # noqa: F401

from vsf_freq_counter.pipeline.verb_construction_corrector import (
    _build_indexed_columns,
    _restore_columns,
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

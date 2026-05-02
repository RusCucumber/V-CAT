"""_parse_correction_csv と _convert_indexed_token_str のユニットテスト"""

from __future__ import annotations

import pytest  # noqa: F401

from vsf_freq_counter.pipeline.verb_construction_correction_modules.llm_error_corrector import (
    _convert_indexed_token_str,
    _parse_correction_csv,
)

# --------------------------------------------------------------------------- #
# _parse_correction_csv のユニットテスト
# --------------------------------------------------------------------------- #

_VALID_CSV = (
    "row_id,construction,indexed_token\n0,v-obj,\"{1: 'see', 2: 'him'}\"\n1,v-obl[to],\"{1: 'talk', 2: 'to'}\""
)


class TestParseCorrectionCsvNormal:
    """正常系: パース成功のケース"""

    def test_plain_csv_returns_dataframe(self) -> None:
        result = _parse_correction_csv(_VALID_CSV, 2)
        assert result is not None

    def test_plain_csv_row_count(self) -> None:
        result = _parse_correction_csv(_VALID_CSV, 2)
        assert result is not None
        assert len(result) == 2

    def test_plain_csv_required_columns_present(self) -> None:
        result = _parse_correction_csv(_VALID_CSV, 2)
        assert result is not None
        assert {"row_id", "construction", "indexed_token"}.issubset(result.columns)

    def test_csv_code_block_format(self) -> None:
        raw = "```csv\n" + _VALID_CSV + "\n```"
        result = _parse_correction_csv(raw, 2)
        assert result is not None
        assert len(result) == 2

    def test_generic_code_block_format(self) -> None:
        raw = "```\n" + _VALID_CSV + "\n```"
        result = _parse_correction_csv(raw, 2)
        assert result is not None

    def test_code_block_with_surrounding_text(self) -> None:
        raw = "Here is the corrected output:\n```csv\n" + _VALID_CSV + "\n```\nDone."
        result = _parse_correction_csv(raw, 2)
        assert result is not None
        assert len(result) == 2

    def test_row_id_sorted_when_llm_reorders(self) -> None:
        raw = (
            "row_id,construction,indexed_token\n1,v-obl[to],\"{1: 'talk', 2: 'to'}\"\n0,v-obj,\"{1: 'see', 2: 'him'}\""
        )
        result = _parse_correction_csv(raw, 2)
        assert result is not None
        assert list(result["row_id"]) == [0, 1]
        assert result.iloc[0]["construction"] == "v-obj"

    def test_single_row_batch(self) -> None:
        raw = "row_id,construction,indexed_token\n0,v-obj,\"{1: 'see'}\""
        result = _parse_correction_csv(raw, 1)
        assert result is not None
        assert len(result) == 1

    def test_empty_batch(self) -> None:
        raw = "row_id,construction,indexed_token\n"
        result = _parse_correction_csv(raw, 0)
        assert result is not None
        assert len(result) == 0

    def test_extra_columns_accepted(self) -> None:
        raw = "row_id,construction,indexed_token,extra_col\n0,v-obj,\"{1: 'see'}\",extra_val"
        result = _parse_correction_csv(raw, 1)
        assert result is not None


class TestParseCorrectionCsvFailure:
    """異常系: パース失敗して None を返すケース"""

    def test_missing_row_id_column(self) -> None:
        raw = "construction,indexed_token\nv-obj,\"{1: 'see'}\""
        assert _parse_correction_csv(raw, 1) is None

    def test_missing_construction_column(self) -> None:
        raw = "row_id,indexed_token\n0,\"{1: 'see'}\""
        assert _parse_correction_csv(raw, 1) is None

    def test_missing_indexed_token_column(self) -> None:
        raw = "row_id,construction\n0,v-obj"
        assert _parse_correction_csv(raw, 1) is None

    def test_row_count_less_than_expected(self) -> None:
        raw = "row_id,construction,indexed_token\n0,v-obj,\"{1: 'see'}\""
        assert _parse_correction_csv(raw, 2) is None

    def test_row_count_more_than_expected(self) -> None:
        assert _parse_correction_csv(_VALID_CSV, 1) is None

    def test_row_id_duplicate(self) -> None:
        raw = "row_id,construction,indexed_token\n0,v-obj,\"{1: 'see'}\"\n0,v-obl[to],\"{1: 'talk'}\""
        assert _parse_correction_csv(raw, 2) is None

    def test_row_id_gap(self) -> None:
        raw = "row_id,construction,indexed_token\n0,v-obj,\"{1: 'see'}\"\n2,v-obl[to],\"{1: 'talk'}\""
        assert _parse_correction_csv(raw, 2) is None

    def test_row_id_out_of_range(self) -> None:
        raw = "row_id,construction,indexed_token\n0,v-obj,\"{1: 'see'}\"\n5,v-obl[to],\"{1: 'talk'}\""
        assert _parse_correction_csv(raw, 2) is None

    def test_invalid_csv_text(self) -> None:
        assert _parse_correction_csv("not csv at all", 1) is None

    def test_empty_string(self) -> None:
        assert _parse_correction_csv("", 1) is None


# --------------------------------------------------------------------------- #
# _convert_indexed_token_str のユニットテスト
# --------------------------------------------------------------------------- #


class TestConvertIndexedTokenStr:
    """_convert_indexed_token_str() のユニットテスト"""

    def test_python_dict_int_keys(self) -> None:
        result = _convert_indexed_token_str("{1: 'see', 2: 'him', 3: 'break'}")
        assert result == {1: "see", 2: "him", 3: "break"}

    def test_json_style_string_keys_normalized_to_int(self) -> None:
        result = _convert_indexed_token_str('{"1": "see", "2": "him"}')
        assert result == {1: "see", 2: "him"}

    def test_single_entry(self) -> None:
        result = _convert_indexed_token_str("{5: 'talk'}")
        assert result == {5: "talk"}

    def test_empty_dict(self) -> None:
        result = _convert_indexed_token_str("{}")
        assert result == {}

    def test_non_dict_returns_none(self) -> None:
        assert _convert_indexed_token_str("[1, 2, 3]") is None

    def test_invalid_string_returns_none(self) -> None:
        assert _convert_indexed_token_str("not a dict") is None

    def test_string_with_syntax_error_returns_none(self) -> None:
        assert _convert_indexed_token_str("{1: 'see'") is None

    def test_non_numeric_string_keys_returns_none(self) -> None:
        assert _convert_indexed_token_str('{"word": "see"}') is None

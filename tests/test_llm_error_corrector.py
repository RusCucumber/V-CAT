"""_parse_correction_csv, _convert_indexed_token_str, OllamaLLMErrorCorrector のユニットテスト"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
import pandas as pd
import pytest

from vsf_freq_counter.pipeline.verb_construction_correction_modules.llm_error_corrector import (
    BertSrlConfig,
    BertSrlCorrector,
    OllamaCorrectionConfig,
    OllamaLLMErrorCorrector,
    _align_srl_to_token_indices,
    _build_token_char_spans,
    _convert_indexed_token_str,
    _DirectTokenClassifier,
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


# --------------------------------------------------------------------------- #
# OllamaLLMErrorCorrector のテスト（httpx モック使用）
# --------------------------------------------------------------------------- #

_NORMAL_CORRECTION_CSV = (
    "row_id,construction,indexed_token\n0,v-obj,\"{1: 'see', 2: 'him'}\"\n1,v-obj,\"{3: 'break'}\""
)


def _make_correction_response(csv_content: str) -> MagicMock:
    mock_resp = MagicMock()
    mock_resp.json.return_value = {"message": {"content": csv_content}}
    return mock_resp


@pytest.fixture
def prompt_file(tmp_path: Path) -> Path:
    p = tmp_path / "annotation_system_prompt.md"
    p.write_text("# Test Correction Prompt\nCorrect VSF errors.", encoding="utf-8")
    return p


@pytest.fixture
def config(prompt_file: Path) -> OllamaCorrectionConfig:
    return OllamaCorrectionConfig(
        url="http://localhost:11434",
        model="qwen3.5:9b",
        temperature=0.7,
        top_p=0.8,
        top_k=20,
        min_p=0.0,
        presence_penalty=1.5,
        repetition_penalty=1.0,
        max_retries=1,
        timeout=300.0,
        batch_size=3,
        system_prompt_path=prompt_file,
    )


@pytest.fixture
def sample_df() -> pd.DataFrame:
    """is_correct=[0, 1, 0] の 3 行 DataFrame。"""
    return pd.DataFrame(
        {
            "verb": ["see", "keep", "break"],
            "construction": ["v-obj-comp[bare-inf]", "v-obj-comp[-ing]", "v-nsubj"],
            "indexed_token": [
                {1: "see", 2: "him", 3: "break"},
                {15: "keep", 16: "them", 17: "waiting"},
                {3: "break"},
            ],
            "indexed_sentence_token": [
                {0: "I", 1: "saw", 2: "him", 3: "break", 4: "the", 5: "vase"},
                {14: "We", 15: "kept", 16: "them", 17: "waiting"},
                {0: "She", 3: "broke"},
            ],
            "sentence": [
                "I saw him break the vase.",
                "We kept them waiting.",
                "She broke.",
            ],
            "is_correct": [0, 1, 0],
        }
    )


class TestOllamaLLMErrorCorrectorNormalCase:
    """OllamaLLMErrorCorrector: 正常ケース"""

    def test_correct_adds_is_fixed_column(self, config: OllamaCorrectionConfig, sample_df: pd.DataFrame) -> None:
        with patch("httpx.post", return_value=_make_correction_response(_NORMAL_CORRECTION_CSV)):
            corrector = OllamaLLMErrorCorrector(config)
            result = corrector.correct(sample_df)
        assert "is_fixed" in result.columns

    def test_correct_sets_is_fixed_1_for_corrected_rows(
        self, config: OllamaCorrectionConfig, sample_df: pd.DataFrame
    ) -> None:
        with patch("httpx.post", return_value=_make_correction_response(_NORMAL_CORRECTION_CSV)):
            corrector = OllamaLLMErrorCorrector(config)
            result = corrector.correct(sample_df)
        assert list(result["is_fixed"]) == [1, 0, 1]

    def test_correct_updates_construction(self, config: OllamaCorrectionConfig, sample_df: pd.DataFrame) -> None:
        with patch("httpx.post", return_value=_make_correction_response(_NORMAL_CORRECTION_CSV)):
            corrector = OllamaLLMErrorCorrector(config)
            result = corrector.correct(sample_df)
        assert result.iloc[0]["construction"] == "v-obj"
        assert result.iloc[2]["construction"] == "v-obj"

    def test_correct_updates_indexed_token_as_dict(
        self, config: OllamaCorrectionConfig, sample_df: pd.DataFrame
    ) -> None:
        with patch("httpx.post", return_value=_make_correction_response(_NORMAL_CORRECTION_CSV)):
            corrector = OllamaLLMErrorCorrector(config)
            result = corrector.correct(sample_df)
        assert result.iloc[0]["indexed_token"] == {1: "see", 2: "him"}
        assert result.iloc[2]["indexed_token"] == {3: "break"}

    def test_correct_preserves_row_count(self, config: OllamaCorrectionConfig, sample_df: pd.DataFrame) -> None:
        with patch("httpx.post", return_value=_make_correction_response(_NORMAL_CORRECTION_CSV)):
            corrector = OllamaLLMErrorCorrector(config)
            result = corrector.correct(sample_df)
        assert len(result) == len(sample_df)

    def test_correct_does_not_modify_input(self, config: OllamaCorrectionConfig, sample_df: pd.DataFrame) -> None:
        original_constructions = list(sample_df["construction"])
        with patch("httpx.post", return_value=_make_correction_response(_NORMAL_CORRECTION_CSV)):
            corrector = OllamaLLMErrorCorrector(config)
            corrector.correct(sample_df)
        assert list(sample_df["construction"]) == original_constructions
        assert "is_fixed" not in sample_df.columns

    def test_call_alias_equals_correct(self, config: OllamaCorrectionConfig, sample_df: pd.DataFrame) -> None:
        with patch("httpx.post", return_value=_make_correction_response(_NORMAL_CORRECTION_CSV)):
            corrector = OllamaLLMErrorCorrector(config)
            result_correct = corrector.correct(sample_df.copy())
        with patch("httpx.post", return_value=_make_correction_response(_NORMAL_CORRECTION_CSV)):
            result_call = corrector(sample_df.copy())
        pd.testing.assert_frame_equal(result_correct, result_call)


class TestOllamaLLMErrorCorrectorSkip:
    """OllamaLLMErrorCorrector: is_correct=1 行のスキップ"""

    def test_is_correct_1_row_has_is_fixed_0(self, config: OllamaCorrectionConfig, sample_df: pd.DataFrame) -> None:
        with patch("httpx.post", return_value=_make_correction_response(_NORMAL_CORRECTION_CSV)):
            corrector = OllamaLLMErrorCorrector(config)
            result = corrector.correct(sample_df)
        assert result.iloc[1]["is_fixed"] == 0

    def test_is_correct_1_row_construction_unchanged(
        self, config: OllamaCorrectionConfig, sample_df: pd.DataFrame
    ) -> None:
        with patch("httpx.post", return_value=_make_correction_response(_NORMAL_CORRECTION_CSV)):
            corrector = OllamaLLMErrorCorrector(config)
            result = corrector.correct(sample_df)
        assert result.iloc[1]["construction"] == "v-obj-comp[-ing]"

    def test_all_correct_no_llm_call(self, config: OllamaCorrectionConfig) -> None:
        df_all_correct = pd.DataFrame(
            {
                "verb": ["see", "break"],
                "construction": ["v-obj", "v-obj"],
                "indexed_token": [{1: "see"}, {1: "break"}],
                "indexed_sentence_token": [{0: "I", 1: "see"}, {0: "I", 1: "break"}],
                "sentence": ["I see.", "I break."],
                "is_correct": [1, 1],
            }
        )
        with patch("httpx.post") as mock_post:
            corrector = OllamaLLMErrorCorrector(config)
            result = corrector.correct(df_all_correct)
        mock_post.assert_not_called()
        assert list(result["is_fixed"]) == [0, 0]


class TestOllamaLLMErrorCorrectorRetryAndFallback:
    """OllamaLLMErrorCorrector: リトライと max_retries 超過フォールバック"""

    def test_retry_on_parse_failure_then_success(
        self, config: OllamaCorrectionConfig, sample_df: pd.DataFrame
    ) -> None:
        bad_resp = MagicMock()
        bad_resp.json.return_value = {"message": {"content": "invalid csv"}}
        good_resp = _make_correction_response(_NORMAL_CORRECTION_CSV)

        with patch("httpx.post", side_effect=[bad_resp, good_resp]), patch("time.sleep"):
            corrector = OllamaLLMErrorCorrector(config)
            result = corrector.correct(sample_df)
        assert list(result["is_fixed"]) == [1, 0, 1]

    def test_fallback_on_max_retries_exceeded(self, config: OllamaCorrectionConfig, sample_df: pd.DataFrame) -> None:
        # config.max_retries=1 → 試行合計 2 回すべて失敗
        bad_resp = MagicMock()
        bad_resp.json.return_value = {"message": {"content": "invalid csv"}}
        original_constructions = list(sample_df["construction"])

        with patch("httpx.post", return_value=bad_resp), patch("time.sleep"):
            corrector = OllamaLLMErrorCorrector(config)
            result = corrector.correct(sample_df)

        assert list(result["is_fixed"]) == [0, 0, 0]
        assert list(result["construction"]) == original_constructions

    def test_batch_processing_multiple_batches(self, prompt_file: Path) -> None:
        """batch_size=2 で is_correct=0 が 3 行 → 2 バッチ"""
        cfg = OllamaCorrectionConfig(max_retries=1, batch_size=2, system_prompt_path=prompt_file)
        df = pd.DataFrame(
            {
                "verb": ["v1", "v2", "v3", "v4"],
                "construction": ["v-nsubj"] * 4,
                "indexed_token": [{i: f"w{i}"} for i in range(4)],
                "indexed_sentence_token": [{i: f"s{i}"} for i in range(4)],
                "sentence": [f"Sentence {i}." for i in range(4)],
                "is_correct": [0, 0, 0, 1],
            }
        )
        resp1 = _make_correction_response(
            "row_id,construction,indexed_token\n0,v-obj,\"{0: 'w0'}\"\n1,v-obj,\"{1: 'w1'}\""
        )
        resp2 = _make_correction_response("row_id,construction,indexed_token\n0,v-obj,\"{2: 'w2'}\"")
        with patch("httpx.post", side_effect=[resp1, resp2]) as mock_post:
            corrector = OllamaLLMErrorCorrector(cfg)
            result = corrector.correct(df)
        assert mock_post.call_count == 2
        assert list(result["is_fixed"]) == [1, 1, 1, 0]


class TestOllamaLLMErrorCorrectorEdgeCases:
    """OllamaLLMErrorCorrector: エッジケース"""

    def test_indexed_token_json_keys_normalized(self, config: OllamaCorrectionConfig, sample_df: pd.DataFrame) -> None:
        """LLM が JSON スタイル文字列キー（{"1": "see"}）を返した場合に int に正規化する。"""
        json_key_csv = (
            "row_id,construction,indexed_token\n"
            '0,v-obj,"{""1"": ""see"", ""2"": ""him""}"\n'
            '1,v-obj,"{""3"": ""break""}"'
        )
        with patch("httpx.post", return_value=_make_correction_response(json_key_csv)):
            corrector = OllamaLLMErrorCorrector(config)
            result = corrector.correct(sample_df)
        assert result.iloc[0]["indexed_token"] == {1: "see", 2: "him"}
        assert result.iloc[0]["is_fixed"] == 1

    def test_indexed_token_conversion_failure_row_is_fixed_0(
        self, config: OllamaCorrectionConfig, sample_df: pd.DataFrame
    ) -> None:
        """indexed_token が変換できない行は is_fixed=0 で元の値を保持する。"""
        bad_token_csv = "row_id,construction,indexed_token\n0,v-obj,not_a_dict\n1,v-obj,\"{3: 'break'}\""
        with patch("httpx.post", return_value=_make_correction_response(bad_token_csv)):
            corrector = OllamaLLMErrorCorrector(config)
            result = corrector.correct(sample_df)
        # row 0: indexed_token 変換失敗 → is_fixed=0, 元の construction を保持
        assert result.iloc[0]["is_fixed"] == 0
        assert result.iloc[0]["construction"] == "v-obj-comp[bare-inf]"
        # row 2: 変換成功 → is_fixed=1
        assert result.iloc[2]["is_fixed"] == 1


class TestOllamaLLMErrorCorrectorHttpError:
    """OllamaLLMErrorCorrector: HTTP エラー・タイムアウト時のリトライとフォールバック"""

    def test_timeout_retries_then_succeeds(self, config: OllamaCorrectionConfig, sample_df: pd.DataFrame) -> None:
        good_resp = _make_correction_response(_NORMAL_CORRECTION_CSV)
        with (
            patch("httpx.post", side_effect=[httpx.ReadTimeout("timeout"), good_resp]),
            patch("time.sleep") as mock_sleep,
        ):
            corrector = OllamaLLMErrorCorrector(config)
            result = corrector.correct(sample_df)
        assert list(result["is_fixed"]) == [1, 0, 1]
        mock_sleep.assert_called_once_with(1)  # 2**0 = 1s

    def test_network_error_retries_then_succeeds(
        self, config: OllamaCorrectionConfig, sample_df: pd.DataFrame
    ) -> None:
        good_resp = _make_correction_response(_NORMAL_CORRECTION_CSV)
        with (
            patch("httpx.post", side_effect=[httpx.ConnectError("refused"), good_resp]),
            patch("time.sleep"),
        ):
            corrector = OllamaLLMErrorCorrector(config)
            result = corrector.correct(sample_df)
        assert list(result["is_fixed"]) == [1, 0, 1]

    def test_http_status_error_retries_then_succeeds(
        self, config: OllamaCorrectionConfig, sample_df: pd.DataFrame
    ) -> None:
        error_resp = MagicMock()
        error_resp.raise_for_status.side_effect = httpx.HTTPStatusError(
            "500", request=MagicMock(), response=MagicMock()
        )
        good_resp = _make_correction_response(_NORMAL_CORRECTION_CSV)
        with (
            patch("httpx.post", side_effect=[error_resp, good_resp]),
            patch("time.sleep"),
        ):
            corrector = OllamaLLMErrorCorrector(config)
            result = corrector.correct(sample_df)
        assert list(result["is_fixed"]) == [1, 0, 1]

    def test_timeout_all_retries_exhausted_returns_fallback(
        self, config: OllamaCorrectionConfig, sample_df: pd.DataFrame
    ) -> None:
        # config.max_retries=1 → 試行合計 2 回すべてタイムアウト
        original_constructions = list(sample_df["construction"])
        with (
            patch("httpx.post", side_effect=httpx.ReadTimeout("timeout")),
            patch("time.sleep"),
        ):
            corrector = OllamaLLMErrorCorrector(config)
            result = corrector.correct(sample_df)
        assert list(result["is_fixed"]) == [0, 0, 0]
        assert list(result["construction"]) == original_constructions

    def test_invalid_json_response_body_treated_as_parse_failure(
        self, config: OllamaCorrectionConfig, sample_df: pd.DataFrame
    ) -> None:
        bad_json_resp = MagicMock()
        bad_json_resp.raise_for_status.return_value = None
        bad_json_resp.json.side_effect = ValueError("invalid json")
        good_resp = _make_correction_response(_NORMAL_CORRECTION_CSV)
        with (
            patch("httpx.post", side_effect=[bad_json_resp, good_resp]),
            patch("time.sleep"),
        ):
            corrector = OllamaLLMErrorCorrector(config)
            result = corrector.correct(sample_df)
        assert list(result["is_fixed"]) == [1, 0, 1]


# --------------------------------------------------------------------------- #
# BertSrlCorrector のテスト
# --------------------------------------------------------------------------- #

_MODULE = "vsf_freq_counter.pipeline.verb_construction_correction_modules.llm_error_corrector"


# --- _build_token_char_spans ------------------------------------------------


class TestBuildTokenCharSpans:
    """_build_token_char_spans() のユニットテスト"""

    def test_verb_in_middle(self) -> None:
        # "She [V] talked to him"
        # She:[0,3) [V] talked:[4,14) to:[15,17) him:[18,21)
        result = _build_token_char_spans({0: "She", 1: "talked", 2: "to", 3: "him"}, verb_idx=1)
        assert result == [(0, 0, 3), (1, 4, 14), (2, 15, 17), (3, 18, 21)]

    def test_verb_at_start(self) -> None:
        # "[V] go home"
        # [V] go:[0,6) home:[7,11)
        result = _build_token_char_spans({0: "go", 1: "home"}, verb_idx=0)
        assert result == [(0, 0, 6), (1, 7, 11)]

    def test_single_verb_token(self) -> None:
        # "[V] run" = 7 chars
        result = _build_token_char_spans({0: "run"}, verb_idx=0)
        assert result == [(0, 0, 7)]

    def test_non_verb_tokens_no_prefix(self) -> None:
        # "I [V] go"
        # I:[0,1) [V] go:[2,8)
        result = _build_token_char_spans({0: "I", 1: "go"}, verb_idx=1)
        assert result == [(0, 0, 1), (1, 2, 8)]

    def test_sorted_by_token_index(self) -> None:
        # indices not contiguous: 0, 2, 5
        result = _build_token_char_spans({5: "there", 0: "Go", 2: "over"}, verb_idx=0)
        # sorted order: 0, 2, 5
        # [V] Go:[0,6) over:[7,11) there:[12,17)
        assert result == [(0, 0, 6), (2, 7, 11), (5, 12, 17)]


# --- _align_srl_to_token_indices --------------------------------------------


class TestAlignSrlToTokenIndices:
    """_align_srl_to_token_indices() のユニットテスト"""

    # "She [V] talked to him": She:[0,3) [V]talked:[4,14) to:[15,17) him:[18,21)
    _IST = {0: "She", 1: "talked", 2: "to", 3: "him"}
    _VERB_IDX = 1

    def test_entity_covers_single_token(self) -> None:
        entities = [{"entity_group": "V", "start": 4, "end": 14}]
        result = _align_srl_to_token_indices(entities, self._IST, self._VERB_IDX)
        assert result[0] == set()
        assert result[1] == {"V"}
        assert result[2] == set()
        assert result[3] == set()

    def test_entity_covers_multiple_tokens(self) -> None:
        entities = [{"entity_group": "ARG1", "start": 15, "end": 21}]
        result = _align_srl_to_token_indices(entities, self._IST, self._VERB_IDX)
        assert "ARG1" in result[2]
        assert "ARG1" in result[3]
        assert "ARG1" not in result[0]
        assert "ARG1" not in result[1]

    def test_multiple_entities_assigned_separately(self) -> None:
        entities = [
            {"entity_group": "V", "start": 4, "end": 14},
            {"entity_group": "ARG1", "start": 15, "end": 21},
        ]
        result = _align_srl_to_token_indices(entities, self._IST, self._VERB_IDX)
        assert result[1] == {"V"}
        assert result[2] == {"ARG1"}
        assert result[3] == {"ARG1"}

    def test_entity_without_start_end_assigns_no_labels(self) -> None:
        # start/end なし → graceful degradation、ラベル付与なし
        entities = [{"entity_group": "ARG1", "word": "talked"}]
        result = _align_srl_to_token_indices(entities, self._IST, self._VERB_IDX)
        assert all(labels == set() for labels in result.values())

    def test_empty_entities_all_labels_empty(self) -> None:
        result = _align_srl_to_token_indices([], self._IST, self._VERB_IDX)
        assert all(labels == set() for labels in result.values())

    def test_overlapping_entities_accumulate_labels(self) -> None:
        # 同一トークンに複数エンティティが重なる場合
        entities = [
            {"entity_group": "V", "start": 4, "end": 14},
            {"entity_group": "ARG0", "start": 4, "end": 14},
        ]
        result = _align_srl_to_token_indices(entities, self._IST, self._VERB_IDX)
        assert result[1] == {"V", "ARG0"}

    def test_entity_word_containing_v_marker_adds_v_label(self) -> None:
        # entity_group が "V" でなくても word に "[ v ]" が含まれれば "V" ラベルが付与される
        entities = [{"entity_group": "ARG0", "word": "[ v ] talked", "start": 4, "end": 14}]
        result = _align_srl_to_token_indices(entities, self._IST, self._VERB_IDX)
        assert result[1] == {"ARG0", "V"}
        assert result[0] == set()
        assert result[2] == set()
        assert result[3] == set()


# --- fixtures for BertSrlCorrector -----------------------------------------


@pytest.fixture
def srl_config() -> BertSrlConfig:
    return BertSrlConfig(model="test-model", device=-1, batch_size=2)


@pytest.fixture
def obl_sample_df() -> pd.DataFrame:
    """is_correct=[0, 1, 0] で、obl タグを持つ行を含む DataFrame。"""
    return pd.DataFrame(
        {
            "verb": ["talk", "keep", "go"],
            "construction": ["v-obl[to]", "v-obj-comp[-ing]", "v-obl[in]"],
            "indexed_token": [
                {1: "talk", 2: "to"},
                {15: "keep", 16: "them", 17: "waiting"},
                {1: "go", 2: "in"},
            ],
            "indexed_sentence_token": [
                {0: "She", 1: "talked", 2: "to", 3: "him"},
                {14: "We", 15: "kept", 16: "them", 17: "waiting"},
                {0: "He", 1: "went", 2: "in", 3: "there"},
            ],
            "sentence": [
                "She talked to him.",
                "We kept them waiting.",
                "He went in there.",
            ],
            "is_correct": [0, 1, 0],
        }
    )


def _make_mock_pipe(srl_by_sentence: dict[str, list[dict]]) -> MagicMock:
    """文ごとの SRL 結果を返す pipeline モック（文長ソートで呼び出し順が変わっても対応できる）。"""
    return MagicMock(side_effect=lambda batch, **kwargs: [srl_by_sentence.get(s, []) for s in batch])


# --- TestBertSrlCorrectorNormalCase ----------------------------------------

# obl_sample_df row 0: "She [V] talked to him"
#   She:[0,3)  [V] talked:[4,14)  to:[15,17)  him:[18,21)
# obl_sample_df row 2: "He [V] went in there"
#   He:[0,2)  [V] went:[3,11)  in:[12,14)  there:[15,20)

_ROW0_SENT = "She [V] talked to him"
_ROW2_SENT = "He [V] went in there"
_ROW0_V_ENTITY = {"entity_group": "ARG0", "word": "[V] talked", "start": 4, "end": 14}
_ROW0_ARG1_ENTITY = {"entity_group": "ARG1", "word": "to him", "start": 15, "end": 21}
_ROW0_ARGMLOC_ENTITY = {"entity_group": "ARGM-LOC", "word": "to him", "start": 15, "end": 21}

_ROW2_V_ENTITY = {"entity_group": "ARG0", "word": "[V] went", "start": 3, "end": 11}
_ROW2_ARG1_ENTITY = {"entity_group": "ARG1", "word": "in there", "start": 12, "end": 20}
_ROW2_ARGMLOC_ENTITY = {"entity_group": "ARGM-LOC", "word": "in there", "start": 12, "end": 20}


class TestBertSrlCorrectorNormalCase:
    """BertSrlCorrector: 正常ケース"""

    def test_correct_adds_is_fixed_column(self, srl_config: BertSrlConfig, obl_sample_df: pd.DataFrame) -> None:
        pipe = _make_mock_pipe(
            {_ROW0_SENT: [_ROW0_V_ENTITY, _ROW0_ARG1_ENTITY], _ROW2_SENT: [_ROW2_V_ENTITY, _ROW2_ARGMLOC_ENTITY]}
        )
        with patch(f"{_MODULE}._build_pipeline", return_value=pipe):
            corrector = BertSrlCorrector(srl_config)
            result = corrector.correct(obl_sample_df)
        assert "is_fixed" in result.columns

    def test_correct_removes_adjunct_obl_and_sets_is_fixed_1(
        self, srl_config: BertSrlConfig, obl_sample_df: pd.DataFrame
    ) -> None:
        pipe = _make_mock_pipe(
            {_ROW0_SENT: [_ROW0_V_ENTITY, _ROW0_ARG1_ENTITY], _ROW2_SENT: [_ROW2_V_ENTITY, _ROW2_ARGMLOC_ENTITY]}
        )
        with patch(f"{_MODULE}._build_pipeline", return_value=pipe):
            corrector = BertSrlCorrector(srl_config)
            result = corrector.correct(obl_sample_df)
        # row 0: obl[to] は core → 変更なし → is_fixed=0
        assert result.iloc[0]["is_fixed"] == 0
        assert result.iloc[0]["construction"] == "v-obl[to]"
        # row 2: obl[in] は adjunct → 削除 → is_fixed=1
        assert result.iloc[2]["is_fixed"] == 1
        assert result.iloc[2]["construction"] == "v"

    def test_correct_keeps_core_obl_construction_unchanged(
        self, srl_config: BertSrlConfig, obl_sample_df: pd.DataFrame
    ) -> None:
        pipe = _make_mock_pipe(
            {_ROW0_SENT: [_ROW0_V_ENTITY, _ROW0_ARG1_ENTITY], _ROW2_SENT: [_ROW2_V_ENTITY, _ROW2_ARG1_ENTITY]}
        )
        with patch(f"{_MODULE}._build_pipeline", return_value=pipe):
            corrector = BertSrlCorrector(srl_config)
            result = corrector.correct(obl_sample_df)
        assert result.iloc[0]["construction"] == "v-obl[to]"
        assert result.iloc[2]["construction"] == "v-obl[in]"
        assert list(result["is_fixed"]) == [0, 0, 0]

    def test_correct_preserves_row_count(self, srl_config: BertSrlConfig, obl_sample_df: pd.DataFrame) -> None:
        pipe = _make_mock_pipe({})
        with patch(f"{_MODULE}._build_pipeline", return_value=pipe):
            corrector = BertSrlCorrector(srl_config)
            result = corrector.correct(obl_sample_df)
        assert len(result) == len(obl_sample_df)

    def test_correct_does_not_modify_input_df(self, srl_config: BertSrlConfig, obl_sample_df: pd.DataFrame) -> None:
        original_constructions = list(obl_sample_df["construction"])
        pipe = _make_mock_pipe(
            {_ROW0_SENT: [_ROW0_V_ENTITY, _ROW0_ARGMLOC_ENTITY], _ROW2_SENT: [_ROW2_V_ENTITY, _ROW2_ARGMLOC_ENTITY]}
        )
        with patch(f"{_MODULE}._build_pipeline", return_value=pipe):
            corrector = BertSrlCorrector(srl_config)
            corrector.correct(obl_sample_df)
        assert list(obl_sample_df["construction"]) == original_constructions
        assert "is_fixed" not in obl_sample_df.columns

    def test_call_alias_equals_correct(self, srl_config: BertSrlConfig, obl_sample_df: pd.DataFrame) -> None:
        pipe = _make_mock_pipe(
            {_ROW0_SENT: [_ROW0_V_ENTITY, _ROW0_ARGMLOC_ENTITY], _ROW2_SENT: [_ROW2_V_ENTITY, _ROW2_ARGMLOC_ENTITY]}
        )
        with patch(f"{_MODULE}._build_pipeline", return_value=pipe):
            corrector = BertSrlCorrector(srl_config)
            result_correct = corrector.correct(obl_sample_df.copy())
            result_call = corrector(obl_sample_df.copy())
        pd.testing.assert_frame_equal(result_correct, result_call)


# --- TestBertSrlCorrectorSkip ----------------------------------------------


class TestBertSrlCorrectorSkip:
    """BertSrlCorrector: スキップケース"""

    def test_all_correct_no_pipeline_call(self, srl_config: BertSrlConfig) -> None:
        df = pd.DataFrame(
            {
                "verb": ["talk"],
                "construction": ["v-obl[to]"],
                "indexed_token": [{1: "talk", 2: "to"}],
                "indexed_sentence_token": [{0: "She", 1: "talked", 2: "to", 3: "him"}],
                "sentence": ["She talked to him."],
                "is_correct": [1],
            }
        )
        pipe = MagicMock()
        with patch(f"{_MODULE}._build_pipeline", return_value=pipe):
            corrector = BertSrlCorrector(srl_config)
            result = corrector.correct(df)
        pipe.assert_not_called()
        assert list(result["is_fixed"]) == [0]

    def test_verb_not_in_indexed_sentence_token_skips_row(self, srl_config: BertSrlConfig) -> None:
        """indexed_sentence_token に verb_idx がない行は is_fixed=0 のまま。"""
        df = pd.DataFrame(
            {
                "verb": ["talk"],
                "construction": ["v-obl[to]"],
                "indexed_token": [{99: "talk", 100: "to"}],  # 99 は indexed_sentence_token にない
                "indexed_sentence_token": [{0: "She", 1: "talked", 2: "to", 3: "him"}],
                "sentence": ["She talked to him."],
                "is_correct": [0],
            }
        )
        pipe = MagicMock(return_value=[[]])
        with patch(f"{_MODULE}._build_pipeline", return_value=pipe):
            corrector = BertSrlCorrector(srl_config)
            result = corrector.correct(df)
        assert result.iloc[0]["is_fixed"] == 0
        assert result.iloc[0]["construction"] == "v-obl[to]"

    def test_verb_idx_missing_from_indexed_sentence_token_skips_row(self, srl_config: BertSrlConfig) -> None:
        """indexed_sentence_token から verb_idx が欠落している行は is_fixed=0 のまま。"""
        df = pd.DataFrame(
            {
                "verb": ["talk"],
                "construction": ["v-obl[to]"],
                "indexed_token": [{1: "talk", 2: "to"}],
                "indexed_sentence_token": [{0: "She", 2: "to", 3: "him"}],  # index 1 が欠落
                "sentence": ["She talked to him."],
                "is_correct": [0],
            }
        )
        pipe = MagicMock(return_value=[[]])
        with patch(f"{_MODULE}._build_pipeline", return_value=pipe):
            corrector = BertSrlCorrector(srl_config)
            result = corrector.correct(df)
        assert result.iloc[0]["is_fixed"] == 0

    def test_no_obl_in_construction_is_fixed_stays_0(self, srl_config: BertSrlConfig) -> None:
        """obl を含まない construction は、全要素が core スパンにあれば is_fixed=0。"""
        # "I [V] saw him": I:[0,1) [V]saw:[2,9) him:[10,13)
        df = pd.DataFrame(
            {
                "verb": ["see"],
                "construction": ["v-obj"],
                "indexed_token": [{1: "see", 2: "him"}],
                "indexed_sentence_token": [{0: "I", 1: "saw", 2: "him"}],
                "sentence": ["I saw him."],
                "is_correct": [0],
            }
        )
        pipe = MagicMock(
            return_value=[
                [
                    {"entity_group": "ARG0", "word": "[V] saw", "start": 2, "end": 9},
                    {"entity_group": "ARG1", "word": "him", "start": 10, "end": 13},
                ]
            ]
        )
        with patch(f"{_MODULE}._build_pipeline", return_value=pipe):
            corrector = BertSrlCorrector(srl_config)
            result = corrector.correct(df)
        assert result.iloc[0]["is_fixed"] == 0
        assert result.iloc[0]["construction"] == "v-obj"


# --- TestBertSrlCorrectorBatch ---------------------------------------------


class TestBertSrlCorrectorBatch:
    """BertSrlCorrector: バッチ処理"""

    def test_all_sentences_passed_in_one_call(self, srl_config: BertSrlConfig) -> None:
        """is_correct=0 の 3 行をまとめて 1 回で渡し、バッチ分割は batch_size で推論器に任せる。"""
        cfg = BertSrlConfig(model="test-model", device=-1, batch_size=1)
        df = pd.DataFrame(
            {
                "verb": ["v1", "v2", "v3"],
                "construction": ["v-obl[to]", "v-obl[in]", "v-obl[on]"],
                "indexed_token": [{1: "v1", 2: "to"}, {1: "v2", 2: "in"}, {1: "v3", 2: "on"}],
                "indexed_sentence_token": [
                    {0: "She", 1: "v1ed", 2: "to", 3: "him"},
                    {0: "She", 1: "v2ed", 2: "in", 3: "there"},
                    {0: "She", 1: "v3ed", 2: "on", 3: "it"},
                ],
                "sentence": ["She v1ed to him.", "She v2ed in there.", "She v3ed on it."],
                "is_correct": [0, 0, 0],
            }
        )
        # "She [V] v1ed to him": She:[0,3) [V]v1ed:[4,12) to:[13,15) him:[16,19)
        # "She [V] v2ed in there": She:[0,3) [V]v2ed:[4,12) in:[13,15) there:[16,21)
        # "She [V] v3ed on it":  She:[0,3) [V]v3ed:[4,12) on:[13,15) it:[16,18)
        # 文長ソートで呼び出し順が入力順と変わるため、文ごとに結果を返す
        srl_by_sentence = {
            "She [V] v1ed to him": [
                {"entity_group": "ARG0", "word": "[V] v1ed", "start": 4, "end": 12},
                {"entity_group": "ARGM-LOC", "start": 13, "end": 19},
            ],  # to adjunct
            "She [V] v2ed in there": [
                {"entity_group": "ARG0", "word": "[V] v2ed", "start": 4, "end": 12},
                {"entity_group": "ARG1", "start": 13, "end": 21},
            ],  # in core
            "She [V] v3ed on it": [
                {"entity_group": "ARG0", "word": "[V] v3ed", "start": 4, "end": 12},
                {"entity_group": "ARGM-LOC", "start": 13, "end": 18},
            ],  # on adjunct
        }
        pipe = MagicMock(side_effect=lambda batch, **kwargs: [srl_by_sentence[s] for s in batch])
        with patch(f"{_MODULE}._build_pipeline", return_value=pipe):
            corrector = BertSrlCorrector(cfg)
            result = corrector.correct(df)
        assert pipe.call_count == 1
        assert pipe.call_args.kwargs["batch_size"] == 1
        # to は adjunct → 削除
        assert result.iloc[0]["is_fixed"] == 1
        assert result.iloc[0]["construction"] == "v"
        # in は core → 保持
        assert result.iloc[1]["is_fixed"] == 0
        assert result.iloc[1]["construction"] == "v-obl[in]"
        # on は adjunct → 削除
        assert result.iloc[2]["is_fixed"] == 1
        assert result.iloc[2]["construction"] == "v"

    def test_batch_results_aligned_with_input_rows(self, srl_config: BertSrlConfig) -> None:
        """同じ長さの 4 文は入力順のまま渡され、結果が正しいインデックスに対応する。"""
        cfg = BertSrlConfig(model="test-model", device=-1, batch_size=2)
        df = pd.DataFrame(
            {
                "verb": ["v1", "v2", "v3", "v4"],
                "construction": ["v-obl[to]", "v-obl[in]", "v-obl[on]", "v-obl[by]"],
                "indexed_token": [
                    {1: "v1", 2: "to"},
                    {1: "v2", 2: "in"},
                    {1: "v3", 2: "on"},
                    {1: "v4", 2: "by"},
                ],
                "indexed_sentence_token": [
                    {0: "A", 1: "v1ed", 2: "to", 3: "x"},
                    {0: "A", 1: "v2ed", 2: "in", 3: "x"},
                    {0: "A", 1: "v3ed", 2: "on", 3: "x"},
                    {0: "A", 1: "v4ed", 2: "by", 3: "x"},
                ],
                "sentence": [
                    "A v1ed to x.",
                    "A v2ed in x.",
                    "A v3ed on x.",
                    "A v4ed by x.",
                ],
                "is_correct": [0, 0, 0, 0],
            }
        )
        # "A [V] v1ed to x": A:[0,1) [V]v1ed:[2,10) to:[11,13) x:[14,15)
        # all rows same structure (v1ed/v2ed/v3ed/v4ed are 4chars each)
        pipe = MagicMock(
            return_value=[
                [
                    {"entity_group": "ARG0", "word": "[V] v1ed", "start": 2, "end": 10},
                    {"entity_group": "ARGM-LOC", "start": 11, "end": 15},
                ],  # to adjunct
                [
                    {"entity_group": "ARG0", "word": "[V] v2ed", "start": 2, "end": 10},
                    {"entity_group": "ARG1", "start": 11, "end": 15},
                ],  # in core
                [
                    {"entity_group": "ARG0", "word": "[V] v3ed", "start": 2, "end": 10},
                    {"entity_group": "ARGM-LOC", "start": 11, "end": 15},
                ],  # on adjunct
                [
                    {"entity_group": "ARG0", "word": "[V] v4ed", "start": 2, "end": 10},
                    {"entity_group": "ARG1", "start": 11, "end": 15},
                ],  # by core
            ]
        )
        with patch(f"{_MODULE}._build_pipeline", return_value=pipe):
            corrector = BertSrlCorrector(cfg)
            result = corrector.correct(df)
        assert pipe.call_count == 1
        assert result.iloc[0]["is_fixed"] == 1  # to adjunct
        assert result.iloc[1]["is_fixed"] == 0  # in core
        assert result.iloc[2]["is_fixed"] == 1  # on adjunct
        assert result.iloc[3]["is_fixed"] == 0  # by core

    def test_pipeline_receives_batch_size(self) -> None:
        """推論器にバッチ分割させるため batch_size を渡す。"""
        cfg = BertSrlConfig(model="test-model", device=-1, batch_size=4)
        df = pd.DataFrame(
            {
                "verb": ["talk"],
                "construction": ["v-obl[to]"],
                "indexed_token": [{1: "talk", 2: "to"}],
                "indexed_sentence_token": [{0: "She", 1: "talked", 2: "to", 3: "him"}],
                "sentence": ["She talked to him."],
                "is_correct": [0],
            }
        )
        pipe = MagicMock(return_value=[[]])
        with patch(f"{_MODULE}._build_pipeline", return_value=pipe):
            BertSrlCorrector(cfg).correct(df)
        assert pipe.call_args.kwargs["batch_size"] == 4

    def test_sentences_sorted_by_length_and_results_realigned(self) -> None:
        """文長でソートして pipeline に渡し、結果は元の行に戻す。"""
        cfg = BertSrlConfig(model="test-model", device=-1, batch_size=2)
        df = pd.DataFrame(
            {
                "verb": ["v1", "v2", "v3"],
                "construction": ["v-obl[to]", "v-obl[in]", "v-obl[on]"],
                "indexed_token": [{1: "v1", 2: "to"}, {1: "v2", 2: "in"}, {1: "v3", 2: "on"}],
                "indexed_sentence_token": [
                    {0: "Someone", 1: "v1ed", 2: "to", 3: "him"},  # 最長
                    {0: "A", 1: "v2ed", 2: "in", 3: "x"},  # 最短
                    {0: "She", 1: "v3ed", 2: "on", 3: "it"},
                ],
                "sentence": ["Someone v1ed to him.", "A v2ed in x.", "She v3ed on it."],
                "is_correct": [0, 0, 0],
            }
        )
        calls: list[list[str]] = []

        def fake_pipe(batch: list[str], **kwargs: object) -> list[list[dict]]:
            calls.append(list(batch))
            out = []
            for sent in batch:
                v_start = sent.index("[V]")
                v_end = sent.index(" ", v_start + 4)
                label = "ARGM-LOC" if "v1ed" in sent else "ARG1"  # row 0 だけ adjunct
                out.append(
                    [
                        {"entity_group": "ARG0", "word": sent[v_start:v_end], "start": v_start, "end": v_end},
                        {"entity_group": label, "start": v_end + 1, "end": len(sent)},
                    ]
                )
            return out

        pipe = MagicMock(side_effect=fake_pipe)
        with patch(f"{_MODULE}._build_pipeline", return_value=pipe):
            result = BertSrlCorrector(cfg).correct(df)
        flat = [s for batch in calls for s in batch]
        assert flat == sorted(flat, key=len)
        assert [len(batch) for batch in calls] == [3]
        assert list(result["is_fixed"]) == [1, 0, 0]
        assert list(result["construction"]) == ["v", "v-obl[in]", "v-obl[on]"]


# --- TestBertSrlCorrectorTodoCases ----------------------------------------


class TestBertSrlCorrectorTodoCases:
    """BertSrlCorrector: 旧実装の TODO ケース（インデックスベース実装で解消）"""

    def test_obl_head_in_arg_span_kept(self, srl_config: BertSrlConfig) -> None:
        """obl の head トークン（前置詞でない）が ARG スパンにある場合、obl は core として保持される。

        旧実装では ARG エンティティの先頭語が前置詞と一致しないため誤って削除されていた。
        例: "I accused him of crime" で ARG2="crime" (not "of crime")
        """
        # "I [V] accused him of crime"
        # I:[0,1) [V]accused:[2,13) him:[14,17) of:[18,20) crime:[21,26)
        df = pd.DataFrame(
            {
                "verb": ["accuse"],
                "construction": ["v-obj-obl[of]"],
                "indexed_token": [{1: "accused", 2: "him", 4: "crime"}],
                "indexed_sentence_token": [{0: "I", 1: "accused", 2: "him", 3: "of", 4: "crime"}],
                "sentence": ["I accused him of crime."],
                "is_correct": [0],
            }
        )
        pipe = MagicMock(
            return_value=[
                [
                    {"entity_group": "ARG0", "word": "I", "start": 0, "end": 1},
                    {"entity_group": "ARG0", "word": "[V] accused", "start": 2, "end": 13},
                    {"entity_group": "ARG1", "word": "him", "start": 14, "end": 17},
                    {"entity_group": "ARG2", "word": "crime", "start": 21, "end": 26},  # "of" は含まない
                ]
            ]
        )
        with patch(f"{_MODULE}._build_pipeline", return_value=pipe):
            corrector = BertSrlCorrector(srl_config)
            result = corrector.correct(df)
        assert result.iloc[0]["is_fixed"] == 0
        assert result.iloc[0]["construction"] == "v-obj-obl[of]"

    def test_obl_prep_in_v_span_kept(self, srl_config: BertSrlConfig) -> None:
        """前置詞が動詞と同じ V スパンに含まれる場合、obl は core として保持される。

        例: "She accused him of raping" で V="[V] accused of raping"（動詞複合体）
        """
        # "She [V] accused him of raping"
        # She:[0,3) [V]accused:[4,15) him:[16,19) of:[20,22) raping:[23,29)
        df = pd.DataFrame(
            {
                "verb": ["accuse"],
                "construction": ["v-obj-obl[of]"],
                "indexed_token": [{1: "accused", 2: "him", 3: "of"}],
                "indexed_sentence_token": [{0: "She", 1: "accused", 2: "him", 3: "of", 4: "raping"}],
                "sentence": ["She accused him of raping."],
                "is_correct": [0],
            }
        )
        # V スパンが "of" を含む（動詞複合体として扱われる）
        pipe = MagicMock(
            return_value=[
                [
                    {"entity_group": "ARG0", "word": "She", "start": 0, "end": 3},
                    {"entity_group": "ARG0", "word": "[V] accused of raping", "start": 4, "end": 29},
                    {"entity_group": "ARG1", "word": "him", "start": 16, "end": 19},
                ]
            ]
        )
        with patch(f"{_MODULE}._build_pipeline", return_value=pipe):
            corrector = BertSrlCorrector(srl_config)
            result = corrector.correct(df)
        assert result.iloc[0]["is_fixed"] == 0
        assert result.iloc[0]["construction"] == "v-obj-obl[of]"


# --- TestBertSrlCorrectorDeduplication ------------------------------------


class TestBertSrlCorrectorDeduplication:
    """BertSrlCorrector: 同一 ARGn ラベルの重複トークン除去"""

    def test_same_arg_label_tokens_deduplicated(self, srl_config: BertSrlConfig) -> None:
        """B & B のように複数トークンが同一 ARG1 スパンに属する場合、2 番目以降を除去する。

        marked: "We [V] recommend B & B to anyone"
        We:[0,2) [V]recommend:[3,16) B:[17,18) &:[19,20) B:[21,22) to:[23,25) anyone:[26,32)
        """
        df = pd.DataFrame(
            {
                "verb": ["recommend"],
                "construction": ["v-obj-obj-obj-obl[to]"],
                "indexed_token": [{1: "recommend", 2: "B", 3: "&", 4: "B", 6: "anyone"}],
                "indexed_sentence_token": [{0: "We", 1: "recommend", 2: "B", 3: "&", 4: "B", 5: "to", 6: "anyone"}],
                "sentence": ["We recommend B & B to anyone."],
                "is_correct": [0],
            }
        )
        pipe = MagicMock(
            return_value=[
                [
                    {"entity_group": "ARG0", "word": "[V] recommend", "start": 3, "end": 16},
                    {"entity_group": "ARG1", "word": "B & B", "start": 17, "end": 22},
                    {"entity_group": "ARG2", "word": "anyone", "start": 26, "end": 32},
                ]
            ]
        )
        with patch(f"{_MODULE}._build_pipeline", return_value=pipe):
            corrector = BertSrlCorrector(srl_config)
            result = corrector.correct(df)
        assert result.iloc[0]["is_fixed"] == 1
        assert result.iloc[0]["construction"] == "v-obj-obl[to]"
        assert result.iloc[0]["indexed_token"] == {1: "recommend", 2: "B", 6: "anyone"}

    def test_no_duplicate_arg_labels_unchanged(self, srl_config: BertSrlConfig) -> None:
        """各トークンが異なる ARGn ラベルを持つ場合、construction は変化しない。

        marked: "I [V] saw him"
        I:[0,1) [V]saw:[2,9) him:[10,13)
        """
        df = pd.DataFrame(
            {
                "verb": ["see"],
                "construction": ["v-obj"],
                "indexed_token": [{1: "saw", 2: "him"}],
                "indexed_sentence_token": [{0: "I", 1: "saw", 2: "him"}],
                "sentence": ["I saw him."],
                "is_correct": [0],
            }
        )
        pipe = MagicMock(
            return_value=[
                [
                    {"entity_group": "ARG0", "word": "[V] saw", "start": 2, "end": 9},
                    {"entity_group": "ARG1", "word": "him", "start": 10, "end": 13},
                ]
            ]
        )
        with patch(f"{_MODULE}._build_pipeline", return_value=pipe):
            corrector = BertSrlCorrector(srl_config)
            result = corrector.correct(df)
        assert result.iloc[0]["is_fixed"] == 0
        assert result.iloc[0]["construction"] == "v-obj"
        assert result.iloc[0]["indexed_token"] == {1: "saw", 2: "him"}


# --- _DirectTokenClassifier ------------------------------------------------


class _FakeWordPieceTokenizer:
    def convert_tokens_to_string(self, tokens: list[str]) -> str:
        return " ".join(tokens).replace(" ##", "").strip()


def _make_direct_classifier(id2label: dict[int, str]) -> _DirectTokenClassifier:
    """モデルを読み込まずに _group_entities だけを試すためのインスタンス。"""
    clf = object.__new__(_DirectTokenClassifier)
    clf._tokenizer = _FakeWordPieceTokenizer()
    clf._id2label = id2label
    clf._unk_token_id = 100
    return clf


class TestDirectTokenClassifierGrouping:
    """_DirectTokenClassifier._group_entities: HF pipeline の simple 集約の再現"""

    _ID2LABEL = {0: "ARG0", 1: "ARGM-LOC", 2: "B-ARG1", 3: "I-ARG1", 4: "O"}

    def test_adjacent_same_label_merged_and_special_tokens_skipped(self) -> None:
        clf = _make_direct_classifier(self._ID2LABEL)
        # [CLS] she [ v ] went in there [SEP] [PAD]
        sentence = "She [V] went in there"
        tokens = ["[CLS]", "she", "[", "v", "]", "went", "in", "there", "[SEP]", "[PAD]"]
        input_ids = [101, 1, 2, 3, 4, 5, 6, 7, 102, 0]
        preds = [4, 0, 0, 0, 0, 0, 1, 1, 4, 4]
        offsets = [[0, 0], [0, 3], [4, 5], [5, 6], [6, 7], [8, 12], [13, 15], [16, 21], [0, 0], [0, 0]]
        special = [1, 0, 0, 0, 0, 0, 0, 0, 1, 1]
        result = clf._group_entities(sentence, tokens, input_ids, preds, offsets, special)
        assert result == [
            {"entity_group": "ARG0", "word": "she [ v ] went", "start": 0, "end": 12},
            {"entity_group": "LOC", "word": "in there", "start": 13, "end": 21},
        ]

    def test_b_prefix_starts_new_group_and_o_is_dropped(self) -> None:
        clf = _make_direct_classifier(self._ID2LABEL)
        sentence = "a b c d"
        tokens = ["a", "b", "c", "d"]
        preds = [2, 3, 2, 4]
        offsets = [[0, 1], [2, 3], [4, 5], [6, 7]]
        result = clf._group_entities(sentence, tokens, [1, 2, 3, 4], preds, offsets, [0, 0, 0, 0])
        assert result == [
            {"entity_group": "ARG1", "word": "a b", "start": 0, "end": 3},
            {"entity_group": "ARG1", "word": "c", "start": 4, "end": 5},
        ]

    def test_unknown_token_uses_sentence_slice(self) -> None:
        clf = _make_direct_classifier(self._ID2LABEL)
        sentence = "x ☃"
        result = clf._group_entities(sentence, ["x", "[UNK]"], [1, 100], [0, 1], [[0, 1], [2, 3]], [0, 0])
        assert result[1]["word"] == "☃"

    def test_rejects_non_simple_aggregation(self) -> None:
        clf = _make_direct_classifier(self._ID2LABEL)
        with pytest.raises(ValueError):
            clf(["a"], aggregation_strategy="first")


_SRL_MODEL = BertSrlConfig().model


@pytest.fixture(scope="module")
def srl_models() -> tuple[object, _DirectTokenClassifier]:
    transformers = pytest.importorskip("transformers")
    try:
        pipe = transformers.pipeline("token-classification", model=_SRL_MODEL, device=-1)
        direct = _DirectTokenClassifier(_SRL_MODEL, -1)
    except OSError as e:  # モデルを取得できない環境
        pytest.skip(f"SRL model unavailable: {e}")
    return pipe, direct


def test_direct_classifier_matches_hf_pipeline(srl_models: tuple[object, _DirectTokenClassifier]) -> None:
    """実モデルで HF pipeline（simple 集約）と entity が一致する（長さの違う文のバッチ・UNK・切り詰めを含む）。"""
    pipe, direct = srl_models
    sentences = [
        "She [V] talked to him about the weather yesterday .",
        "[V] Go !",
        "He [V] said ☃ was 𝔘 odd",
        "I think that we [V] kept them waiting in the rain for hours , which was n't nice .",
        " ".join(["word"] * 600) + " [V] ran",
    ]
    expected = pipe(sentences, aggregation_strategy="simple", batch_size=2)  # type: ignore[operator]
    actual = direct(sentences, batch_size=2)

    def key(results: list[list[dict]]) -> list[list[tuple]]:
        return [[(e["entity_group"], e["word"], e["start"], e["end"]) for e in r] for r in results]

    assert key(actual) == key(expected)

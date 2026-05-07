"""_parse_correction_csv, _convert_indexed_token_str, OllamaLLMErrorCorrector のユニットテスト"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
import pandas as pd
import pytest

from vsf_freq_counter.pipeline.verb_construction_correction_modules.llm_error_corrector import (
    BertSrlConfig,
    BertSrlOblRemover,
    OllamaCorrectionConfig,
    OllamaLLMErrorCorrector,
    _convert_indexed_token_str,
    _insert_v_marker,
    _is_prep_core_srl,
    _normalize_prep,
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
    "row_id,construction,indexed_token\n"
    "0,v-obj,\"{1: 'see', 2: 'him'}\"\n"
    "1,v-obj,\"{3: 'break'}\""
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

    def test_fallback_on_max_retries_exceeded(
        self, config: OllamaCorrectionConfig, sample_df: pd.DataFrame
    ) -> None:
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
            "row_id,construction,indexed_token\n"
            "0,v-obj,\"{0: 'w0'}\"\n"
            "1,v-obj,\"{1: 'w1'}\""
        )
        resp2 = _make_correction_response(
            "row_id,construction,indexed_token\n"
            "0,v-obj,\"{2: 'w2'}\""
        )
        with patch("httpx.post", side_effect=[resp1, resp2]) as mock_post:
            corrector = OllamaLLMErrorCorrector(cfg)
            result = corrector.correct(df)
        assert mock_post.call_count == 2
        assert list(result["is_fixed"]) == [1, 1, 1, 0]


class TestOllamaLLMErrorCorrectorEdgeCases:
    """OllamaLLMErrorCorrector: エッジケース"""

    def test_indexed_token_json_keys_normalized(
        self, config: OllamaCorrectionConfig, sample_df: pd.DataFrame
    ) -> None:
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
        bad_token_csv = (
            "row_id,construction,indexed_token\n"
            "0,v-obj,not_a_dict\n"
            "1,v-obj,\"{3: 'break'}\""
        )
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
# BertSrlOblRemover のテスト
# --------------------------------------------------------------------------- #

_MODULE = "vsf_freq_counter.pipeline.verb_construction_correction_modules.llm_error_corrector"


# --- _insert_v_marker -------------------------------------------------------


class TestInsertVMarker:
    def test_inserts_before_verb(self) -> None:
        result = _insert_v_marker("I saw him break the vase.", "saw")
        assert result == "I [V] saw him break the vase."

    def test_inserts_correctly_at_sentence_start(self) -> None:
        result = _insert_v_marker("Broke the window.", "Broke")
        assert result == "[V] Broke the window."

    def test_case_insensitive(self) -> None:
        result = _insert_v_marker("She BROKE the vase.", "broke")
        assert result == "She [V] BROKE the vase."

    def test_verb_not_found_returns_none(self) -> None:
        assert _insert_v_marker("I saw him.", "run") is None


# --- _normalize_prep / _is_prep_core_srl ------------------------------------


class TestNormalizePrepAndIsPrepCoreSrl:
    def test_normalize_prep_already_simple(self) -> None:
        assert _normalize_prep("to") == "to"

    def test_normalize_prep_strips_suffix_after_hyphen(self) -> None:
        assert _normalize_prep("to-inf") == "to"

    def test_normalize_prep_strips_suffix_after_colon(self) -> None:
        assert _normalize_prep("in:loc") == "in"

    def test_normalize_prep_lowercase(self) -> None:
        assert _normalize_prep("  IN  ") == "in"

    def test_is_prep_core_srl_arg0_returns_true(self) -> None:
        entities = [{"entity_group": "ARG0", "word": "John"}]
        assert _is_prep_core_srl(entities, "john") is True

    def test_is_prep_core_srl_arg1_returns_true(self) -> None:
        entities = [{"entity_group": "ARG1", "word": "to school and back"}]
        assert _is_prep_core_srl(entities, "to") is True

    def test_is_prep_core_srl_argm_returns_false(self) -> None:
        entities = [{"entity_group": "ARGM-LOC", "word": "in the park"}]
        assert _is_prep_core_srl(entities, "in") is False

    def test_is_prep_core_srl_no_matching_prep_returns_false(self) -> None:
        entities = [{"entity_group": "ARG1", "word": "to school"}]
        assert _is_prep_core_srl(entities, "in") is False

    def test_is_prep_core_srl_empty_entities_returns_false(self) -> None:
        assert _is_prep_core_srl([], "to") is False


# --- fixtures for BertSrlOblRemover -----------------------------------------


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


def _make_mock_pipe(side_effect: object) -> MagicMock:
    mock = MagicMock()
    mock.side_effect = side_effect
    return mock


# --- TestBertSrlOblRemoverNormalCase ----------------------------------------


class TestBertSrlOblRemoverNormalCase:
    """BertSrlOblRemover: 正常ケース"""

    def test_correct_adds_is_fixed_column(
        self, srl_config: BertSrlConfig, obl_sample_df: pd.DataFrame
    ) -> None:
        # batch_size=2, error rows=2 → 1 回のバッチ呼び出しで両行の結果を返す
        pipe = _make_mock_pipe(
            [
                [
                    [{"entity_group": "ARG1", "word": "to him"}],
                    [{"entity_group": "ARGM-LOC", "word": "in there"}],
                ]
            ]
        )
        with patch(f"{_MODULE}._build_pipeline", return_value=pipe):
            corrector = BertSrlOblRemover(srl_config)
            result = corrector.correct(obl_sample_df)
        assert "is_fixed" in result.columns

    def test_correct_removes_adjunct_obl_and_sets_is_fixed_1(
        self, srl_config: BertSrlConfig, obl_sample_df: pd.DataFrame
    ) -> None:
        pipe = _make_mock_pipe(
            [
                [
                    [{"entity_group": "ARG1", "word": "to him"}],      # row 0: core
                    [{"entity_group": "ARGM-LOC", "word": "in there"}], # row 2: adjunct
                ]
            ]
        )
        with patch(f"{_MODULE}._build_pipeline", return_value=pipe):
            corrector = BertSrlOblRemover(srl_config)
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
            [
                [
                    [{"entity_group": "ARG1", "word": "to him"}],
                    [{"entity_group": "ARG1", "word": "in the office"}],
                ]
            ]
        )
        with patch(f"{_MODULE}._build_pipeline", return_value=pipe):
            corrector = BertSrlOblRemover(srl_config)
            result = corrector.correct(obl_sample_df)
        assert result.iloc[0]["construction"] == "v-obl[to]"
        assert result.iloc[2]["construction"] == "v-obl[in]"
        assert list(result["is_fixed"]) == [0, 0, 0]

    def test_correct_preserves_row_count(
        self, srl_config: BertSrlConfig, obl_sample_df: pd.DataFrame
    ) -> None:
        pipe = _make_mock_pipe([[[], []]])
        with patch(f"{_MODULE}._build_pipeline", return_value=pipe):
            corrector = BertSrlOblRemover(srl_config)
            result = corrector.correct(obl_sample_df)
        assert len(result) == len(obl_sample_df)

    def test_correct_does_not_modify_input_df(
        self, srl_config: BertSrlConfig, obl_sample_df: pd.DataFrame
    ) -> None:
        original_constructions = list(obl_sample_df["construction"])
        pipe = _make_mock_pipe(
            [
                [
                    [{"entity_group": "ARGM-LOC", "word": "to him"}],
                    [{"entity_group": "ARGM-LOC", "word": "in there"}],
                ]
            ]
        )
        with patch(f"{_MODULE}._build_pipeline", return_value=pipe):
            corrector = BertSrlOblRemover(srl_config)
            corrector.correct(obl_sample_df)
        assert list(obl_sample_df["construction"]) == original_constructions
        assert "is_fixed" not in obl_sample_df.columns

    def test_call_alias_equals_correct(
        self, srl_config: BertSrlConfig, obl_sample_df: pd.DataFrame
    ) -> None:
        # correct() と __call__() それぞれ 1 回バッチ呼び出し → 計 2 アイテム
        pipe = _make_mock_pipe(
            [
                [
                    [{"entity_group": "ARGM-LOC", "word": "to him"}],
                    [{"entity_group": "ARGM-LOC", "word": "in there"}],
                ],
                [
                    [{"entity_group": "ARGM-LOC", "word": "to him"}],
                    [{"entity_group": "ARGM-LOC", "word": "in there"}],
                ],
            ]
        )
        with patch(f"{_MODULE}._build_pipeline", return_value=pipe):
            corrector = BertSrlOblRemover(srl_config)
            result_correct = corrector.correct(obl_sample_df.copy())
            result_call = corrector(obl_sample_df.copy())
        pd.testing.assert_frame_equal(result_correct, result_call)


# --- TestBertSrlOblRemoverSkip ----------------------------------------------


class TestBertSrlOblRemoverSkip:
    """BertSrlOblRemover: スキップケース"""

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
            corrector = BertSrlOblRemover(srl_config)
            result = corrector.correct(df)
        pipe.assert_not_called()
        assert list(result["is_fixed"]) == [0]

    def test_verb_not_in_indexed_sentence_token_skips_row(
        self, srl_config: BertSrlConfig
    ) -> None:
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
            corrector = BertSrlOblRemover(srl_config)
            result = corrector.correct(df)
        assert result.iloc[0]["is_fixed"] == 0
        assert result.iloc[0]["construction"] == "v-obl[to]"

    def test_verb_not_found_in_sentence_string_skips_row(
        self, srl_config: BertSrlConfig
    ) -> None:
        """indexed_sentence_token の verb_token が sentence に存在しない場合は is_fixed=0。"""
        df = pd.DataFrame(
            {
                "verb": ["talk"],
                "construction": ["v-obl[to]"],
                "indexed_token": [{1: "talk", 2: "to"}],
                "indexed_sentence_token": [{0: "She", 1: "XXXXXX", 2: "to", 3: "him"}],
                "sentence": ["She talked to him."],
                "is_correct": [0],
            }
        )
        pipe = MagicMock(return_value=[[]])
        with patch(f"{_MODULE}._build_pipeline", return_value=pipe):
            corrector = BertSrlOblRemover(srl_config)
            result = corrector.correct(df)
        assert result.iloc[0]["is_fixed"] == 0

    def test_no_obl_in_construction_is_fixed_stays_0(
        self, srl_config: BertSrlConfig
    ) -> None:
        """obl を含まない construction は SRL で entity が返っても is_fixed=0。"""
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
        pipe = MagicMock(return_value=[[{"entity_group": "ARGM-TMP", "word": "saw"}]])
        with patch(f"{_MODULE}._build_pipeline", return_value=pipe):
            corrector = BertSrlOblRemover(srl_config)
            result = corrector.correct(df)
        assert result.iloc[0]["is_fixed"] == 0
        assert result.iloc[0]["construction"] == "v-obj"


# --- TestBertSrlOblRemoverBatch ---------------------------------------------


class TestBertSrlOblRemoverBatch:
    """BertSrlOblRemover: バッチ処理"""

    def test_batch_processing_calls_pipeline_multiple_times(
        self, srl_config: BertSrlConfig
    ) -> None:
        """batch_size=1 で is_correct=0 が 3 行 → 3 回呼び出し"""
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
        pipe = MagicMock(
            side_effect=[
                [[{"entity_group": "ARGM-LOC", "word": "to him"}]],
                [[{"entity_group": "ARG1", "word": "in there"}]],
                [[{"entity_group": "ARGM-LOC", "word": "on it"}]],
            ]
        )
        with patch(f"{_MODULE}._build_pipeline", return_value=pipe):
            corrector = BertSrlOblRemover(cfg)
            result = corrector.correct(df)
        assert pipe.call_count == 3
        # to は adjunct → 削除
        assert result.iloc[0]["is_fixed"] == 1
        assert result.iloc[0]["construction"] == "v"
        # in は core → 保持
        assert result.iloc[1]["is_fixed"] == 0
        assert result.iloc[1]["construction"] == "v-obl[in]"
        # on は adjunct → 削除
        assert result.iloc[2]["is_fixed"] == 1
        assert result.iloc[2]["construction"] == "v"

    def test_batch_results_aligned_with_input_rows(
        self, srl_config: BertSrlConfig
    ) -> None:
        """batch_size=2 で 4 行 → 2 バッチ、結果が正しいインデックスに対応する。"""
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
        pipe = MagicMock(
            side_effect=[
                # バッチ 1: row 0, 1
                [
                    [{"entity_group": "ARGM-LOC", "word": "to x"}],
                    [{"entity_group": "ARG1", "word": "in x"}],
                ],
                # バッチ 2: row 2, 3
                [
                    [{"entity_group": "ARGM-LOC", "word": "on x"}],
                    [{"entity_group": "ARG1", "word": "by x"}],
                ],
            ]
        )
        with patch(f"{_MODULE}._build_pipeline", return_value=pipe):
            corrector = BertSrlOblRemover(cfg)
            result = corrector.correct(df)
        assert pipe.call_count == 2
        assert result.iloc[0]["is_fixed"] == 1  # to adjunct
        assert result.iloc[1]["is_fixed"] == 0  # in core
        assert result.iloc[2]["is_fixed"] == 1  # on adjunct
        assert result.iloc[3]["is_fixed"] == 0  # by core

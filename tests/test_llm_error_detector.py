"""OllamaLLMErrorDetector と _parse_json_results のテスト"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
import pandas as pd
import pytest

from vsf_freq_counter.pipeline.verb_construction_correction_modules.llm_error_detector import (
    OllamaDetectionConfig,
    OllamaLLMErrorDetector,
    PseudoLLMErrorDetector,
    _parse_json_results,
)

# --------------------------------------------------------------------------- #
# _parse_json_results のユニットテスト
# --------------------------------------------------------------------------- #


class TestParseJsonResults:
    """_parse_json_results() のユニットテスト"""

    # 正常系: プレーン JSON
    def test_plain_json(self) -> None:
        raw = '{"results": [1, 0, 1]}'
        assert _parse_json_results(raw, 3) == [1, 0, 1]

    # 正常系: JSON コードブロック形式
    def test_json_code_block(self) -> None:
        raw = '```json\n{"results": [0, 1]}\n```'
        assert _parse_json_results(raw, 2) == [0, 1]

    # 正常系: コードブロック前後に余分なテキストがある
    def test_json_code_block_with_surrounding_text(self) -> None:
        raw = 'Here are the results:\n```json\n{"results": [1, 1, 0]}\n```\nDone.'
        assert _parse_json_results(raw, 3) == [1, 1, 0]

    # 異常系: 長さ不一致
    def test_length_mismatch(self) -> None:
        raw = '{"results": [1, 0]}'
        assert _parse_json_results(raw, 3) is None

    # 異常系: 値域外（0 または 1 以外）
    def test_invalid_values(self) -> None:
        raw = '{"results": [1, 2, 0]}'
        assert _parse_json_results(raw, 3) is None

    # 異常系: results キーが存在しない
    def test_missing_results_key(self) -> None:
        raw = '{"data": [1, 0, 1]}'
        assert _parse_json_results(raw, 3) is None

    # 異常系: 不正な JSON 文字列
    def test_invalid_json(self) -> None:
        raw = "not json at all"
        assert _parse_json_results(raw, 2) is None

    # 異常系: results が list でない
    def test_results_not_list(self) -> None:
        raw = '{"results": 1}'
        assert _parse_json_results(raw, 1) is None

    # 正常系: 空バッチ（n_expected=0）
    def test_empty_batch(self) -> None:
        raw = '{"results": []}'
        assert _parse_json_results(raw, 0) == []


# --------------------------------------------------------------------------- #
# OllamaLLMErrorDetector のテスト（httpx モック使用）
# --------------------------------------------------------------------------- #


@pytest.fixture
def prompt_file(tmp_path: Path) -> Path:
    p = tmp_path / "error_detection_system_prompt.md"
    p.write_text("# Test System Prompt\nJudge correctness.", encoding="utf-8")
    return p


@pytest.fixture
def config(prompt_file: Path) -> OllamaDetectionConfig:
    return OllamaDetectionConfig(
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
    return pd.DataFrame(
        {
            "verb": ["see", "break", "keep"],
            "construction": ["v-obj-comp[bare-inf]", "v-obj", "v-obj-comp[-ing]"],
            "indexed_token": [
                {1: "see", 2: "him", 3: "break"},
                {3: "break", 6: "vase"},
                {15: "keep", 16: "them", 17: "waiting"},
            ],
            "indexed_sentence_token": [
                {0: "I", 1: "saw", 2: "him", 3: "break", 4: "the", 5: "vase"},
                {0: "I", 1: "saw", 2: "him", 3: "break", 4: "the", 5: "vase"},
                {14: "We", 15: "kept", 16: "them", 17: "waiting"},
            ],
            "sentence": [
                "I saw him break the vase.",
                "I saw him break the vase.",
                "We kept them waiting.",
            ],
            "_is_rule_error": [False, False, False],
        }
    )


@pytest.fixture
def sample_df_w_rule_error() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "verb": ["see", "break", "keep"],
            "construction": ["v-obj-comp[bare-inf]", "v-obj", "v-obj-comp[-ing]"],
            "indexed_token": [
                {1: "see", 2: "him", 3: "break"},
                {3: "break", 6: "vase"},
                {15: "keep", 16: "them", 17: "waiting"},
            ],
            "indexed_sentence_token": [
                {0: "I", 1: "saw", 2: "him", 3: "break", 4: "the", 5: "vase"},
                {0: "I", 1: "saw", 2: "him", 3: "break", 4: "the", 5: "vase"},
                {14: "We", 15: "kept", 16: "them", 17: "waiting"},
            ],
            "sentence": [
                "I saw him break the vase.",
                "I saw him break the vase.",
                "We kept them waiting.",
            ],
            "_is_rule_error": [False, False, True],
        }
    )


def _make_ollama_response(results: list[int]) -> MagicMock:
    mock_resp = MagicMock()
    mock_resp.json.return_value = {"message": {"content": f'{{"results": {results}}}'}}
    return mock_resp


class TestOllamaLLMErrorDetectorNormalCase:
    """OllamaLLMErrorDetector: 正常ケース"""

    def test_detect_adds_is_correct_column(self, config: OllamaDetectionConfig, sample_df: pd.DataFrame) -> None:
        with patch("httpx.post", return_value=_make_ollama_response([1, 0, 1])):
            detector = OllamaLLMErrorDetector(config)
            result = detector.detect(sample_df)
        assert "is_correct" in result.columns

    def test_detect_is_correct_values_match_llm_response(
        self, config: OllamaDetectionConfig, sample_df: pd.DataFrame
    ) -> None:
        with patch("httpx.post", return_value=_make_ollama_response([1, 0, 1])):
            detector = OllamaLLMErrorDetector(config)
            result = detector.detect(sample_df)
        assert list(result["is_correct"]) == [1, 0, 1]

    def test_detect_preserves_row_count(self, config: OllamaDetectionConfig, sample_df: pd.DataFrame) -> None:
        with patch("httpx.post", return_value=_make_ollama_response([1, 0, 1])):
            detector = OllamaLLMErrorDetector(config)
            result = detector.detect(sample_df)
        assert len(result) == len(sample_df)

    def test_detect_does_not_modify_input(self, config: OllamaDetectionConfig, sample_df: pd.DataFrame) -> None:
        original_columns = list(sample_df.columns)
        with patch("httpx.post", return_value=_make_ollama_response([1, 0, 1])):
            detector = OllamaLLMErrorDetector(config)
            detector.detect(sample_df)
        assert list(sample_df.columns) == original_columns

    def test_call_alias_equals_detect(self, config: OllamaDetectionConfig, sample_df: pd.DataFrame) -> None:
        with patch("httpx.post", return_value=_make_ollama_response([1, 0, 1])):
            detector = OllamaLLMErrorDetector(config)
            result_detect = detector.detect(sample_df.copy())
        with patch("httpx.post", return_value=_make_ollama_response([1, 0, 1])):
            result_call = detector(sample_df.copy())
        pd.testing.assert_frame_equal(result_detect, result_call)


class TestOllamaLLMErrorDetectorRuleErrorSkip:
    """OllamaLLMErrorDetector: _is_rule_error=True 行のスキップ"""

    @pytest.fixture
    def df_with_rule_errors(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "verb": ["see", "bad", "keep"],
                "construction": ["v-obj", "v-nsubj", "v-comp[-ing]"],
                "indexed_token": [{1: "see"}, {1: "bad"}, {1: "keep"}],
                "indexed_sentence_token": [{0: "I", 1: "see"}, {0: "I", 1: "bad"}, {0: "We", 1: "keep"}],
                "sentence": ["I see.", "I bad.", "We keep."],
                "_is_rule_error": [False, True, False],
            }
        )

    def test_rule_error_row_is_correct_set_to_zero(
        self, config: OllamaDetectionConfig, df_with_rule_errors: pd.DataFrame
    ) -> None:
        # LLM が [1, 1] を返す（有効行 2 件分）
        with patch("httpx.post", return_value=_make_ollama_response([1, 1])):
            detector = OllamaLLMErrorDetector(config)
            result = detector.detect(df_with_rule_errors)
        assert result.iloc[1]["is_correct"] == 0

    def test_rule_error_row_llm_not_called_for_invalid_rows(
        self, config: OllamaDetectionConfig, df_with_rule_errors: pd.DataFrame
    ) -> None:
        with patch("httpx.post", return_value=_make_ollama_response([1, 0])) as mock_post:
            detector = OllamaLLMErrorDetector(config)
            result = detector.detect(df_with_rule_errors)
        # バッチは有効行 2 件のみ → 1 バッチ呼び出し
        assert mock_post.call_count == 1
        assert list(result["is_correct"]) == [1, 0, 0]

    def test_all_rule_errors_no_llm_call(self, config: OllamaDetectionConfig) -> None:
        df_all_invalid = pd.DataFrame(
            {
                "verb": ["bad1", "bad2"],
                "construction": ["v-nsubj", "v-dobj"],
                "indexed_token": [{1: "bad1"}, {1: "bad2"}],
                "indexed_sentence_token": [{0: "I", 1: "bad1"}, {0: "I", 1: "bad2"}],
                "sentence": ["I bad1.", "I bad2."],
                "_is_rule_error": [True, True],
            }
        )
        with patch("httpx.post") as mock_post:
            detector = OllamaLLMErrorDetector(config)
            result = detector.detect(df_all_invalid)
        mock_post.assert_not_called()
        assert list(result["is_correct"]) == [0, 0]


class TestOllamaLLMErrorDetectorRetryAndFallback:
    """OllamaLLMErrorDetector: リトライと max_retries 超過フォールバック"""

    def test_retry_on_parse_failure_then_success(self, config: OllamaDetectionConfig, sample_df: pd.DataFrame) -> None:
        bad_resp = MagicMock()
        bad_resp.json.return_value = {"message": {"content": "not json"}}
        good_resp = _make_ollama_response([1, 0, 1])

        with patch("httpx.post", side_effect=[bad_resp, good_resp]), patch("time.sleep"):
            detector = OllamaLLMErrorDetector(config)
            result = detector.detect(sample_df)
        assert list(result["is_correct"]) == [1, 0, 1]

    def test_fallback_to_zero_when_max_retries_exceeded(
        self, config: OllamaDetectionConfig, sample_df: pd.DataFrame
    ) -> None:
        # config.max_retries=1 なので試行合計 2 回
        bad_resp = MagicMock()
        bad_resp.json.return_value = {"message": {"content": "invalid"}}

        with patch("httpx.post", return_value=bad_resp), patch("time.sleep"):
            detector = OllamaLLMErrorDetector(config)
            result = detector.detect(sample_df)
        assert list(result["is_correct"]) == [0, 0, 0]

    def test_batch_processing_multiple_batches(self, config: OllamaDetectionConfig) -> None:
        """batch_size=3 で 5 行 → 2 バッチ"""
        df = pd.DataFrame(
            {
                "verb": ["v1", "v2", "v3", "v4", "v5"],
                "construction": ["v-obj"] * 5,
                "indexed_token": [{i: f"w{i}"} for i in range(5)],
                "indexed_sentence_token": [{i: f"s{i}"} for i in range(5)],
                "sentence": [f"Sentence {i}." for i in range(5)],
                "_is_rule_error": [False] * 5,
            }
        )
        resp_batch1 = _make_ollama_response([1, 0, 1])
        resp_batch2 = _make_ollama_response([0, 1])

        with patch("httpx.post", side_effect=[resp_batch1, resp_batch2]):
            detector = OllamaLLMErrorDetector(config)
            result = detector.detect(df)
        assert list(result["is_correct"]) == [1, 0, 1, 0, 1]


class TestOllamaLLMErrorDetectorHttpError:
    """OllamaLLMErrorDetector: HTTP エラー・タイムアウト時のリトライとフォールバック"""

    def test_timeout_retries_then_succeeds(self, config: OllamaDetectionConfig, sample_df: pd.DataFrame) -> None:
        good_resp = _make_ollama_response([1, 0, 1])
        with (
            patch("httpx.post", side_effect=[httpx.ReadTimeout("timeout"), good_resp]),
            patch("time.sleep") as mock_sleep,
        ):
            detector = OllamaLLMErrorDetector(config)
            result = detector.detect(sample_df)
        assert list(result["is_correct"]) == [1, 0, 1]
        mock_sleep.assert_called_once_with(1)  # 2**0 = 1s

    def test_network_error_retries_then_succeeds(self, config: OllamaDetectionConfig, sample_df: pd.DataFrame) -> None:
        good_resp = _make_ollama_response([1, 0, 1])
        with (
            patch("httpx.post", side_effect=[httpx.ConnectError("refused"), good_resp]),
            patch("time.sleep"),
        ):
            detector = OllamaLLMErrorDetector(config)
            result = detector.detect(sample_df)
        assert list(result["is_correct"]) == [1, 0, 1]

    def test_http_status_error_retries_then_succeeds(
        self, config: OllamaDetectionConfig, sample_df: pd.DataFrame
    ) -> None:
        error_resp = MagicMock()
        error_resp.raise_for_status.side_effect = httpx.HTTPStatusError(
            "500", request=MagicMock(), response=MagicMock()
        )
        good_resp = _make_ollama_response([1, 0, 1])
        with (
            patch("httpx.post", side_effect=[error_resp, good_resp]),
            patch("time.sleep"),
        ):
            detector = OllamaLLMErrorDetector(config)
            result = detector.detect(sample_df)
        assert list(result["is_correct"]) == [1, 0, 1]

    def test_timeout_all_retries_exhausted_returns_fallback(
        self, config: OllamaDetectionConfig, sample_df: pd.DataFrame
    ) -> None:
        # config.max_retries=1 → 試行合計 2 回すべてタイムアウト
        with (
            patch("httpx.post", side_effect=httpx.ReadTimeout("timeout")),
            patch("time.sleep"),
        ):
            detector = OllamaLLMErrorDetector(config)
            result = detector.detect(sample_df)
        assert list(result["is_correct"]) == [0, 0, 0]

    def test_invalid_json_response_body_treated_as_parse_failure(
        self, config: OllamaDetectionConfig, sample_df: pd.DataFrame
    ) -> None:
        bad_json_resp = MagicMock()
        bad_json_resp.raise_for_status.return_value = None
        bad_json_resp.json.side_effect = ValueError("invalid json")
        good_resp = _make_ollama_response([1, 0, 1])
        with (
            patch("httpx.post", side_effect=[bad_json_resp, good_resp]),
            patch("time.sleep"),
        ):
            detector = OllamaLLMErrorDetector(config)
            result = detector.detect(sample_df)
        assert list(result["is_correct"]) == [1, 0, 1]


def test_pseudo_llm_error_detector(sample_df, sample_df_w_rule_error) -> None:
    """PseudoLLMErrorDetector は _is_rule_error 列を反転して is_correct に設定する。

    _is_rule_error=True → is_correct=0、_is_rule_error=False → is_correct=1
    """
    detector = PseudoLLMErrorDetector()
    result1 = detector.detect(sample_df)
    result2 = detector.detect(sample_df_w_rule_error)
    assert list(result1["is_correct"]) == [1, 1, 1]
    assert list(result2["is_correct"]) == [1, 1, 0]

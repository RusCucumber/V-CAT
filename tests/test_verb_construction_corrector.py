"""VerbConstructionCorrector のユニットテスト。

_build_indexed_columns / _restore_columns / BasicVerbConstructionCorrector を検証する。
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from vsf_freq_counter.pipeline.verb_construction_correction_modules.llm_error_corrector import (
    LLMErrorCorrector,
    OllamaCorrectionConfig,
    OllamaLLMErrorCorrector,
)
from vsf_freq_counter.pipeline.verb_construction_correction_modules.llm_error_detector import (
    LLMErrorDetector,
    OllamaDetectionConfig,
    OllamaLLMErrorDetector,
)
from vsf_freq_counter.pipeline.verb_construction_correction_modules.rule_based_corrector import (
    OvertaggedElementRemover,
    RuleBasedCorrector,
)
from vsf_freq_counter.pipeline.verb_construction_correction_modules.rule_based_detector import (
    RuleBasedDetector,
    WhitelistRuleBasedDetector,
)
from vsf_freq_counter.pipeline.verb_construction_corrector import (
    BasicVerbConstructionCorrector,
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


class _MockRuleBasedCorrector(RuleBasedCorrector):
    def correct(self, freq_table: pd.DataFrame) -> pd.DataFrame:
        return freq_table.copy()


class _ErrorMarkingLLMErrorDetector(LLMErrorDetector):
    """全行を is_correct=0 にするモック LLM 検出器。"""

    def detect(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["is_correct"] = 0
        return df


class _FixingRuleBasedCorrector(RuleBasedCorrector):
    """is_correct==0 の行をすべて is_fixed=1 にするモック。"""

    def correct(self, freq_table: pd.DataFrame) -> pd.DataFrame:
        df = freq_table.copy()
        df["is_fixed"] = 0
        df.loc[df["is_correct"] == 0, "is_fixed"] = 1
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


def _make_corrector() -> BasicVerbConstructionCorrector:
    return BasicVerbConstructionCorrector(
        rule_based_detector=_MockRuleBasedDetector(),
        rule_based_corrector=_MockRuleBasedCorrector(),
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
# BasicVerbConstructionCorrector のテスト（タスク 4.2）
# --------------------------------------------------------------------------- #


class TestBasicVerbConstructionCorrectorValidation:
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


class TestBasicVerbConstructionCorrectorOutput:
    """出力形式のテスト"""

    def test_correct_df_matches_correct_without_mutating_input(self, tmp_path: Path) -> None:
        original = pd.DataFrame([_sample_row(), _sample_row(verb="talk", txt_file="other.txt")])
        path = tmp_path / "input.csv"
        original.to_csv(path, index=False)
        snapshot = original.copy(deep=True)
        corrector = _make_corrector()

        result = corrector.correct_df(original)
        expected = corrector.correct(path, tmp_path / "out.csv")

        pd.testing.assert_frame_equal(result, expected)
        pd.testing.assert_frame_equal(original, snapshot)

    def test_correct_df_rejects_missing_columns(self) -> None:
        with pytest.raises(ValueError, match="missing required columns"):
            _make_corrector().correct_df(pd.DataFrame({"verb": ["see"]}))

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


class TestBasicVerbConstructionCorrectorProperties:
    """@property アクセサのテスト"""

    def test_rule_based_detector_property(self) -> None:
        rbd = _MockRuleBasedDetector()
        corrector = BasicVerbConstructionCorrector(
            rule_based_detector=rbd,
            rule_based_corrector=_MockRuleBasedCorrector(),
            llm_error_detector=_MockLLMErrorDetector(),
            llm_error_corrector=_MockLLMErrorCorrector(),
        )
        assert corrector.rule_based_detector is rbd

    def test_rule_based_corrector_property(self) -> None:
        rbc = _MockRuleBasedCorrector()
        corrector = BasicVerbConstructionCorrector(
            rule_based_detector=_MockRuleBasedDetector(),
            rule_based_corrector=rbc,
            llm_error_detector=_MockLLMErrorDetector(),
            llm_error_corrector=_MockLLMErrorCorrector(),
        )
        assert corrector.rule_based_corrector is rbc

    def test_llm_error_detector_property(self) -> None:
        led = _MockLLMErrorDetector()
        corrector = BasicVerbConstructionCorrector(
            rule_based_detector=_MockRuleBasedDetector(),
            rule_based_corrector=_MockRuleBasedCorrector(),
            llm_error_detector=led,
            llm_error_corrector=_MockLLMErrorCorrector(),
        )
        assert corrector.llm_error_detector is led

    def test_llm_error_corrector_property(self) -> None:
        lec = _MockLLMErrorCorrector()
        corrector = BasicVerbConstructionCorrector(
            rule_based_detector=_MockRuleBasedDetector(),
            rule_based_corrector=_MockRuleBasedCorrector(),
            llm_error_detector=_MockLLMErrorDetector(),
            llm_error_corrector=lec,
        )
        assert corrector.llm_error_corrector is lec


# --------------------------------------------------------------------------- #
# rule_based_corrector のパイプライン統合テスト
# --------------------------------------------------------------------------- #


class TestBasicVerbConstructionCorrectorRuleBasedCorrection:
    """rule_based_corrector が correct() パイプラインに組み込まれていることを検証する"""

    def test_rule_based_corrector_invoked(self, tmp_path) -> None:
        """rule_based_corrector.correct() がパイプライン内で正確に 1 回呼び出される"""
        call_count: list[int] = [0]

        class _SpyRuleBasedCorrector(RuleBasedCorrector):
            def correct(self, df: pd.DataFrame) -> pd.DataFrame:
                call_count[0] += 1
                return df.copy()

        corrector = BasicVerbConstructionCorrector(
            rule_based_detector=_MockRuleBasedDetector(),
            rule_based_corrector=_SpyRuleBasedCorrector(),
            llm_error_detector=_MockLLMErrorDetector(),
            llm_error_corrector=_MockLLMErrorCorrector(),
        )
        corrector.correct(_write_input_csv(tmp_path), tmp_path / "out.csv")
        assert call_count[0] == 1

    def test_rule_based_corrector_receives_is_correct_and_is_fixed(self, tmp_path) -> None:
        """rule_based_corrector に渡される df に is_correct, is_fixed 列が存在する"""
        received: list[pd.DataFrame] = []

        class _CapturingRuleBasedCorrector(RuleBasedCorrector):
            def correct(self, df: pd.DataFrame) -> pd.DataFrame:
                received.append(df.copy())
                return df.copy()

        corrector = BasicVerbConstructionCorrector(
            rule_based_detector=_MockRuleBasedDetector(),
            rule_based_corrector=_CapturingRuleBasedCorrector(),
            llm_error_detector=_MockLLMErrorDetector(),
            llm_error_corrector=_MockLLMErrorCorrector(),
        )
        corrector.correct(_write_input_csv(tmp_path), tmp_path / "out.csv")
        assert len(received) == 1
        assert "is_correct" in received[0].columns
        assert "is_fixed" in received[0].columns

    def test_is_fixed_from_rule_based_corrector_in_output(self, tmp_path) -> None:
        """rule_based_corrector が設定した is_fixed=1 が出力に反映される"""
        rows = [_sample_row(verb=v) for v in ["run", "talk"]]
        path = _write_input_csv(tmp_path, rows)
        corrector = BasicVerbConstructionCorrector(
            rule_based_detector=_MockRuleBasedDetector(),
            rule_based_corrector=_FixingRuleBasedCorrector(),
            llm_error_detector=_ErrorMarkingLLMErrorDetector(),
            llm_error_corrector=_MockLLMErrorCorrector(),
        )
        result = corrector.correct(path, tmp_path / "out.csv")
        assert list(result["is_fixed"]) == [1, 1]

    def test_rule_based_corrector_no_fix_when_all_correct(self, tmp_path) -> None:
        """全行 is_correct=1 のとき _FixingRuleBasedCorrector は is_fixed=0 のまま"""
        path = _write_input_csv(tmp_path)
        corrector = BasicVerbConstructionCorrector(
            rule_based_detector=_MockRuleBasedDetector(),
            rule_based_corrector=_FixingRuleBasedCorrector(),
            llm_error_detector=_MockLLMErrorDetector(),  # all correct=1
            llm_error_corrector=_MockLLMErrorCorrector(),
        )
        result = corrector.correct(path, tmp_path / "out.csv")
        assert list(result["is_fixed"]) == [0]

    def test_rule_based_corrector_output_passes_through_output_columns(self, tmp_path) -> None:
        """rule_based_corrector の後も出力列は _OUTPUT_COLUMNS に絞られる"""
        path = _write_input_csv(tmp_path)
        corrector = BasicVerbConstructionCorrector(
            rule_based_detector=_MockRuleBasedDetector(),
            rule_based_corrector=_FixingRuleBasedCorrector(),
            llm_error_detector=_ErrorMarkingLLMErrorDetector(),
            llm_error_corrector=_MockLLMErrorCorrector(),
        )
        result = corrector.correct(path, tmp_path / "out.csv")
        assert list(result.columns) == _OUTPUT_COLS


# --------------------------------------------------------------------------- #
# タスク 5.4: E2E パイプラインテスト（実サブコンポーネント + httpx モック）
# --------------------------------------------------------------------------- #

# サンプルデータ: 3 行。row1 はルールエラー、row2 は LLM 検出エラー
_E2E_ROWS = [
    {
        "verb": "see",
        "construction": "v-obj",  # valid, LLM: is_correct=1
        "tokens": "['see', 'him']",
        "token_ids": "[1, 2]",
        "sentence": "I see him.",
        "sentence_tokens": "['I', 'see', 'him']",
        "sentence_token_ids": "[0, 1, 2]",
        "txt_file": "file.txt",
    },
    {
        "verb": "bad",
        "construction": "v-nsubj",  # rule error → is_correct=0 auto
        "tokens": "['bad']",
        "token_ids": "[1]",
        "sentence": "I bad.",
        "sentence_tokens": "['I', 'bad']",
        "sentence_token_ids": "[0, 1]",
        "txt_file": "file.txt",
    },
    {
        "verb": "keep",
        "construction": "v-obj-comp[-ing]",  # valid, LLM: is_correct=0
        "tokens": "['keep', 'them', 'waiting']",
        "token_ids": "[15, 16, 17]",
        "sentence": "We kept them waiting.",
        "sentence_tokens": "['We', 'kept', 'them', 'waiting']",
        "sentence_token_ids": "[14, 15, 16, 17]",
        "txt_file": "file.txt",
    },
]

# 検出バッチ: valid な row0, row2 の 2 行 → row0 correct, row2 incorrect
_E2E_DETECTION_CONTENT = '{"results": [1, 0]}'

# 訂正バッチ: is_correct=0 の row1, row2 が batch row_id 0,1 で渡される
_E2E_CORRECTION_CONTENT = (
    "row_id,construction,indexed_token\n0,v-obj,\"{1: 'bad'}\"\n1,v-comp[-ing],\"{15: 'keep', 17: 'waiting'}\""
)


def _e2e_detection_resp() -> MagicMock:
    m = MagicMock()
    m.json.return_value = {"message": {"content": _E2E_DETECTION_CONTENT}}
    return m


def _e2e_correction_resp() -> MagicMock:
    m = MagicMock()
    m.json.return_value = {"message": {"content": _E2E_CORRECTION_CONTENT}}
    return m


@pytest.fixture
def e2e_detection_prompt(tmp_path: Path) -> Path:
    p = tmp_path / "detection_prompt.md"
    p.write_text("# Detection Prompt", encoding="utf-8")
    return p


@pytest.fixture
def e2e_correction_prompt(tmp_path: Path) -> Path:
    p = tmp_path / "correction_prompt.md"
    p.write_text("# Correction Prompt", encoding="utf-8")
    return p


@pytest.fixture
def e2e_input_csv(tmp_path: Path) -> Path:
    path = tmp_path / "e2e_input.csv"
    pd.DataFrame(_E2E_ROWS).to_csv(path, index=False)
    return path


def _make_e2e_corrector(detection_prompt: Path, correction_prompt: Path) -> BasicVerbConstructionCorrector:
    return BasicVerbConstructionCorrector(
        rule_based_detector=WhitelistRuleBasedDetector(),
        rule_based_corrector=OvertaggedElementRemover(),
        llm_error_detector=OllamaLLMErrorDetector(
            OllamaDetectionConfig(max_retries=0, batch_size=5, system_prompt_path=detection_prompt)
        ),
        llm_error_corrector=OllamaLLMErrorCorrector(
            OllamaCorrectionConfig(max_retries=0, batch_size=5, system_prompt_path=correction_prompt)
        ),
    )


class TestE2EFullPipeline:
    """E2E テスト: 実サブコンポーネント + httpx モックで全パイプラインを検証する"""

    def _run(self, e2e_input_csv: Path, tmp_path: Path, dp: Path, cp: Path) -> pd.DataFrame:
        with patch("httpx.post", side_effect=[_e2e_detection_resp(), _e2e_correction_resp()]):
            return _make_e2e_corrector(dp, cp).correct(e2e_input_csv, tmp_path / "out.csv")

    def test_output_has_10_columns(
        self, e2e_input_csv: Path, tmp_path: Path, e2e_detection_prompt: Path, e2e_correction_prompt: Path
    ) -> None:
        result = self._run(e2e_input_csv, tmp_path, e2e_detection_prompt, e2e_correction_prompt)
        assert len(result.columns) == 10

    def test_output_column_order(
        self, e2e_input_csv: Path, tmp_path: Path, e2e_detection_prompt: Path, e2e_correction_prompt: Path
    ) -> None:
        result = self._run(e2e_input_csv, tmp_path, e2e_detection_prompt, e2e_correction_prompt)
        assert list(result.columns) == _OUTPUT_COLS

    def test_row_count_preserved(
        self, e2e_input_csv: Path, tmp_path: Path, e2e_detection_prompt: Path, e2e_correction_prompt: Path
    ) -> None:
        result = self._run(e2e_input_csv, tmp_path, e2e_detection_prompt, e2e_correction_prompt)
        assert len(result) == 3

    def test_row_order_preserved(
        self, e2e_input_csv: Path, tmp_path: Path, e2e_detection_prompt: Path, e2e_correction_prompt: Path
    ) -> None:
        result = self._run(e2e_input_csv, tmp_path, e2e_detection_prompt, e2e_correction_prompt)
        assert list(result["verb"]) == ["see", "bad", "keep"]

    def test_is_correct_values(
        self, e2e_input_csv: Path, tmp_path: Path, e2e_detection_prompt: Path, e2e_correction_prompt: Path
    ) -> None:
        # row0: LLM correct=1, row1: rule error=0, row2: LLM incorrect=0
        result = self._run(e2e_input_csv, tmp_path, e2e_detection_prompt, e2e_correction_prompt)
        assert list(result["is_correct"]) == [1, 0, 0]

    def test_is_fixed_values(
        self, e2e_input_csv: Path, tmp_path: Path, e2e_detection_prompt: Path, e2e_correction_prompt: Path
    ) -> None:
        # OvertaggedElementRemover は is_fixed をリセットしてから自身の修正分だけ 1 にする。
        # LLM 修正後の construction (v-obj, v-comp[-ing]) はどちらも verb arg が 1 つのみで
        # overtag 削減の対象外なので、全行 is_fixed=0 となる。
        result = self._run(e2e_input_csv, tmp_path, e2e_detection_prompt, e2e_correction_prompt)
        assert list(result["is_fixed"]) == [0, 0, 0]

    def test_internal_columns_not_in_output(
        self, e2e_input_csv: Path, tmp_path: Path, e2e_detection_prompt: Path, e2e_correction_prompt: Path
    ) -> None:
        result = self._run(e2e_input_csv, tmp_path, e2e_detection_prompt, e2e_correction_prompt)
        assert "indexed_token" not in result.columns
        assert "indexed_sentence_token" not in result.columns
        assert "_is_rule_error" not in result.columns

    def test_output_csv_saved(
        self, e2e_input_csv: Path, tmp_path: Path, e2e_detection_prompt: Path, e2e_correction_prompt: Path
    ) -> None:
        out = tmp_path / "out.csv"
        with patch("httpx.post", side_effect=[_e2e_detection_resp(), _e2e_correction_resp()]):
            _make_e2e_corrector(e2e_detection_prompt, e2e_correction_prompt).correct(e2e_input_csv, out)
        assert out.exists()
        saved = pd.read_csv(out)
        assert list(saved.columns) == _OUTPUT_COLS

    def test_corrected_construction_updated(
        self, e2e_input_csv: Path, tmp_path: Path, e2e_detection_prompt: Path, e2e_correction_prompt: Path
    ) -> None:
        result = self._run(e2e_input_csv, tmp_path, e2e_detection_prompt, e2e_correction_prompt)
        assert result.iloc[1]["construction"] == "v-obj"  # row1 corrected
        assert result.iloc[2]["construction"] == "v-comp[-ing]"  # row2 corrected

    def test_tokens_restored_from_indexed_token(
        self, e2e_input_csv: Path, tmp_path: Path, e2e_detection_prompt: Path, e2e_correction_prompt: Path
    ) -> None:
        result = self._run(e2e_input_csv, tmp_path, e2e_detection_prompt, e2e_correction_prompt)
        # row1: indexed_token was updated to {1: 'bad'} → tokens=['bad'], token_ids=[1]
        # _restore_columns stores lists directly (not stringified)
        assert result.iloc[1]["tokens"] == ["bad"]
        assert result.iloc[1]["token_ids"] == [1]

    def test_value_error_on_missing_column(
        self, tmp_path: Path, e2e_detection_prompt: Path, e2e_correction_prompt: Path
    ) -> None:
        path = tmp_path / "bad_input.csv"
        pd.DataFrame([{"verb": "see", "construction": "v-obj"}]).to_csv(path, index=False)
        with pytest.raises(ValueError):
            _make_e2e_corrector(e2e_detection_prompt, e2e_correction_prompt).correct(path, tmp_path / "out.csv")

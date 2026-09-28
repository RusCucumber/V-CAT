"""OblFilterCorrector のユニットテスト"""

from __future__ import annotations

from abc import ABCMeta

import pandas as pd
import pytest

from vsf_freq_counter.pipeline.verb_construction_correction_modules.llm_error_corrector import LLMErrorCorrector
from vsf_freq_counter.pipeline.verb_construction_correction_modules.obl_filter_corrector import OblFilterCorrector

# ---------------------------------------------------------------------------
# テスト用の具象サブクラス
# ---------------------------------------------------------------------------


class RejectingOblFilterCorrector(OblFilterCorrector):
    """指定した (verb, preposition) の組を除去する具象サブクラス。"""

    def __init__(self, rejected: set[tuple[str, str]]) -> None:
        self._rejected = rejected

    def _keeps(self, verb: str, preposition: str) -> bool:
        return (verb, preposition) not in self._rejected


class RecordingOblFilterCorrector(OblFilterCorrector):
    """_keeps() に渡された (verb, preposition) を記録する具象サブクラス。常に保持する。"""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def _keeps(self, verb: str, preposition: str) -> bool:
        self.calls.append((verb, preposition))
        return True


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


class TestOblFilterCorrectorContract:
    def test_uses_abcmeta(self) -> None:
        assert isinstance(OblFilterCorrector, ABCMeta)

    def test_cannot_instantiate_directly(self) -> None:
        with pytest.raises(TypeError):
            OblFilterCorrector()  # type: ignore[abstract]

    def test_keeps_is_abstract(self) -> None:
        assert "_keeps" in OblFilterCorrector.__abstractmethods__

    def test_is_subclass_of_llm_error_corrector(self) -> None:
        assert issubclass(OblFilterCorrector, LLMErrorCorrector)

    def test_concrete_subclass_can_instantiate(self) -> None:
        assert RejectingOblFilterCorrector(rejected=set()) is not None

    def test_call_alias_equals_correct(self) -> None:
        df = _make_df(
            verbs=["talk"],
            constructions=["v-obl[to]"],
            indexed_tokens=[{1: "talk", 2: "to"}],
            is_correct=[0],
        )
        corrector = RejectingOblFilterCorrector(rejected={("talk", "to")})
        pd.testing.assert_frame_equal(corrector.correct(df.copy()), corrector(df.copy()))


# ---------------------------------------------------------------------------
# 除去の正常ケース
# ---------------------------------------------------------------------------


class TestOblFilterCorrectorRemoval:
    def test_rejected_obl_element_removed_from_construction(self) -> None:
        df = _make_df(
            verbs=["talk"],
            constructions=["v-obl[to]"],
            indexed_tokens=[{1: "talk", 2: "to"}],
            is_correct=[0],
        )
        result = RejectingOblFilterCorrector(rejected={("talk", "to")}).correct(df)
        assert result.iloc[0]["construction"] == "v"

    def test_rejected_obl_token_removed_from_indexed_token(self) -> None:
        df = _make_df(
            verbs=["talk"],
            constructions=["v-obl[to]"],
            indexed_tokens=[{1: "talk", 2: "to"}],
            is_correct=[0],
        )
        result = RejectingOblFilterCorrector(rejected={("talk", "to")}).correct(df)
        assert result.iloc[0]["indexed_token"] == {1: "talk"}

    def test_rejected_row_is_fixed_1(self) -> None:
        df = _make_df(
            verbs=["talk"],
            constructions=["v-obl[to]"],
            indexed_tokens=[{1: "talk", 2: "to"}],
            is_correct=[0],
        )
        result = RejectingOblFilterCorrector(rejected={("talk", "to")}).correct(df)
        assert result.iloc[0]["is_fixed"] == 1

    def test_kept_obl_construction_unchanged(self) -> None:
        df = _make_df(
            verbs=["talk"],
            constructions=["v-obl[to]"],
            indexed_tokens=[{1: "talk", 2: "to"}],
            is_correct=[0],
        )
        result = RejectingOblFilterCorrector(rejected=set()).correct(df)
        assert result.iloc[0]["construction"] == "v-obl[to]"
        assert result.iloc[0]["indexed_token"] == {1: "talk", 2: "to"}
        assert result.iloc[0]["is_fixed"] == 0


class TestOblFilterCorrectorMultipleObls:
    def test_only_rejected_obl_removed_others_kept(self) -> None:
        """v-obl[to]-obl[for] のうち to だけ除去され、for は保持される。"""
        df = _make_df(
            verbs=["go"],
            constructions=["v-obl[to]-obl[for]"],
            indexed_tokens=[{1: "go", 2: "to", 3: "for"}],
            is_correct=[0],
        )
        result = RejectingOblFilterCorrector(rejected={("go", "to")}).correct(df)
        assert result.iloc[0]["construction"] == "v-obl[for]"
        assert result.iloc[0]["indexed_token"] == {1: "go", 3: "for"}
        assert result.iloc[0]["is_fixed"] == 1

    def test_element_order_preserved(self) -> None:
        """複数 obl のうち中間の要素だけ除去されても残りの順序は保持される。"""
        df = _make_df(
            verbs=["put"],
            constructions=["v-obj-obl[in]-obl[on]-obl[at]"],
            indexed_tokens=[{1: "put", 2: "it", 3: "in", 4: "on", 5: "at"}],
            is_correct=[0],
        )
        result = RejectingOblFilterCorrector(rejected={("put", "on")}).correct(df)
        assert result.iloc[0]["construction"] == "v-obj-obl[in]-obl[at]"
        assert result.iloc[0]["indexed_token"] == {1: "put", 2: "it", 3: "in", 5: "at"}


class TestOblFilterCorrectorSkip:
    def test_is_correct_1_row_untouched(self) -> None:
        df = _make_df(
            verbs=["talk"],
            constructions=["v-obl[to]"],
            indexed_tokens=[{1: "talk", 2: "to"}],
            is_correct=[1],
        )
        result = RejectingOblFilterCorrector(rejected={("talk", "to")}).correct(df)
        assert result.iloc[0]["construction"] == "v-obl[to]"
        assert result.iloc[0]["indexed_token"] == {1: "talk", 2: "to"}
        assert result.iloc[0]["is_fixed"] == 0

    def test_all_correct_no_keeps_calls(self) -> None:
        df = _make_df(
            verbs=["talk"],
            constructions=["v-obl[to]"],
            indexed_tokens=[{1: "talk", 2: "to"}],
            is_correct=[1],
        )
        recorder = RecordingOblFilterCorrector()
        recorder.correct(df)
        assert recorder.calls == []


class TestOblFilterCorrectorNonOblElements:
    def test_uppercase_preposition_not_passed_to_keeps(self) -> None:
        """obl[WITH]（大文字）は _keeps に渡されず常に保持される。"""
        df = _make_df(
            verbs=["go"],
            constructions=["v-obl[WITH]"],
            indexed_tokens=[{1: "go", 2: "with"}],
            is_correct=[0],
        )
        recorder = RecordingOblFilterCorrector()
        result = recorder.correct(df)
        assert recorder.calls == []
        assert result.iloc[0]["construction"] == "v-obl[WITH]"
        assert result.iloc[0]["is_fixed"] == 0

    def test_non_obl_elements_not_passed_to_keeps(self) -> None:
        """v, obj, comp[...] は _keeps に渡されない。"""
        df = _make_df(
            verbs=["put"],
            constructions=["v-obj-comp[bare-inf]"],
            indexed_tokens=[{1: "put", 2: "it", 3: "there"}],
            is_correct=[0],
        )
        recorder = RecordingOblFilterCorrector()
        result = recorder.correct(df)
        assert recorder.calls == []
        assert result.iloc[0]["construction"] == "v-obj-comp[bare-inf]"

    def test_lowercase_obl_passed_to_keeps(self) -> None:
        """小文字前置詞の obl[prep] のみ _keeps に渡される。"""
        df = _make_df(
            verbs=["go"],
            constructions=["v-obj-obl[to]-obl[WITH]-comp[that]"],
            indexed_tokens=[{1: "go", 2: "it", 3: "to", 4: "with", 5: "that"}],
            is_correct=[0],
        )
        recorder = RecordingOblFilterCorrector()
        recorder.correct(df)
        assert recorder.calls == [("go", "to")]


# ---------------------------------------------------------------------------
# is_fixed テスト
# ---------------------------------------------------------------------------


class TestOblFilterCorrectorIsFixed:
    def test_no_change_row_is_fixed_0(self) -> None:
        df = _make_df(
            verbs=["go"],
            constructions=["v-obj"],
            indexed_tokens=[{1: "go", 2: "it"}],
            is_correct=[0],
        )
        result = RejectingOblFilterCorrector(rejected={("go", "to")}).correct(df)
        assert result.iloc[0]["is_fixed"] == 0

    def test_changed_row_is_fixed_1(self) -> None:
        df = _make_df(
            verbs=["go"],
            constructions=["v-obl[to]"],
            indexed_tokens=[{1: "go", 2: "to"}],
            is_correct=[0],
        )
        result = RejectingOblFilterCorrector(rejected={("go", "to")}).correct(df)
        assert result.iloc[0]["is_fixed"] == 1

    def test_is_fixed_column_added(self) -> None:
        df = _make_df(
            verbs=["go"],
            constructions=["v-obj"],
            indexed_tokens=[{1: "go", 2: "it"}],
            is_correct=[0],
        )
        result = RejectingOblFilterCorrector(rejected=set()).correct(df)
        assert "is_fixed" in result.columns


# ---------------------------------------------------------------------------
# 行数・順序・index 保持 / 非破壊テスト
# ---------------------------------------------------------------------------


class TestOblFilterCorrectorRowIntegrity:
    def test_row_count_preserved(self) -> None:
        df = _make_df(
            verbs=["go", "talk", "see"],
            constructions=["v-obl[to]", "v-obl[with]", "v-obj"],
            indexed_tokens=[{1: "go", 2: "to"}, {1: "talk", 2: "with"}, {1: "see", 2: "him"}],
            is_correct=[0, 0, 1],
            index=[10, 20, 30],
        )
        result = RejectingOblFilterCorrector(rejected={("go", "to")}).correct(df)
        assert len(result) == len(df)

    def test_row_order_and_index_preserved(self) -> None:
        df = _make_df(
            verbs=["go", "talk", "see"],
            constructions=["v-obl[to]", "v-obl[with]", "v-obj"],
            indexed_tokens=[{1: "go", 2: "to"}, {1: "talk", 2: "with"}, {1: "see", 2: "him"}],
            is_correct=[0, 0, 1],
            index=[10, 20, 30],
        )
        result = RejectingOblFilterCorrector(rejected={("go", "to")}).correct(df)
        assert list(result.index) == [10, 20, 30]

    def test_non_default_index_used_for_targeted_update(self) -> None:
        df = _make_df(
            verbs=["go", "talk"],
            constructions=["v-obl[to]", "v-obl[with]"],
            indexed_tokens=[{1: "go", 2: "to"}, {1: "talk", 2: "with"}],
            is_correct=[0, 0],
            index=[100, 200],
        )
        result = RejectingOblFilterCorrector(rejected={("go", "to")}).correct(df)
        assert result.loc[100, "construction"] == "v"
        assert result.loc[200, "construction"] == "v-obl[with]"

    def test_input_df_not_mutated(self) -> None:
        df = _make_df(
            verbs=["go"],
            constructions=["v-obl[to]"],
            indexed_tokens=[{1: "go", 2: "to"}],
            is_correct=[0],
        )
        original_construction = df["construction"].tolist()
        original_indexed_token = [dict(d) for d in df["indexed_token"]]
        RejectingOblFilterCorrector(rejected={("go", "to")}).correct(df)
        assert df["construction"].tolist() == original_construction
        assert [dict(d) for d in df["indexed_token"]] == original_indexed_token
        assert "is_fixed" not in df.columns


# ---------------------------------------------------------------------------
# 入力バリデーション
# ---------------------------------------------------------------------------


class TestOblFilterCorrectorValidation:
    def test_raises_on_missing_verb_column(self) -> None:
        df = pd.DataFrame({"construction": ["v"], "indexed_token": [{1: "go"}], "is_correct": [0]})
        with pytest.raises(ValueError, match="verb"):
            RejectingOblFilterCorrector(rejected=set()).correct(df)

    def test_raises_on_missing_construction_column(self) -> None:
        df = pd.DataFrame({"verb": ["go"], "indexed_token": [{1: "go"}], "is_correct": [0]})
        with pytest.raises(ValueError, match="construction"):
            RejectingOblFilterCorrector(rejected=set()).correct(df)

    def test_raises_on_missing_indexed_token_column(self) -> None:
        df = pd.DataFrame({"verb": ["go"], "construction": ["v"], "is_correct": [0]})
        with pytest.raises(ValueError, match="indexed_token"):
            RejectingOblFilterCorrector(rejected=set()).correct(df)

    def test_raises_on_missing_is_correct_column(self) -> None:
        df = pd.DataFrame({"verb": ["go"], "construction": ["v"], "indexed_token": [{1: "go"}]})
        with pytest.raises(ValueError, match="is_correct"):
            RejectingOblFilterCorrector(rejected=set()).correct(df)

    def test_raises_when_all_required_columns_missing(self) -> None:
        df = pd.DataFrame({"other": [1]})
        with pytest.raises(ValueError):
            RejectingOblFilterCorrector(rejected=set()).correct(df)

    def test_error_message_lists_missing_columns(self) -> None:
        df = pd.DataFrame({"verb": ["go"]})
        with pytest.raises(ValueError) as excinfo:
            RejectingOblFilterCorrector(rejected=set()).correct(df)
        message = str(excinfo.value)
        assert "construction" in message
        assert "indexed_token" in message
        assert "is_correct" in message

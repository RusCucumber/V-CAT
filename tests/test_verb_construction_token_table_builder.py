from abc import ABCMeta
from unittest.mock import MagicMock, PropertyMock

import pandas as pd
import pytest

from vsf_freq_counter.pipeline.verb_construction_token_table_builder import (
    BasicVerbConstructionTokenTableBuilder,
    VerbConstructionTokenTableBuilder,
)

# ─── Task 1: 抽象クラス VerbConstructionTokenTableBuilder ───────────────────────

class TestVerbConstructionTokenTableBuilderAbstract:
    def test_is_abstract_class(self):
        assert isinstance(VerbConstructionTokenTableBuilder, ABCMeta)

    def test_cannot_instantiate_directly(self):
        with pytest.raises(TypeError):
            VerbConstructionTokenTableBuilder()  # type: ignore

    def test_concrete_subclass_can_be_instantiated(self):
        builder = BasicVerbConstructionTokenTableBuilder()
        assert isinstance(builder, VerbConstructionTokenTableBuilder)

    def test_call_is_alias_for_build_method(self):
        builder = BasicVerbConstructionTokenTableBuilder()
        assert builder.__call__ is not None

        verb_mock = MagicMock()
        verb_mock.lemma_ = "run"
        sent_mock = MagicMock()
        sent_mock.text = "He runs fast."
        type(verb_mock).sent = PropertyMock(return_value=sent_mock)

        token_mock = MagicMock()
        token_mock.lemma_ = "run"
        token_mock.text = "runs"
        token_mock.i = 1

        # __call__ と build_verb_construction_token_table が同じ結果を返す
        result_call = builder([verb_mock], ["v"], [[token_mock]])
        result_build = builder.build_verb_construction_token_table([verb_mock], ["v"], [[token_mock]])

        pd.testing.assert_frame_equal(result_call, result_build)


# ─── Task 4.1: 正常系テスト ──────────────────────────────────────────────────────

def _make_token_mock(
    lemma: str,
    text: str,
    idx: int,
    sent_text: str,
    sent_tokens: list[tuple[str, int]] | None = None,
) -> MagicMock:
    """spaCy Token のモックを生成する。"""
    mock = MagicMock()
    mock.lemma_ = lemma
    mock.text = text
    mock.i = idx
    sent_mock = MagicMock()
    sent_mock.text = sent_text
    if sent_tokens is not None:
        token_mocks = []
        for t_text, t_idx in sent_tokens:
            t_mock = MagicMock()
            t_mock.text = t_text
            t_mock.i = t_idx
            token_mocks.append(t_mock)
        sent_mock.__iter__ = MagicMock(side_effect=lambda: iter(token_mocks))
    type(mock).sent = PropertyMock(return_value=sent_mock)
    return mock


class TestBasicVerbConstructionTokenTableBuilderNormal:
    @pytest.fixture
    def builder(self):
        return BasicVerbConstructionTokenTableBuilder()

    @pytest.fixture
    def verb_token(self):
        return _make_token_mock("have", "has", 1, "She has a book.")

    @pytest.fixture
    def obj_token(self):
        mock = MagicMock()
        mock.lemma_ = "book"
        mock.text = "book"
        mock.i = 3
        return mock

    def test_returns_dataframe_with_7_columns(self, builder, verb_token, obj_token):
        df = builder.build_verb_construction_token_table(
            [verb_token],
            ["v-obj"],
            [[verb_token, obj_token]],
        )
        assert list(df.columns) == [
            "verb",
            "construction",
            "tokens",
            "token_ids",
            "sentence",
            "sentence_tokens",
            "sentence_token_ids",
        ]

    def test_verb_column_contains_lemma(self, builder, verb_token, obj_token):
        df = builder.build_verb_construction_token_table(
            [verb_token],
            ["v-obj"],
            [[verb_token, obj_token]],
        )
        assert df.iloc[0]["verb"] == "have"

    def test_construction_column(self, builder, verb_token, obj_token):
        df = builder.build_verb_construction_token_table(
            [verb_token],
            ["v-obj"],
            [[verb_token, obj_token]],
        )
        assert df.iloc[0]["construction"] == "v-obj"

    def test_tokens_column_uses_lemma_for_verb_and_text_for_others(self, builder, verb_token, obj_token):
        df = builder.build_verb_construction_token_table(
            [verb_token],
            ["v-obj"],
            [[verb_token, obj_token]],
        )
        # verb_token は lemma_ ("have"), obj_token は text ("book")
        expected = str(["have", "book"])
        assert df.iloc[0]["tokens"] == expected

    def test_token_ids_column_contains_str_list_of_ints(self, builder, verb_token, obj_token):
        df = builder.build_verb_construction_token_table(
            [verb_token],
            ["v-obj"],
            [[verb_token, obj_token]],
        )
        expected = str([1, 3])
        assert df.iloc[0]["token_ids"] == expected

    def test_sentence_column_contains_sent_text(self, builder, verb_token, obj_token):
        df = builder.build_verb_construction_token_table(
            [verb_token],
            ["v-obj"],
            [[verb_token, obj_token]],
        )
        assert df.iloc[0]["sentence"] == "She has a book."

    def test_none_row_is_excluded(self, builder, verb_token, obj_token):
        verb2 = _make_token_mock("go", "went", 0, "He went home.")
        obj2 = MagicMock()
        obj2.text = "home"
        obj2.i = 2

        df = builder.build_verb_construction_token_table(
            [verb_token, verb2],
            ["v-obj", None],
            [[verb_token, obj_token], None],
        )
        assert len(df) == 1
        assert df.iloc[0]["verb"] == "have"

    def test_all_none_returns_empty_dataframe_with_7_columns(self, builder, verb_token):
        df = builder.build_verb_construction_token_table(
            [verb_token],
            [None],
            [None],
        )
        assert len(df) == 0
        assert list(df.columns) == [
            "verb", "construction", "tokens", "token_ids", "sentence", "sentence_tokens", "sentence_token_ids"
        ]

    def test_multiple_rows_returned_correctly(self, builder):
        v1 = _make_token_mock("eat", "ate", 0, "He ate an apple.")
        v2 = _make_token_mock("drink", "drank", 0, "She drank water.")
        obj1 = MagicMock()
        obj1.text = "apple"
        obj1.i = 2
        obj2 = MagicMock()
        obj2.text = "water"
        obj2.i = 1

        df = builder.build_verb_construction_token_table(
            [v1, v2],
            ["v-obj", "v-obj"],
            [[v1, obj1], [v2, obj2]],
        )
        assert len(df) == 2
        assert df.iloc[0]["verb"] == "eat"
        assert df.iloc[1]["verb"] == "drink"


# ─── Task 4.2: 異常系・境界値テスト ─────────────────────────────────────────────

class TestBasicVerbConstructionTokenTableBuilderEdgeCases:
    @pytest.fixture
    def builder(self):
        return BasicVerbConstructionTokenTableBuilder()

    def test_raises_value_error_when_verb_list_and_vsf_string_differ_in_length(self, builder):
        verb = _make_token_mock("run", "runs", 0, "He runs.")
        with pytest.raises(ValueError):
            builder.build_verb_construction_token_table(
                [verb, verb],
                ["v"],
                [None, None],
            )

    def test_raises_value_error_when_verb_list_and_vsf_token_list_differ_in_length(self, builder):
        verb = _make_token_mock("run", "runs", 0, "He runs.")
        with pytest.raises(ValueError):
            builder.build_verb_construction_token_table(
                [verb],
                ["v", "v"],
                [None, None],
            )

    def test_empty_inputs_return_empty_dataframe_with_7_columns(self, builder):
        df = builder.build_verb_construction_token_table([], [], [])
        assert len(df) == 0
        assert list(df.columns) == [
            "verb", "construction", "tokens", "token_ids", "sentence", "sentence_tokens", "sentence_token_ids"
        ]

    def test_raises_value_error_when_vsf_string_and_vsf_token_list_not_none_synchronized(self, builder):
        verb = _make_token_mock("run", "runs", 0, "He runs.")
        token = MagicMock()
        with pytest.raises(ValueError):
            builder.build_verb_construction_token_table(
                [verb],
                [None],
                [[token]],
            )

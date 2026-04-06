import pandas as pd
import pytest

from src.notebook import build_concordance_html, highlight_sentence


class TestHighlightSentenceNormal:
    def test_single_token_highlight(self):
        result = highlight_sentence(
            sentence_tokens="['The', 'cat', 'sat']",
            token_ids="[1]",
            sentence_token_ids="[0, 1, 2]",
        )
        assert result == "The <mark>cat</mark> sat"

    def test_multiple_token_highlight(self):
        result = highlight_sentence(
            sentence_tokens="['He', 'is', 'running', 'fast']",
            token_ids="[1, 2]",
            sentence_token_ids="[0, 1, 2, 3]",
        )
        assert result == "He <mark>is</mark> <mark>running</mark> fast"

    def test_all_tokens_highlighted(self):
        result = highlight_sentence(
            sentence_tokens="['go', 'home']",
            token_ids="[10, 11]",
            sentence_token_ids="[10, 11]",
        )
        assert result == "<mark>go</mark> <mark>home</mark>"

    def test_no_tokens_highlighted(self):
        result = highlight_sentence(
            sentence_tokens="['hello', 'world']",
            token_ids="[]",
            sentence_token_ids="[0, 1]",
        )
        assert result == "hello world"


class TestHighlightSentenceXSS:
    def test_html_special_chars_escaped(self):
        result = highlight_sentence(
            sentence_tokens="['<script>', 'alert', '&', '>']",
            token_ids="[1]",
            sentence_token_ids="[0, 1, 2, 3]",
        )
        assert "<script>" not in result
        assert "&lt;script&gt;" in result
        assert "<mark>alert</mark>" in result
        assert "&amp;" in result
        assert "&gt;" in result

    def test_highlighted_token_with_html_chars_escaped(self):
        result = highlight_sentence(
            sentence_tokens="['<b>', 'test']",
            token_ids="[5]",
            sentence_token_ids="[5, 6]",
        )
        assert result == "<mark>&lt;b&gt;</mark> test"


class TestHighlightSentenceEdgeCases:
    def test_token_ids_not_subset_of_sentence_token_ids(self):
        # token_ids に sentence_token_ids に存在しない ID が含まれる場合、
        # 対応トークンが存在しないため単純に無視される
        result = highlight_sentence(
            sentence_tokens="['hello', 'world']",
            token_ids="[99]",
            sentence_token_ids="[0, 1]",
        )
        assert result == "hello world"


class TestHighlightSentenceParseError:
    def test_invalid_sentence_tokens_raises_value_error(self):
        with pytest.raises(ValueError):
            highlight_sentence(
                sentence_tokens="not a list",
                token_ids="[0]",
                sentence_token_ids="[0]",
            )

    def test_invalid_token_ids_raises_value_error(self):
        with pytest.raises(ValueError):
            highlight_sentence(
                sentence_tokens="['hello']",
                token_ids="invalid",
                sentence_token_ids="[0]",
            )

    def test_invalid_sentence_token_ids_raises_value_error(self):
        with pytest.raises(ValueError):
            highlight_sentence(
                sentence_tokens="['hello']",
                token_ids="[0]",
                sentence_token_ids="not valid",
            )


def _make_token_table(rows: list[dict]) -> pd.DataFrame:
    columns = ["verb", "construction", "tokens", "token_ids", "sentence", "sentence_tokens", "sentence_token_ids"]
    return pd.DataFrame(rows, columns=columns)


class TestBuildConcordanceHtml:
    def test_matching_rows_returns_highlighted_html(self):
        tt = _make_token_table(
            [
                {
                    "verb": "go",
                    "construction": "VERB ADP",
                    "tokens": "['go', 'home']",
                    "token_ids": "[1, 2]",
                    "sentence": "He goes home",
                    "sentence_tokens": "['He', 'goes', 'home']",
                    "sentence_token_ids": "[0, 1, 2]",
                }
            ]
        )
        result = build_concordance_html(tt, "go_verb adp")
        assert "<mark>" in result
        assert "He" in result

    def test_no_matching_rows_returns_not_found(self):
        tt = _make_token_table(
            [
                {
                    "verb": "run",
                    "construction": "VERB ADV",
                    "tokens": "['run', 'fast']",
                    "token_ids": "[0, 1]",
                    "sentence": "He runs fast",
                    "sentence_tokens": "['He', 'runs', 'fast']",
                    "sentence_token_ids": "[0, 1, 2]",
                }
            ]
        )
        result = build_concordance_html(tt, "go_verb adp")
        assert "No example sentences found." in result

    def test_invalid_row_data_is_skipped(self):
        tt = _make_token_table(
            [
                {
                    "verb": "go",
                    "construction": "VERB ADP",
                    "tokens": "['go', 'home']",
                    "token_ids": "invalid",
                    "sentence": "He goes home",
                    "sentence_tokens": "['He', 'goes', 'home']",
                    "sentence_token_ids": "[0, 1, 2]",
                },
                {
                    "verb": "go",
                    "construction": "VERB ADP",
                    "tokens": "['go', 'there']",
                    "token_ids": "[1, 2]",
                    "sentence": "She goes there",
                    "sentence_tokens": "['She', 'goes', 'there']",
                    "sentence_token_ids": "[0, 1, 2]",
                },
            ]
        )
        result = build_concordance_html(tt, "go_verb adp")
        # 最初の行はスキップ、2行目は表示
        assert "She" in result
        assert "<mark>" in result

    def test_all_rows_parse_error_returns_not_found(self):
        tt = _make_token_table(
            [
                {
                    "verb": "go",
                    "construction": "VERB ADP",
                    "tokens": "['go']",
                    "token_ids": "not_valid",
                    "sentence": "He goes",
                    "sentence_tokens": "['He', 'goes']",
                    "sentence_token_ids": "[0, 1]",
                }
            ]
        )
        result = build_concordance_html(tt, "go_verb adp")
        assert "No example sentences found." in result

    def test_verb_construction_match_is_case_insensitive(self):
        tt = _make_token_table(
            [
                {
                    "verb": "Go",
                    "construction": "VERB ADP",
                    "tokens": "['Go', 'home']",
                    "token_ids": "[0]",
                    "sentence": "Go home",
                    "sentence_tokens": "['Go', 'home']",
                    "sentence_token_ids": "[0, 1]",
                }
            ]
        )
        result = build_concordance_html(tt, "go_verb adp")
        assert "<mark>" in result

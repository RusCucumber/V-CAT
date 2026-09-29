"""GroundTruthAligner のユニットテスト"""

from __future__ import annotations

import pandas as pd
import pytest

from vsf_freq_counter.evaluation.ground_truth_aligner import ALIGN_KEY_COLUMNS, AlignmentError, align

# ---------------------------------------------------------------------------
# テスト用フィクスチャ
# ---------------------------------------------------------------------------


def _sample_row(verb: str, construction: str, tokens: str, token_ids: str, sentence: str, txt_file: str) -> dict:
    return {
        "verb": verb,
        "construction": construction,
        "tokens": tokens,
        "token_ids": token_ids,
        "sentence": sentence,
        "txt_file": txt_file,
    }


def _make_input_sample() -> pd.DataFrame:
    """3行の input_sample。行番号（0, 1, 2）がそのまま GT の _row_idx に対応する。"""
    return pd.DataFrame(
        [
            _sample_row("accuse", "v", "['accuse']", "[528]", "Jenny accused .", "text_fic.txt"),
            _sample_row(
                "suppose",
                "v-comp[to-inf]",
                "['suppose', 'begin']",
                "[2364, 2366]",
                "supposed to begin .",
                "text_blog.txt",
            ),
            _sample_row(
                "replace",
                "v-obj-obl[w]",
                "['replace', 'toilet']",
                "[45247, 45249]",
                "replace the toilet w/a .",
                "text_web.txt",
            ),
        ]
    )


def _make_ground_truth() -> pd.DataFrame:
    """input_sample と同じ行数・行番号で GT construction を持つ manual_annotation 相当。"""
    return pd.DataFrame(
        {
            "_row_idx": [0, 1, 2],
            "construction": ["v", "v-comp[to-inf]", "v-obj-obl[w]"],
        }
    )


def _make_split_input(index: list[int] | None = None) -> pd.DataFrame:
    """input_sample の行3, 0 の順（非連番）に対応する split_input。"""
    df = pd.DataFrame(
        [
            _sample_row(
                "replace",
                "v-obj-obl[w]",
                "['replace', 'toilet']",
                "[45247, 45249]",
                "replace the toilet w/a .",
                "text_web.txt",
            ),
            _sample_row("accuse", "v", "['accuse']", "[528]", "Jenny accused .", "text_fic.txt"),
        ]
    )
    if index is not None:
        df.index = pd.Index(index)
    return df


# ---------------------------------------------------------------------------
# 正常系
# ---------------------------------------------------------------------------


class TestAlignNormalCase:
    def test_align_key_columns_constant(self) -> None:
        assert ALIGN_KEY_COLUMNS == ("verb", "construction", "tokens", "token_ids", "sentence", "txt_file")

    def test_row_idx_matches_input_sample_position(self) -> None:
        split_input = _make_split_input()
        result = align(split_input, _make_input_sample(), _make_ground_truth())
        assert result["_row_idx"].tolist() == [2, 0]

    def test_gt_construction_matches_ground_truth(self) -> None:
        split_input = _make_split_input()
        result = align(split_input, _make_input_sample(), _make_ground_truth())
        assert result["gt_construction"].tolist() == ["v-obj-obl[w]", "v"]

    def test_order_preserved(self) -> None:
        split_input = _make_split_input()
        result = align(split_input, _make_input_sample(), _make_ground_truth())
        assert result["verb"].tolist() == ["replace", "accuse"]

    def test_non_sequential_index_preserved(self) -> None:
        split_input = _make_split_input(index=[7, 3])
        result = align(split_input, _make_input_sample(), _make_ground_truth())
        assert result.index.tolist() == [7, 3]

    def test_original_values_unchanged(self) -> None:
        split_input = _make_split_input()
        result = align(split_input, _make_input_sample(), _make_ground_truth())
        for column in split_input.columns:
            assert result[column].tolist() == split_input[column].tolist()

    def test_row_idx_dtype_is_int(self) -> None:
        split_input = _make_split_input()
        result = align(split_input, _make_input_sample(), _make_ground_truth())
        assert pd.api.types.is_integer_dtype(result["_row_idx"])

    def test_added_columns_present(self) -> None:
        split_input = _make_split_input()
        result = align(split_input, _make_input_sample(), _make_ground_truth())
        assert "_row_idx" in result.columns
        assert "gt_construction" in result.columns

    def test_nan_values_do_not_break_matching(self) -> None:
        """construction 列に NaN を含む行同士も一致すれば正しく対応付けられる。"""
        input_sample = pd.DataFrame([_sample_row("go", None, "['go']", "[10]", "They go .", "text_fic.txt")])
        ground_truth = pd.DataFrame({"_row_idx": [0], "construction": ["v"]})
        split_input = pd.DataFrame([_sample_row("go", None, "['go']", "[10]", "They go .", "text_fic.txt")])
        result = align(split_input, input_sample, ground_truth)
        assert result["_row_idx"].tolist() == [0]
        assert result["gt_construction"].tolist() == ["v"]


# ---------------------------------------------------------------------------
# 異常系: AlignmentError
# ---------------------------------------------------------------------------


class TestAlignmentErrorCases:
    def test_zero_matches_raises_with_unmatched_position(self) -> None:
        split_input = pd.DataFrame([_sample_row("unknown_verb", "v", "['x']", "[1]", "no match .", "text_fic.txt")])
        with pytest.raises(AlignmentError) as exc_info:
            align(split_input, _make_input_sample(), _make_ground_truth())
        assert exc_info.value.unmatched_positions == [0]
        assert exc_info.value.ambiguous_positions == []
        assert exc_info.value.missing_gt_positions == []

    def test_zero_matches_message_lists_position(self) -> None:
        split_input = pd.DataFrame([_sample_row("unknown_verb", "v", "['x']", "[1]", "no match .", "text_fic.txt")])
        with pytest.raises(AlignmentError, match=r"0"):
            align(split_input, _make_input_sample(), _make_ground_truth())

    def test_multiple_matches_raises_with_ambiguous_position(self) -> None:
        duplicated_input_sample = pd.concat([_make_input_sample(), _make_input_sample().iloc[[0]]], ignore_index=True)
        # duplicated_input_sample の行番号は GT に無いものを含むため、GT 側も拡張しておく
        ground_truth = pd.DataFrame(
            {"_row_idx": [0, 1, 2, 3], "construction": ["v", "v-comp[to-inf]", "v-obj-obl[w]", "v"]}
        )
        split_input = pd.DataFrame(
            [_sample_row("accuse", "v", "['accuse']", "[528]", "Jenny accused .", "text_fic.txt")]
        )
        with pytest.raises(AlignmentError) as exc_info:
            align(split_input, duplicated_input_sample, ground_truth)
        assert exc_info.value.unmatched_positions == []
        assert exc_info.value.ambiguous_positions == [0]
        assert exc_info.value.missing_gt_positions == []

    def test_row_idx_missing_from_gt_raises(self) -> None:
        ground_truth_missing_row1 = pd.DataFrame({"_row_idx": [0, 2], "construction": ["v", "v-obj-obl[w]"]})
        split_input = pd.DataFrame(
            [
                _sample_row(
                    "suppose",
                    "v-comp[to-inf]",
                    "['suppose', 'begin']",
                    "[2364, 2366]",
                    "supposed to begin .",
                    "text_blog.txt",
                )
            ]
        )
        with pytest.raises(AlignmentError) as exc_info:
            align(split_input, _make_input_sample(), ground_truth_missing_row1)
        assert exc_info.value.unmatched_positions == []
        assert exc_info.value.ambiguous_positions == []
        assert exc_info.value.missing_gt_positions == [0]

    def test_multiple_failures_collected_before_raising(self) -> None:
        duplicated_input_sample = pd.concat([_make_input_sample(), _make_input_sample().iloc[[0]]], ignore_index=True)
        ground_truth_missing_row1 = pd.DataFrame({"_row_idx": [0, 2, 3], "construction": ["v", "v-obj-obl[w]", "v"]})
        split_input = pd.DataFrame(
            [
                _sample_row(
                    "unknown_verb", "v", "['x']", "[1]", "no match .", "text_fic.txt"
                ),  # position 0: unmatched
                _sample_row(
                    "suppose",
                    "v-comp[to-inf]",
                    "['suppose', 'begin']",
                    "[2364, 2366]",
                    "supposed to begin .",
                    "text_blog.txt",
                ),  # position 1: missing from GT (row_idx=1 absent)
                _sample_row(
                    "accuse", "v", "['accuse']", "[528]", "Jenny accused .", "text_fic.txt"
                ),  # position 2: ambiguous
            ]
        )
        with pytest.raises(AlignmentError) as exc_info:
            align(split_input, duplicated_input_sample, ground_truth_missing_row1)
        assert exc_info.value.unmatched_positions == [0]
        assert exc_info.value.missing_gt_positions == [1]
        assert exc_info.value.ambiguous_positions == [2]

    def test_alignment_error_is_value_error(self) -> None:
        assert issubclass(AlignmentError, ValueError)


# ---------------------------------------------------------------------------
# 異常系: 必須列欠損
# ---------------------------------------------------------------------------


class TestMissingColumns:
    def test_missing_column_in_split_input_raises_value_error(self) -> None:
        split_input = _make_split_input().drop(columns=["sentence"])
        with pytest.raises(ValueError, match="sentence"):
            align(split_input, _make_input_sample(), _make_ground_truth())

    def test_missing_column_in_input_sample_raises_value_error(self) -> None:
        input_sample = _make_input_sample().drop(columns=["txt_file"])
        with pytest.raises(ValueError, match="txt_file"):
            align(_make_split_input(), input_sample, _make_ground_truth())

    def test_missing_row_idx_column_in_ground_truth_raises_value_error(self) -> None:
        ground_truth = _make_ground_truth().drop(columns=["_row_idx"])
        with pytest.raises(ValueError, match="_row_idx"):
            align(_make_split_input(), _make_input_sample(), ground_truth)

    def test_missing_construction_column_in_ground_truth_raises_value_error(self) -> None:
        ground_truth = _make_ground_truth().drop(columns=["construction"])
        with pytest.raises(ValueError, match="construction"):
            align(_make_split_input(), _make_input_sample(), ground_truth)


# ---------------------------------------------------------------------------
# 副作用なし
# ---------------------------------------------------------------------------


class TestNoMutation:
    def test_split_input_not_mutated(self) -> None:
        split_input = _make_split_input()
        before = split_input.copy(deep=True)
        align(split_input, _make_input_sample(), _make_ground_truth())
        pd.testing.assert_frame_equal(split_input, before)

    def test_input_sample_not_mutated(self) -> None:
        input_sample = _make_input_sample()
        before = input_sample.copy(deep=True)
        align(_make_split_input(), input_sample, _make_ground_truth())
        pd.testing.assert_frame_equal(input_sample, before)

    def test_ground_truth_not_mutated(self) -> None:
        ground_truth = _make_ground_truth()
        before = ground_truth.copy(deep=True)
        align(_make_split_input(), _make_input_sample(), ground_truth)
        pd.testing.assert_frame_equal(ground_truth, before)

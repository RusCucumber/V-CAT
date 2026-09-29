"""scripts/compare_cleaning_methods/02_prepare_splits.py のユニットテスト"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

from vsf_freq_counter.evaluation.ground_truth_aligner import AlignmentError

_MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "compare_cleaning_methods" / "02_prepare_splits.py"
_spec = importlib.util.spec_from_file_location("compare_cleaning_methods_prepare_splits", _MODULE_PATH)
_prepare_splits = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_prepare_splits)

main = _prepare_splits.main

_SPLIT_INPUT_COLUMNS = [
    "verb",
    "construction",
    "tokens",
    "token_ids",
    "sentence",
    "sentence_tokens",
    "sentence_token_ids",
    "txt_file",
]

# ---------------------------------------------------------------------------
# テスト用フィクスチャ
# ---------------------------------------------------------------------------


def _row(
    verb: str,
    construction: str,
    tokens: str,
    token_ids: str,
    sentence: str,
    sentence_tokens: str,
    sentence_token_ids: str,
    txt_file: str,
) -> dict:
    return {
        "verb": verb,
        "construction": construction,
        "tokens": tokens,
        "token_ids": token_ids,
        "sentence": sentence,
        "sentence_tokens": sentence_tokens,
        "sentence_token_ids": sentence_token_ids,
        "txt_file": txt_file,
    }


def _make_input_sample() -> pd.DataFrame:
    """4行の input_sample。行番号（0-3）がそのまま GT の _row_idx に対応する。"""
    return pd.DataFrame(
        [
            _row(
                "accuse",
                "v",
                "['accuse']",
                "[528]",
                "Jenny accused .",
                "['Jenny', 'accused', '.']",
                "[526, 527, 528]",
                "text_fic.txt",
            ),
            _row(
                "suppose",
                "v-comp[to-inf]",
                "['suppose', 'begin']",
                "[2364, 2366]",
                "supposed to begin .",
                "['supposed', 'to', 'begin', '.']",
                "[2364, 2365, 2366, 2367]",
                "text_blog.txt",
            ),
            _row(
                "replace",
                "v-obj-obl[w]",
                "['replace', 'toilet']",
                "[45247, 45249]",
                "replace the toilet w/a .",
                "['replace', 'the', 'toilet', 'w/a', '.']",
                "[45247, 45248, 45249, 45250, 45251]",
                "text_web.txt",
            ),
            _row(
                "propose",
                "v-obj",
                "['propose', 'structure']",
                "[2878, 2881]",
                "proposed such a structure .",
                "['proposed', 'such', 'a', 'structure', '.']",
                "[2878, 2879, 2880, 2881, 2882]",
                "text_web.txt",
            ),
        ],
        columns=_SPLIT_INPUT_COLUMNS,
    )


def _make_ground_truth() -> pd.DataFrame:
    """input_sample と同じ行数・行番号で GT construction を持つ manual_annotation 相当。

    行2の GT construction はわざと入力 construction (v-obj-obl[w]) と異なる値 (v-obj) にして、
    gt_construction が GT 由来であり入力の construction をそのまま複製していないことを確認する。
    """
    return pd.DataFrame(
        {
            "_row_idx": [0, 1, 2, 3],
            "construction": ["v", "v-comp[to-inf]", "v-obj", "v-obj"],
        }
    )


def _make_val_input() -> pd.DataFrame:
    """input_sample の行2, 0 の順（非連番）に対応する val_input。"""
    sample = _make_input_sample()
    return sample.iloc[[2, 0]].reset_index(drop=True)


def _make_eval_input() -> pd.DataFrame:
    """input_sample の行3 に対応する eval_input。"""
    sample = _make_input_sample()
    return sample.iloc[[3]].reset_index(drop=True)


def _unmatched_row() -> dict:
    return _row(
        "unknown_verb",
        "v",
        "['x']",
        "[1]",
        "no match .",
        "['no', 'match', '.']",
        "[1, 2, 3]",
        "text_fic.txt",
    )


def _write_fixture_files(tmp_path: Path, val_input: pd.DataFrame, eval_input: pd.DataFrame) -> dict[str, Path]:
    val_input_path = tmp_path / "val_input.csv"
    eval_input_path = tmp_path / "eval_input.csv"
    input_sample_path = tmp_path / "input_sample.csv"
    ground_truth_path = tmp_path / "manual_annotation.csv"

    val_input.to_csv(val_input_path, index=False)
    eval_input.to_csv(eval_input_path, index=False)
    _make_input_sample().to_csv(input_sample_path, index=False)
    _make_ground_truth().to_csv(ground_truth_path, index=False)

    return {
        "val_input": val_input_path,
        "eval_input": eval_input_path,
        "input_sample": input_sample_path,
        "ground_truth": ground_truth_path,
    }


def _argv(paths: dict[str, Path], output_dir: Path) -> list[str]:
    return [
        "--val-input",
        str(paths["val_input"]),
        "--eval-input",
        str(paths["eval_input"]),
        "--input-sample",
        str(paths["input_sample"]),
        "--ground-truth",
        str(paths["ground_truth"]),
        "--output-dir",
        str(output_dir),
    ]


# ---------------------------------------------------------------------------
# 正常系
# ---------------------------------------------------------------------------


class TestPrepareSplitsSuccess:
    def test_output_files_created(self, tmp_path: Path) -> None:
        val_input = _make_val_input()
        eval_input = _make_eval_input()
        paths = _write_fixture_files(tmp_path, val_input, eval_input)
        output_dir = tmp_path / "splits"

        main(_argv(paths, output_dir))

        assert (output_dir / "val_input.csv").is_file()
        assert (output_dir / "val_gt.csv").is_file()
        assert (output_dir / "eval_input.csv").is_file()
        assert (output_dir / "eval_gt.csv").is_file()

    def test_val_input_values_and_order_unchanged(self, tmp_path: Path) -> None:
        val_input = _make_val_input()
        eval_input = _make_eval_input()
        paths = _write_fixture_files(tmp_path, val_input, eval_input)
        output_dir = tmp_path / "splits"

        main(_argv(paths, output_dir))

        written = pd.read_csv(output_dir / "val_input.csv", dtype=str, keep_default_na=False)
        original = pd.read_csv(paths["val_input"], dtype=str, keep_default_na=False)
        pd.testing.assert_frame_equal(written, original)
        assert list(written.columns) == _SPLIT_INPUT_COLUMNS
        assert written["verb"].tolist() == ["replace", "accuse"]

    def test_eval_input_values_and_order_unchanged(self, tmp_path: Path) -> None:
        val_input = _make_val_input()
        eval_input = _make_eval_input()
        paths = _write_fixture_files(tmp_path, val_input, eval_input)
        output_dir = tmp_path / "splits"

        main(_argv(paths, output_dir))

        written = pd.read_csv(output_dir / "eval_input.csv", dtype=str, keep_default_na=False)
        original = pd.read_csv(paths["eval_input"], dtype=str, keep_default_na=False)
        pd.testing.assert_frame_equal(written, original)
        assert written["verb"].tolist() == ["propose"]

    def test_val_gt_columns_and_values(self, tmp_path: Path) -> None:
        val_input = _make_val_input()
        eval_input = _make_eval_input()
        paths = _write_fixture_files(tmp_path, val_input, eval_input)
        output_dir = tmp_path / "splits"

        main(_argv(paths, output_dir))

        gt = pd.read_csv(output_dir / "val_gt.csv")
        assert list(gt.columns) == ["_row_idx", "gt_construction"]
        # val_input は input_sample の行2, 0 に対応する（この順）。
        assert gt["_row_idx"].tolist() == [2, 0]
        assert gt["gt_construction"].tolist() == ["v-obj", "v"]

    def test_eval_gt_columns_and_values(self, tmp_path: Path) -> None:
        val_input = _make_val_input()
        eval_input = _make_eval_input()
        paths = _write_fixture_files(tmp_path, val_input, eval_input)
        output_dir = tmp_path / "splits"

        main(_argv(paths, output_dir))

        gt = pd.read_csv(output_dir / "eval_gt.csv")
        assert list(gt.columns) == ["_row_idx", "gt_construction"]
        assert gt["_row_idx"].tolist() == [3]
        assert gt["gt_construction"].tolist() == ["v-obj"]

    def test_gt_row_order_matches_split_input_row_order(self, tmp_path: Path) -> None:
        val_input = _make_val_input()
        eval_input = _make_eval_input()
        paths = _write_fixture_files(tmp_path, val_input, eval_input)
        output_dir = tmp_path / "splits"

        main(_argv(paths, output_dir))

        written_input = pd.read_csv(output_dir / "val_input.csv", dtype=str, keep_default_na=False)
        written_gt = pd.read_csv(output_dir / "val_gt.csv")
        assert len(written_input) == len(written_gt)
        # 行2(replace) -> row_idx 2, 行0(accuse) -> row_idx 0 の順で一致する。
        assert written_input["verb"].tolist() == ["replace", "accuse"]
        assert written_gt["_row_idx"].tolist() == [2, 0]


# ---------------------------------------------------------------------------
# 異常系: 対応付け失敗
# ---------------------------------------------------------------------------


class TestAlignmentFailureWritesNothing:
    def test_eval_alignment_failure_raises(self, tmp_path: Path) -> None:
        val_input = _make_val_input()
        eval_input = pd.concat(
            [_make_eval_input(), pd.DataFrame([_unmatched_row()], columns=_SPLIT_INPUT_COLUMNS)],
            ignore_index=True,
        )
        paths = _write_fixture_files(tmp_path, val_input, eval_input)
        output_dir = tmp_path / "splits"

        with pytest.raises(AlignmentError):
            main(_argv(paths, output_dir))

    def test_eval_alignment_failure_writes_no_files_at_all(self, tmp_path: Path) -> None:
        """eval 側の対応付けが失敗した場合、既に対応付けに成功していた val 側も一切書き出さない。"""
        val_input = _make_val_input()
        eval_input = pd.concat(
            [_make_eval_input(), pd.DataFrame([_unmatched_row()], columns=_SPLIT_INPUT_COLUMNS)],
            ignore_index=True,
        )
        paths = _write_fixture_files(tmp_path, val_input, eval_input)
        output_dir = tmp_path / "splits"

        with pytest.raises(AlignmentError):
            main(_argv(paths, output_dir))

        assert not output_dir.exists()

    def test_val_alignment_failure_writes_no_files_at_all(self, tmp_path: Path) -> None:
        val_input = pd.concat(
            [_make_val_input(), pd.DataFrame([_unmatched_row()], columns=_SPLIT_INPUT_COLUMNS)],
            ignore_index=True,
        )
        eval_input = _make_eval_input()
        paths = _write_fixture_files(tmp_path, val_input, eval_input)
        output_dir = tmp_path / "splits"

        with pytest.raises(AlignmentError):
            main(_argv(paths, output_dir))

        assert not output_dir.exists()


# ---------------------------------------------------------------------------
# 異常系: 入力ファイル不在
# ---------------------------------------------------------------------------


class TestMissingInputFile:
    def test_missing_val_input_raises_file_not_found_naming_the_file(self, tmp_path: Path) -> None:
        val_input = _make_val_input()
        eval_input = _make_eval_input()
        paths = _write_fixture_files(tmp_path, val_input, eval_input)
        missing_path = tmp_path / "does_not_exist.csv"
        paths["val_input"] = missing_path
        output_dir = tmp_path / "splits"

        with pytest.raises(FileNotFoundError, match=r"does_not_exist\.csv"):
            main(_argv(paths, output_dir))

    def test_missing_ground_truth_raises_file_not_found(self, tmp_path: Path) -> None:
        val_input = _make_val_input()
        eval_input = _make_eval_input()
        paths = _write_fixture_files(tmp_path, val_input, eval_input)
        missing_path = tmp_path / "no_gt.csv"
        paths["ground_truth"] = missing_path
        output_dir = tmp_path / "splits"

        with pytest.raises(FileNotFoundError, match=r"no_gt\.csv"):
            main(_argv(paths, output_dir))

    def test_missing_file_writes_nothing(self, tmp_path: Path) -> None:
        val_input = _make_val_input()
        eval_input = _make_eval_input()
        paths = _write_fixture_files(tmp_path, val_input, eval_input)
        paths["input_sample"] = tmp_path / "no_sample.csv"
        output_dir = tmp_path / "splits"

        with pytest.raises(FileNotFoundError):
            main(_argv(paths, output_dir))

        assert not output_dir.exists()

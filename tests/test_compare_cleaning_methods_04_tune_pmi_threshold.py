"""scripts/compare_cleaning_methods/04_tune_pmi_threshold.py のユニットテスト。

実の `build_pipeline("pmi", ...)` / `PmiOblCorrector` をそのまま使ってエンドツーエンドで検証
する（heavy な依存を必要としない）。val split のみを読み、eval ファイルには一切触れないこと
（コーパスが破損していても失敗しないこと、および `pd.read_csv` に "eval" を含むパスが渡され
ないこと）を確認する。
"""

from __future__ import annotations

import importlib.util
import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest

_MODULE_PATH = (
    Path(__file__).resolve().parents[1] / "scripts" / "compare_cleaning_methods" / "04_tune_pmi_threshold.py"
)
_spec = importlib.util.spec_from_file_location("compare_cleaning_methods_tune_pmi_threshold", _MODULE_PATH)
_tune_module = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_tune_module)

main = _tune_module.main
tune_pmi_threshold = _tune_module.tune_pmi_threshold
build_threshold_grid = _tune_module.build_threshold_grid

_RUN_METHOD_MODULE_PATH = (
    Path(__file__).resolve().parents[1] / "scripts" / "compare_cleaning_methods" / "03_run_method.py"
)
_run_method_spec = importlib.util.spec_from_file_location(
    "compare_cleaning_methods_run_method_for_04_tests", _RUN_METHOD_MODULE_PATH
)
_run_method_module = importlib.util.module_from_spec(_run_method_spec)
assert _run_method_spec.loader is not None
_run_method_spec.loader.exec_module(_run_method_module)

_resolve_pmi_threshold = _run_method_module._resolve_pmi_threshold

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

_PMI_TABLE_COLUMNS = [
    "verb",
    "preposition",
    "verb_preposition_frequency",
    "verb_frequency",
    "preposition_frequency",
    "n_tokens",
    "pmi",
]


# --------------------------------------------------------------------------- #
# フィクスチャ
# --------------------------------------------------------------------------- #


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


def _make_val_input_two_rows() -> pd.DataFrame:
    """rely/on (pmi=1.0, GT は obl 除去後の 'v') と depend/on (pmi=2.0, GT は obl を保持) の2行。"""
    return pd.DataFrame(
        [
            _row(
                "rely",
                "v-obl[on]",
                "['rely', 'on']",
                "[1, 2]",
                "They rely on him.",
                "['They', 'rely', 'on', 'him', '.']",
                "[0, 1, 2, 3, 4]",
                "text_fic.txt",
            ),
            _row(
                "depend",
                "v-obl[on]",
                "['depend', 'on']",
                "[10, 12]",
                "It depends on luck.",
                "['It', 'depends', 'on', 'luck', '.']",
                "[9, 10, 11, 12, 13]",
                "text_web.txt",
            ),
        ],
        columns=_SPLIT_INPUT_COLUMNS,
    )


def _make_val_gt_two_rows() -> pd.DataFrame:
    return pd.DataFrame({"_row_idx": [0, 1], "gt_construction": ["v", "v-obl[on]"]})


def _make_pmi_table_two_rows() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "verb": "rely",
                "preposition": "on",
                "verb_preposition_frequency": 3,
                "verb_frequency": 4,
                "preposition_frequency": 5,
                "n_tokens": 6,
                "pmi": 1.0,
            },
            {
                "verb": "depend",
                "preposition": "on",
                "verb_preposition_frequency": 2,
                "verb_frequency": 2,
                "preposition_frequency": 5,
                "n_tokens": 6,
                "pmi": 2.0,
            },
        ],
        columns=_PMI_TABLE_COLUMNS,
    )


def _write_val_split(splits_dir: Path, val_input: pd.DataFrame, val_gt: pd.DataFrame) -> None:
    splits_dir.mkdir(parents=True, exist_ok=True)
    val_input.to_csv(splits_dir / "val_input.csv", index=False)
    val_gt.to_csv(splits_dir / "val_gt.csv", index=False)


def _write_pmi_table(pmi_table_path: Path, df: pd.DataFrame) -> None:
    pmi_table_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(pmi_table_path, index=False)


def _argv(
    *,
    min_threshold: float,
    max_threshold: float,
    step: float,
    pmi_table_path: Path,
    splits_dir: Path,
    output_dir: Path,
) -> list[str]:
    return [
        "--min",
        str(min_threshold),
        "--max",
        str(max_threshold),
        "--step",
        str(step),
        "--pmi-table",
        str(pmi_table_path),
        "--splits-dir",
        str(splits_dir),
        "--output-dir",
        str(output_dir),
    ]


# --------------------------------------------------------------------------- #
# 閾値グリッド
# --------------------------------------------------------------------------- #


class TestBuildThresholdGrid:
    def test_default_range_has_61_thresholds(self) -> None:
        grid = build_threshold_grid(-5.0, 10.0, 0.25)
        assert len(grid) == 61
        assert grid[0] == pytest.approx(-5.0)
        assert grid[-1] == pytest.approx(10.0)

    def test_custom_range_endpoints_inclusive(self) -> None:
        grid = build_threshold_grid(0.0, 2.0, 1.0)
        assert grid == pytest.approx([0.0, 1.0, 2.0])

    def test_no_float_drift(self) -> None:
        grid = build_threshold_grid(1.5, 2.5, 0.5)
        assert grid == pytest.approx([1.5, 2.0, 2.5])
        assert 2.0 in grid  # ドリフトしていれば 1.9999999999999998 等になり != 2.0 となる

    def test_step_not_positive_raises(self) -> None:
        with pytest.raises(ValueError):
            build_threshold_grid(0.0, 1.0, 0.0)
        with pytest.raises(ValueError):
            build_threshold_grid(0.0, 1.0, -0.5)

    def test_min_greater_than_max_raises(self) -> None:
        with pytest.raises(ValueError):
            build_threshold_grid(2.0, 1.0, 0.5)


# --------------------------------------------------------------------------- #
# sweep CSV の内容
# --------------------------------------------------------------------------- #


class TestSweepCsvContents:
    def test_one_row_per_threshold_with_expected_columns(self, tmp_path: Path) -> None:
        splits_dir = tmp_path / "splits"
        pmi_table_path = tmp_path / "pmi" / "verb_preposition_pmi.csv"
        output_dir = tmp_path / "pmi_threshold"
        _write_val_split(splits_dir, _make_val_input_two_rows(), _make_val_gt_two_rows())
        _write_pmi_table(pmi_table_path, _make_pmi_table_two_rows())

        main(
            _argv(
                min_threshold=0.0,
                max_threshold=3.0,
                step=1.0,
                pmi_table_path=pmi_table_path,
                splits_dir=splits_dir,
                output_dir=output_dir,
            )
        )

        sweep = pd.read_csv(output_dir / "val_sweep.csv")
        assert len(sweep) == 4
        assert sweep["threshold"].tolist() == pytest.approx([0.0, 1.0, 2.0, 3.0])

        expected_columns = {
            "threshold",
            "all_n_rows",
            "all_accuracy",
            "all_weighted_precision",
            "all_weighted_recall",
            "all_weighted_f1",
            "obl_n_rows",
            "obl_accuracy",
            "obl_weighted_precision",
            "obl_weighted_recall",
            "obl_weighted_f1",
        }
        assert expected_columns.issubset(set(sweep.columns))
        assert (sweep["all_n_rows"] == 2).all()
        assert (sweep["obl_n_rows"] == 2).all()

        # t=2.0: rely (pmi=1.0<2.0) は除去されて GT 'v' に一致、depend (pmi=2.0, 同値は除去しない)
        # は保持されて GT 'v-obl[on]' に一致 -> 全行一致で weighted_f1 = 1.0
        row_t2 = sweep[sweep["threshold"] == 2.0].iloc[0]
        assert row_t2["all_weighted_f1"] == pytest.approx(1.0)
        assert row_t2["all_accuracy"] == pytest.approx(1.0)

        # t=0.0: rely (pmi=1.0<0.0 は False) は保持され GT 'v' と不一致 -> 完全一致ではない
        row_t0 = sweep[sweep["threshold"] == 0.0].iloc[0]
        assert row_t0["all_accuracy"] == pytest.approx(0.5)


# --------------------------------------------------------------------------- #
# 閾値選択: 同点は最小、一意なら高い閾値も選ばれ得る
# --------------------------------------------------------------------------- #


class TestThresholdSelection:
    def test_tie_selects_smaller_threshold(self, tmp_path: Path) -> None:
        splits_dir = tmp_path / "splits"
        pmi_table_path = tmp_path / "pmi" / "verb_preposition_pmi.csv"
        output_dir = tmp_path / "pmi_threshold"
        _write_val_split(splits_dir, _make_val_input_two_rows(), _make_val_gt_two_rows())
        _write_pmi_table(pmi_table_path, _make_pmi_table_two_rows())

        # t=1.5: rely (1.0<1.5) 除去 -> 'v' 一致。depend (2.0<1.5 False) 保持 -> 一致。両方正解。
        # t=2.0: rely (1.0<2.0) 除去 -> 一致。depend (2.0<2.0 False, 同値は除去しない) 保持 -> 一致。
        # 両方とも weighted_f1=1.0 で同点。最小の 1.5 が選ばれるはず。
        main(
            _argv(
                min_threshold=1.5,
                max_threshold=2.5,
                step=0.5,
                pmi_table_path=pmi_table_path,
                splits_dir=splits_dir,
                output_dir=output_dir,
            )
        )

        selected = json.loads((output_dir / "selected_threshold.json").read_text())
        assert selected["threshold"] == pytest.approx(1.5)
        assert selected["weighted_f1"] == pytest.approx(1.0)
        assert selected["n_tied"] == 2
        assert selected["tie_break_rule"] == "min_threshold"

    def test_unique_max_at_higher_threshold_is_selected(self, tmp_path: Path) -> None:
        splits_dir = tmp_path / "splits"
        pmi_table_path = tmp_path / "pmi" / "verb_preposition_pmi.csv"
        output_dir = tmp_path / "pmi_threshold"

        val_input = pd.DataFrame(
            [
                _row(
                    "voice",
                    "v-obl[on]",
                    "['voice', 'on']",
                    "[1, 2]",
                    "They voice on it.",
                    "['They', 'voice', 'on', 'it', '.']",
                    "[0, 1, 2, 3, 4]",
                    "text_fic.txt",
                ),
            ],
            columns=_SPLIT_INPUT_COLUMNS,
        )
        val_gt = pd.DataFrame({"_row_idx": [0], "gt_construction": ["v"]})
        pmi_table = pd.DataFrame(
            [
                {
                    "verb": "voice",
                    "preposition": "on",
                    "verb_preposition_frequency": 1,
                    "verb_frequency": 1,
                    "preposition_frequency": 5,
                    "n_tokens": 6,
                    "pmi": 5.0,
                },
            ],
            columns=_PMI_TABLE_COLUMNS,
        )
        _write_val_split(splits_dir, val_input, val_gt)
        _write_pmi_table(pmi_table_path, pmi_table)

        # t=4,5: pmi(5.0) < t は False -> 保持 -> GT 'v' に不一致 -> f1=0
        # t=6: pmi(5.0) < 6 -> 除去 -> 'v' に一致 -> f1=1 (一意な最大)
        main(
            _argv(
                min_threshold=4.0,
                max_threshold=6.0,
                step=1.0,
                pmi_table_path=pmi_table_path,
                splits_dir=splits_dir,
                output_dir=output_dir,
            )
        )

        selected = json.loads((output_dir / "selected_threshold.json").read_text())
        assert selected["threshold"] == pytest.approx(6.0)
        assert selected["weighted_f1"] == pytest.approx(1.0)
        assert selected["n_tied"] == 1


# --------------------------------------------------------------------------- #
# selected_threshold.json の内容
# --------------------------------------------------------------------------- #


class TestSelectedThresholdJsonContents:
    def test_top_level_keys_and_values(self, tmp_path: Path) -> None:
        splits_dir = tmp_path / "splits"
        pmi_table_path = tmp_path / "pmi" / "verb_preposition_pmi.csv"
        output_dir = tmp_path / "pmi_threshold"
        _write_val_split(splits_dir, _make_val_input_two_rows(), _make_val_gt_two_rows())
        _write_pmi_table(pmi_table_path, _make_pmi_table_two_rows())

        main(
            _argv(
                min_threshold=0.0,
                max_threshold=3.0,
                step=1.0,
                pmi_table_path=pmi_table_path,
                splits_dir=splits_dir,
                output_dir=output_dir,
            )
        )

        selected = json.loads((output_dir / "selected_threshold.json").read_text())
        for key in (
            "threshold",
            "weighted_f1",
            "tie_break_rule",
            "n_tied",
            "primary_metric",
            "split",
            "min",
            "max",
            "step",
            "n_thresholds",
            "pmi_table",
            "coverage",
            "created_at",
        ):
            assert key in selected, f"missing key: {key}"

        assert selected["primary_metric"] == "weighted_f1"
        assert selected["split"] == "val"
        assert selected["min"] == pytest.approx(0.0)
        assert selected["max"] == pytest.approx(3.0)
        assert selected["step"] == pytest.approx(1.0)
        assert selected["n_thresholds"] == 4
        assert selected["pmi_table"] == str(pmi_table_path)
        datetime.fromisoformat(selected["created_at"])

    def test_coverage_fully_resolved(self, tmp_path: Path) -> None:
        splits_dir = tmp_path / "splits"
        pmi_table_path = tmp_path / "pmi" / "verb_preposition_pmi.csv"
        output_dir = tmp_path / "pmi_threshold"
        _write_val_split(splits_dir, _make_val_input_two_rows(), _make_val_gt_two_rows())
        _write_pmi_table(pmi_table_path, _make_pmi_table_two_rows())

        main(
            _argv(
                min_threshold=0.0,
                max_threshold=3.0,
                step=1.0,
                pmi_table_path=pmi_table_path,
                splits_dir=splits_dir,
                output_dir=output_dir,
            )
        )

        coverage = json.loads((output_dir / "selected_threshold.json").read_text())["coverage"]
        assert coverage["n_obl_rows"] == 2
        assert coverage["n_rows_all_resolved"] == 2
        assert coverage["n_rows_with_unresolved"] == 0

    def test_coverage_with_unresolved_row(self, tmp_path: Path) -> None:
        splits_dir = tmp_path / "splits"
        pmi_table_path = tmp_path / "pmi" / "verb_preposition_pmi.csv"
        output_dir = tmp_path / "pmi_threshold"

        val_input = pd.concat(
            [
                _make_val_input_two_rows(),
                pd.DataFrame(
                    [
                        _row(
                            "agree",
                            "v-obl[with]",
                            "['agree', 'with']",
                            "[20, 22]",
                            "I agree with you.",
                            "['I', 'agree', 'with', 'you', '.']",
                            "[19, 20, 21, 22, 23]",
                            "text_news.txt",
                        )
                    ],
                    columns=_SPLIT_INPUT_COLUMNS,
                ),
            ],
            ignore_index=True,
        )
        val_gt = pd.DataFrame({"_row_idx": [0, 1, 2], "gt_construction": ["v", "v-obl[on]", "v-obl[with]"]})

        _write_val_split(splits_dir, val_input, val_gt)
        _write_pmi_table(pmi_table_path, _make_pmi_table_two_rows())  # agree/with はテーブルに無い

        main(
            _argv(
                min_threshold=0.0,
                max_threshold=1.0,
                step=1.0,
                pmi_table_path=pmi_table_path,
                splits_dir=splits_dir,
                output_dir=output_dir,
            )
        )

        coverage = json.loads((output_dir / "selected_threshold.json").read_text())["coverage"]
        assert coverage["n_obl_rows"] == 3
        assert coverage["n_rows_all_resolved"] == 2
        assert coverage["n_rows_with_unresolved"] == 1


# --------------------------------------------------------------------------- #
# eval は一切読まない
# --------------------------------------------------------------------------- #


class TestNeverReadsEvalFiles:
    def test_succeeds_despite_garbage_eval_files(self, tmp_path: Path) -> None:
        splits_dir = tmp_path / "splits"
        pmi_table_path = tmp_path / "pmi" / "verb_preposition_pmi.csv"
        output_dir = tmp_path / "pmi_threshold"
        _write_val_split(splits_dir, _make_val_input_two_rows(), _make_val_gt_two_rows())
        _write_pmi_table(pmi_table_path, _make_pmi_table_two_rows())

        (splits_dir / "eval_input.csv").write_text("this is not, a valid\ncsv{{{\n***")
        (splits_dir / "eval_gt.csv").write_text("also not valid\n???,,,")

        # eval ファイルを読めば ParserError 等になるはずだが、そうならず完走することを確認する。
        main(
            _argv(
                min_threshold=0.0,
                max_threshold=1.0,
                step=1.0,
                pmi_table_path=pmi_table_path,
                splits_dir=splits_dir,
                output_dir=output_dir,
            )
        )

        assert (output_dir / "val_sweep.csv").is_file()
        assert (output_dir / "selected_threshold.json").is_file()

    def test_read_csv_never_called_with_eval_path(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        splits_dir = tmp_path / "splits"
        pmi_table_path = tmp_path / "pmi" / "verb_preposition_pmi.csv"
        output_dir = tmp_path / "pmi_threshold"
        _write_val_split(splits_dir, _make_val_input_two_rows(), _make_val_gt_two_rows())
        _write_pmi_table(pmi_table_path, _make_pmi_table_two_rows())
        (splits_dir / "eval_input.csv").write_text("verb\nrely\n")
        (splits_dir / "eval_gt.csv").write_text("_row_idx,gt_construction\n0,v\n")

        original_read_csv = pd.read_csv

        def _checked_read_csv(filepath_or_buffer, *args, **kwargs):  # type: ignore[no-untyped-def]
            if isinstance(filepath_or_buffer, (str, Path)):
                msg = f"eval ファイルを読み込もうとしました: {filepath_or_buffer}"
                assert "eval" not in str(filepath_or_buffer), msg
            return original_read_csv(filepath_or_buffer, *args, **kwargs)

        monkeypatch.setattr(pd, "read_csv", _checked_read_csv)

        main(
            _argv(
                min_threshold=0.0,
                max_threshold=1.0,
                step=1.0,
                pmi_table_path=pmi_table_path,
                splits_dir=splits_dir,
                output_dir=output_dir,
            )
        )

        assert (output_dir / "val_sweep.csv").is_file()


# --------------------------------------------------------------------------- #
# ファイル不在
# --------------------------------------------------------------------------- #


class TestMissingFiles:
    def test_missing_pmi_table_raises_naming_file(self, tmp_path: Path) -> None:
        splits_dir = tmp_path / "splits"
        pmi_table_path = tmp_path / "pmi" / "verb_preposition_pmi.csv"  # 未作成
        output_dir = tmp_path / "pmi_threshold"
        _write_val_split(splits_dir, _make_val_input_two_rows(), _make_val_gt_two_rows())

        with pytest.raises(FileNotFoundError, match="verb_preposition_pmi.csv"):
            main(
                _argv(
                    min_threshold=0.0,
                    max_threshold=1.0,
                    step=1.0,
                    pmi_table_path=pmi_table_path,
                    splits_dir=splits_dir,
                    output_dir=output_dir,
                )
            )
        assert not output_dir.exists()

    def test_missing_val_input_raises_naming_file(self, tmp_path: Path) -> None:
        splits_dir = tmp_path / "splits"
        splits_dir.mkdir(parents=True)
        pmi_table_path = tmp_path / "pmi" / "verb_preposition_pmi.csv"
        output_dir = tmp_path / "pmi_threshold"
        _write_pmi_table(pmi_table_path, _make_pmi_table_two_rows())
        _make_val_gt_two_rows().to_csv(splits_dir / "val_gt.csv", index=False)

        with pytest.raises(FileNotFoundError, match="val_input.csv"):
            main(
                _argv(
                    min_threshold=0.0,
                    max_threshold=1.0,
                    step=1.0,
                    pmi_table_path=pmi_table_path,
                    splits_dir=splits_dir,
                    output_dir=output_dir,
                )
            )

    def test_missing_val_gt_raises_naming_file(self, tmp_path: Path) -> None:
        splits_dir = tmp_path / "splits"
        splits_dir.mkdir(parents=True)
        pmi_table_path = tmp_path / "pmi" / "verb_preposition_pmi.csv"
        output_dir = tmp_path / "pmi_threshold"
        _write_pmi_table(pmi_table_path, _make_pmi_table_two_rows())
        _make_val_input_two_rows().to_csv(splits_dir / "val_input.csv", index=False)

        with pytest.raises(FileNotFoundError, match="val_gt.csv"):
            main(
                _argv(
                    min_threshold=0.0,
                    max_threshold=1.0,
                    step=1.0,
                    pmi_table_path=pmi_table_path,
                    splits_dir=splits_dir,
                    output_dir=output_dir,
                )
            )


# --------------------------------------------------------------------------- #
# 不正な範囲指定
# --------------------------------------------------------------------------- #


class TestInvalidRange:
    def test_step_not_positive_raises_before_touching_files(self, tmp_path: Path) -> None:
        splits_dir = tmp_path / "splits"  # 何も書かない
        pmi_table_path = tmp_path / "pmi" / "verb_preposition_pmi.csv"  # 存在しない
        output_dir = tmp_path / "pmi_threshold"

        with pytest.raises(ValueError):
            main(
                _argv(
                    min_threshold=0.0,
                    max_threshold=1.0,
                    step=0.0,
                    pmi_table_path=pmi_table_path,
                    splits_dir=splits_dir,
                    output_dir=output_dir,
                )
            )
        assert not output_dir.exists()

    def test_min_greater_than_max_raises(self, tmp_path: Path) -> None:
        splits_dir = tmp_path / "splits"
        pmi_table_path = tmp_path / "pmi" / "verb_preposition_pmi.csv"
        output_dir = tmp_path / "pmi_threshold"

        with pytest.raises(ValueError):
            main(
                _argv(
                    min_threshold=2.0,
                    max_threshold=1.0,
                    step=0.5,
                    pmi_table_path=pmi_table_path,
                    splits_dir=splits_dir,
                    output_dir=output_dir,
                )
            )


# --------------------------------------------------------------------------- #
# val_input / val_gt の行数不一致
# --------------------------------------------------------------------------- #


class TestRowCountMismatch:
    def test_val_input_gt_row_count_mismatch_raises_and_writes_nothing(self, tmp_path: Path) -> None:
        splits_dir = tmp_path / "splits"
        pmi_table_path = tmp_path / "pmi" / "verb_preposition_pmi.csv"
        output_dir = tmp_path / "pmi_threshold"
        val_input = _make_val_input_two_rows()
        val_gt = _make_val_gt_two_rows().iloc[[0]]  # 1行だけにして不一致にする
        _write_val_split(splits_dir, val_input, val_gt)
        _write_pmi_table(pmi_table_path, _make_pmi_table_two_rows())

        with pytest.raises(ValueError):
            main(
                _argv(
                    min_threshold=0.0,
                    max_threshold=1.0,
                    step=1.0,
                    pmi_table_path=pmi_table_path,
                    splits_dir=splits_dir,
                    output_dir=output_dir,
                )
            )
        assert not (output_dir / "val_sweep.csv").exists()


# --------------------------------------------------------------------------- #
# 03 との往復互換性
# --------------------------------------------------------------------------- #


class TestRoundTripWithRunMethodScript:
    def test_resolve_pmi_threshold_reads_written_json(self, tmp_path: Path) -> None:
        splits_dir = tmp_path / "splits"
        pmi_table_path = tmp_path / "pmi" / "verb_preposition_pmi.csv"
        output_dir = tmp_path / "pmi_threshold"
        _write_val_split(splits_dir, _make_val_input_two_rows(), _make_val_gt_two_rows())
        _write_pmi_table(pmi_table_path, _make_pmi_table_two_rows())

        main(
            _argv(
                min_threshold=0.0,
                max_threshold=3.0,
                step=1.0,
                pmi_table_path=pmi_table_path,
                splits_dir=splits_dir,
                output_dir=output_dir,
            )
        )

        selected_threshold_path = output_dir / "selected_threshold.json"
        threshold, source = _resolve_pmi_threshold(None, selected_threshold_path)
        assert threshold == pytest.approx(2.0)
        assert source == "selected_threshold.json"


# --------------------------------------------------------------------------- #
# tune_pmi_threshold() を直接呼ぶテスト
# --------------------------------------------------------------------------- #


class TestTunePmiThresholdReturnValue:
    def test_returns_sweep_and_selected_paths(self, tmp_path: Path) -> None:
        splits_dir = tmp_path / "splits"
        pmi_table_path = tmp_path / "pmi" / "verb_preposition_pmi.csv"
        output_dir = tmp_path / "pmi_threshold"
        _write_val_split(splits_dir, _make_val_input_two_rows(), _make_val_gt_two_rows())
        _write_pmi_table(pmi_table_path, _make_pmi_table_two_rows())

        sweep_csv_path, selected_json_path = tune_pmi_threshold(
            min_threshold=0.0,
            max_threshold=1.0,
            step=1.0,
            pmi_table_path=pmi_table_path,
            splits_dir=splits_dir,
            output_dir=output_dir,
        )

        assert sweep_csv_path == output_dir / "val_sweep.csv"
        assert selected_json_path == output_dir / "selected_threshold.json"
        assert sweep_csv_path.is_file()
        assert selected_json_path.is_file()

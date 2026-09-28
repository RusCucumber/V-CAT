"""scripts/compare_cleaning_methods/05_evaluate.py のユニットテスト。

実の `compute_report`（`vsf_freq_counter.evaluation.construction_metrics`）を使ってエンド
ツーエンドで検証する。eval split のみを読み、val ファイルには一切触れないこと（コーパスが
破損していても失敗しないこと、および `pd.read_csv` に val 専用のパスが渡されないこと）を
確認する。
"""

from __future__ import annotations

import importlib.util
import json
import logging
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest

_MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "compare_cleaning_methods" / "05_evaluate.py"
_spec = importlib.util.spec_from_file_location("compare_cleaning_methods_evaluate", _MODULE_PATH)
_evaluate_module = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_evaluate_module)

main = _evaluate_module.main
evaluate = _evaluate_module.evaluate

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

_PREDICTION_COLUMNS = [*_SPLIT_INPUT_COLUMNS, "is_correct", "is_fixed"]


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


#: 4行: obl を含む行3つ(rely/depend/agree)、obl を含まない行1つ(suppose)。
#: GT は A/B/B/C の2クラス+1（obl 部分集合では A, B, B のみ）。
_EVAL_ROWS = [
    _row(
        "rely",
        "v-obl[on]",
        "['rely', 'on']",
        "[1, 2]",
        "They rely on him completely.",
        "['They', 'rely', 'on', 'him', 'completely', '.']",
        "[0, 1, 2, 3, 4, 5]",
        "text_fic.txt",
    ),
    _row(
        "depend",
        "v-obl[on]",
        "['depend', 'on']",
        "[10, 12]",
        "It does not depend on luck.",
        "['It', 'does', 'not', 'depend', 'on', 'luck', '.']",
        "[9, 10, 11, 12, 13, 14, 15]",
        "text_web.txt",
    ),
    _row(
        "agree",
        "v-obl[with]",
        "['agree', 'with']",
        "[20, 22]",
        "I agree with you.",
        "['I', 'agree', 'with', 'you', '.']",
        "[19, 20, 21, 22, 23]",
        "text_news.txt",
    ),
    _row(
        "suppose",
        "v-comp[to-inf]",
        "['suppose', 'begin']",
        "[2364, 2366]",
        "It was supposed to begin soon.",
        "['It', 'was', 'supposed', 'to', 'begin', 'soon', '.']",
        "[2361, 2362, 2363, 2364, 2365, 2366, 2367]",
        "text_blog.txt",
    ),
]

_EVAL_GT_ROW_IDX = [100, 101, 102, 103]
_EVAL_GT_CONSTRUCTION = ["A", "B", "B", "C"]


def _make_eval_input() -> pd.DataFrame:
    return pd.DataFrame(_EVAL_ROWS, columns=_SPLIT_INPUT_COLUMNS)


def _make_eval_gt() -> pd.DataFrame:
    return pd.DataFrame({"_row_idx": _EVAL_GT_ROW_IDX, "gt_construction": _EVAL_GT_CONSTRUCTION})


def _make_predictions(constructions: list[str]) -> pd.DataFrame:
    """`_EVAL_ROWS` と同じ非 construction 列を保ったまま、construction だけ差し替えた予測フレーム。"""
    rows = []
    for base_row, construction in zip(_EVAL_ROWS, constructions):
        row = dict(base_row)
        row["construction"] = construction
        row["is_correct"] = 1
        row["is_fixed"] = 1 if construction != base_row["construction"] else 0
        rows.append(row)
    return pd.DataFrame(rows, columns=_PREDICTION_COLUMNS)


def _write_split(splits_dir: Path, split: str, input_df: pd.DataFrame, gt_df: pd.DataFrame | None = None) -> None:
    splits_dir.mkdir(parents=True, exist_ok=True)
    input_df.to_csv(splits_dir / f"{split}_input.csv", index=False)
    if gt_df is not None:
        gt_df.to_csv(splits_dir / f"{split}_gt.csv", index=False)


def _write_predictions(
    predictions_dir: Path, method: str, split: str, pred_df: pd.DataFrame, conditions: dict | None = None
) -> None:
    predictions_dir.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(predictions_dir / f"{method}_{split}.csv", index=False)
    if conditions is not None:
        (predictions_dir / f"{method}_{split}_conditions.json").write_text(json.dumps(conditions))


def _argv(
    *,
    splits_dir: Path,
    predictions_dir: Path,
    output_dir: Path,
    methods: list[str] | None = None,
) -> list[str]:
    args = [
        "--splits-dir",
        str(splits_dir),
        "--predictions-dir",
        str(predictions_dir),
        "--output-dir",
        str(output_dir),
    ]
    if methods is not None:
        args += ["--methods", *methods]
    return args


# --------------------------------------------------------------------------- #
# 指標の値（手計算した期待値との照合）
# --------------------------------------------------------------------------- #


class TestKnownMetricValues:
    def test_perfect_predictions_give_f1_one(self, tmp_path: Path) -> None:
        splits_dir = tmp_path / "splits"
        predictions_dir = tmp_path / "predictions"
        output_dir = tmp_path / "out"
        _write_split(splits_dir, "eval", _make_eval_input(), _make_eval_gt())
        # pmi: 全行 GT と一致（A, B, B, C）
        _write_predictions(predictions_dir, "pmi", "eval", _make_predictions(["A", "B", "B", "C"]))

        main(_argv(splits_dir=splits_dir, predictions_dir=predictions_dir, output_dir=output_dir, methods=["pmi"]))

        metrics = json.loads((output_dir / "results" / "pmi_eval_metrics.json").read_text())
        assert metrics["all_rows"]["accuracy"] == pytest.approx(1.0)
        assert metrics["all_rows"]["weighted_precision"] == pytest.approx(1.0)
        assert metrics["all_rows"]["weighted_recall"] == pytest.approx(1.0)
        assert metrics["all_rows"]["weighted_f1"] == pytest.approx(1.0)
        assert metrics["all_rows"]["n_rows"] == 4
        assert metrics["obl_rows"]["accuracy"] == pytest.approx(1.0)
        assert metrics["obl_rows"]["weighted_f1"] == pytest.approx(1.0)
        assert metrics["obl_rows"]["n_rows"] == 3

    def test_partially_wrong_predictions_match_hand_computed_values(self, tmp_path: Path) -> None:
        splits_dir = tmp_path / "splits"
        predictions_dir = tmp_path / "predictions"
        output_dir = tmp_path / "out"
        _write_split(splits_dir, "eval", _make_eval_input(), _make_eval_gt())
        # verbnet: row0 (真A) -> B (誤), row1 (真B) -> B (正), row2 (真B) -> A (誤), row3 (真C) -> C (正)
        #
        # 全行 (支持数 A=1, B=2, C=1, 計4):
        #   precision_A = TP_A/(TP_A+FP_A) = 0/(0+1) = 0  (row2 が誤って A と予測: FP_A=1)
        #   precision_B = 1/(1+1) = 0.5  (row1 正解 TP=1, row0 誤って B: FP=1)
        #   precision_C = 1/(1+0) = 1.0
        #   recall_A = 0/1 = 0, recall_B = 1/2 = 0.5, recall_C = 1/1 = 1.0
        #   weighted_precision = weighted_recall = weighted_f1
        #       = (1*0 + 2*0.5 + 1*1.0) / 4 = 2.0/4 = 0.5
        #   accuracy = 2/4 (row1, row3 正解) = 0.5
        #
        # obl 部分集合 (row0,1,2 のみ, 支持数 A=1, B=2, 計3):
        #   precision_A = 0/1 = 0, precision_B = 1/2 = 0.5
        #   recall_A = 0/1 = 0, recall_B = 1/2 = 0.5
        #   weighted_* = (1*0 + 2*0.5) / 3 = 1.0/3
        #   accuracy = 1/3 (row1 のみ正解)
        _write_predictions(predictions_dir, "verbnet", "eval", _make_predictions(["B", "B", "A", "C"]))

        main(_argv(splits_dir=splits_dir, predictions_dir=predictions_dir, output_dir=output_dir, methods=["verbnet"]))

        metrics = json.loads((output_dir / "results" / "verbnet_eval_metrics.json").read_text())
        assert metrics["all_rows"]["accuracy"] == pytest.approx(0.5)
        assert metrics["all_rows"]["weighted_precision"] == pytest.approx(0.5)
        assert metrics["all_rows"]["weighted_recall"] == pytest.approx(0.5)
        assert metrics["all_rows"]["weighted_f1"] == pytest.approx(0.5)
        assert metrics["obl_rows"]["accuracy"] == pytest.approx(1 / 3)
        assert metrics["obl_rows"]["weighted_precision"] == pytest.approx(1 / 3)
        assert metrics["obl_rows"]["weighted_recall"] == pytest.approx(1 / 3)
        assert metrics["obl_rows"]["weighted_f1"] == pytest.approx(1 / 3)


# --------------------------------------------------------------------------- #
# 行単位結果 CSV
# --------------------------------------------------------------------------- #


class TestPerRowResultsCsv:
    def test_columns_and_contents(self, tmp_path: Path) -> None:
        splits_dir = tmp_path / "splits"
        predictions_dir = tmp_path / "predictions"
        output_dir = tmp_path / "out"
        _write_split(splits_dir, "eval", _make_eval_input(), _make_eval_gt())
        _write_predictions(predictions_dir, "pmi", "eval", _make_predictions(["A", "v-obl[on]", "B", "C"]))

        main(_argv(splits_dir=splits_dir, predictions_dir=predictions_dir, output_dir=output_dir, methods=["pmi"]))

        results = pd.read_csv(output_dir / "results" / "pmi_eval_results.csv")
        assert list(results.columns) == [
            "_row_idx",
            "verb",
            "input_construction",
            "output_construction",
            "gt_construction",
            "is_match",
        ]
        assert results["_row_idx"].tolist() == _EVAL_GT_ROW_IDX
        assert results["verb"].tolist() == ["rely", "depend", "agree", "suppose"]
        assert results["input_construction"].tolist() == ["v-obl[on]", "v-obl[on]", "v-obl[with]", "v-comp[to-inf]"]
        assert results["output_construction"].tolist() == ["A", "v-obl[on]", "B", "C"]
        assert results["gt_construction"].tolist() == ["A", "B", "B", "C"]
        # row0: A==A match, row1: v-obl[on]!=B mismatch, row2: B==B match, row3: C==C match
        assert results["is_match"].tolist() == [1, 0, 1, 1]


# --------------------------------------------------------------------------- #
# 指標 JSON のキー
# --------------------------------------------------------------------------- #


class TestMetricsJsonKeys:
    def test_top_level_keys(self, tmp_path: Path) -> None:
        splits_dir = tmp_path / "splits"
        predictions_dir = tmp_path / "predictions"
        output_dir = tmp_path / "out"
        _write_split(splits_dir, "eval", _make_eval_input(), _make_eval_gt())
        _write_predictions(
            predictions_dir,
            "pmi",
            "eval",
            _make_predictions(["A", "B", "B", "C"]),
            conditions={
                "method": "pmi",
                "split": "eval",
                "pmi_threshold": 2.0,
                "threshold_source": "selected_threshold.json",
            },
        )

        main(_argv(splits_dir=splits_dir, predictions_dir=predictions_dir, output_dir=output_dir, methods=["pmi"]))

        metrics = json.loads((output_dir / "results" / "pmi_eval_metrics.json").read_text())
        for key in (
            "method",
            "split",
            "gt_path",
            "primary_metric",
            "all_rows",
            "obl_rows",
            "conditions",
            "created_at",
        ):
            assert key in metrics, f"missing key: {key}"

        assert metrics["method"] == "pmi"
        assert metrics["split"] == "eval"
        assert metrics["gt_path"] == str(splits_dir / "eval_gt.csv")
        assert metrics["primary_metric"] == "weighted_f1"
        assert set(metrics["all_rows"].keys()) == {
            "n_rows",
            "accuracy",
            "weighted_precision",
            "weighted_recall",
            "weighted_f1",
        }
        assert metrics["conditions"]["pmi_threshold"] == 2.0
        datetime.fromisoformat(metrics["created_at"])

    def test_method_specific_top_level_keys_surfaced_from_conditions(self, tmp_path: Path) -> None:
        splits_dir = tmp_path / "splits"
        predictions_dir = tmp_path / "predictions"
        output_dir = tmp_path / "out"
        _write_split(splits_dir, "eval", _make_eval_input(), _make_eval_gt())
        _write_predictions(
            predictions_dir,
            "pmi",
            "eval",
            _make_predictions(["A", "B", "B", "C"]),
            conditions={"method": "pmi", "pmi_threshold": 3.5},
        )
        _write_predictions(
            predictions_dir,
            "llm",
            "eval",
            _make_predictions(["A", "B", "B", "C"]),
            conditions={"method": "llm", "llm_model": "qwen3.5:9b"},
        )
        _write_predictions(
            predictions_dir,
            "srl",
            "eval",
            _make_predictions(["A", "B", "B", "C"]),
            conditions={"method": "srl", "srl_model": "dannashao/bert-base-uncased-finetuned-advanced-srl_arg"},
        )

        main(
            _argv(
                splits_dir=splits_dir,
                predictions_dir=predictions_dir,
                output_dir=output_dir,
                methods=["pmi", "srl", "llm"],
            )
        )

        pmi_metrics = json.loads((output_dir / "results" / "pmi_eval_metrics.json").read_text())
        assert pmi_metrics["pmi_threshold"] == 3.5

        llm_metrics = json.loads((output_dir / "results" / "llm_eval_metrics.json").read_text())
        assert llm_metrics["llm_model"] == "qwen3.5:9b"

        srl_metrics = json.loads((output_dir / "results" / "srl_eval_metrics.json").read_text())
        assert srl_metrics["srl_model"] == "dannashao/bert-base-uncased-finetuned-advanced-srl_arg"

    def test_missing_conditions_file_gives_null_and_warns(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        splits_dir = tmp_path / "splits"
        predictions_dir = tmp_path / "predictions"
        output_dir = tmp_path / "out"
        _write_split(splits_dir, "eval", _make_eval_input(), _make_eval_gt())
        _write_predictions(predictions_dir, "pmi", "eval", _make_predictions(["A", "B", "B", "C"]))  # conditions なし

        with caplog.at_level(logging.WARNING):
            main(_argv(splits_dir=splits_dir, predictions_dir=predictions_dir, output_dir=output_dir, methods=["pmi"]))

        metrics = json.loads((output_dir / "results" / "pmi_eval_metrics.json").read_text())
        assert metrics["conditions"] is None
        assert any("pmi" in record.message and "conditions" in record.message.lower() for record in caplog.records)


# --------------------------------------------------------------------------- #
# 比較表 CSV / Markdown
# --------------------------------------------------------------------------- #


class TestComparisonTable:
    def test_csv_contents_and_method_order(self, tmp_path: Path) -> None:
        splits_dir = tmp_path / "splits"
        predictions_dir = tmp_path / "predictions"
        output_dir = tmp_path / "out"
        _write_split(splits_dir, "eval", _make_eval_input(), _make_eval_gt())
        _write_predictions(predictions_dir, "pmi", "eval", _make_predictions(["A", "B", "B", "C"]))
        _write_predictions(predictions_dir, "verbnet", "eval", _make_predictions(["B", "B", "A", "C"]))

        # methods の順序は verbnet, pmi の順で渡す -> 比較表もその順になるはず
        main(
            _argv(
                splits_dir=splits_dir,
                predictions_dir=predictions_dir,
                output_dir=output_dir,
                methods=["verbnet", "pmi"],
            )
        )

        comparison = pd.read_csv(output_dir / "comparison_table.csv")
        assert comparison["method"].tolist() == ["verbnet", "pmi"]
        expected_columns = {
            "method",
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
        assert expected_columns.issubset(set(comparison.columns))

        pmi_row = comparison[comparison["method"] == "pmi"].iloc[0]
        assert pmi_row["all_n_rows"] == 4
        assert pmi_row["all_weighted_f1"] == pytest.approx(1.0)
        assert pmi_row["obl_n_rows"] == 3

        verbnet_row = comparison[comparison["method"] == "verbnet"].iloc[0]
        assert verbnet_row["all_weighted_f1"] == pytest.approx(0.5)

    def test_markdown_mentions_primary_metric_and_missing_methods(self, tmp_path: Path) -> None:
        splits_dir = tmp_path / "splits"
        predictions_dir = tmp_path / "predictions"
        output_dir = tmp_path / "out"
        _write_split(splits_dir, "eval", _make_eval_input(), _make_eval_gt())
        _write_predictions(predictions_dir, "pmi", "eval", _make_predictions(["A", "B", "B", "C"]))

        main(
            _argv(
                splits_dir=splits_dir,
                predictions_dir=predictions_dir,
                output_dir=output_dir,
                methods=["pmi", "verbnet", "srl", "llm"],
            )
        )

        markdown = (output_dir / "comparison_table.md").read_text()
        assert "weighted F1" in markdown or "weighted_f1" in markdown
        assert "verbnet" in markdown
        assert "srl" in markdown
        assert "llm" in markdown
        assert "| pmi |" in markdown
        # 浮動小数は小数点以下4桁
        assert "1.0000" in markdown

    def test_returns_paths(self, tmp_path: Path) -> None:
        splits_dir = tmp_path / "splits"
        predictions_dir = tmp_path / "predictions"
        output_dir = tmp_path / "out"
        _write_split(splits_dir, "eval", _make_eval_input(), _make_eval_gt())
        _write_predictions(predictions_dir, "pmi", "eval", _make_predictions(["A", "B", "B", "C"]))

        results_dir, comparison_csv_path, comparison_md_path = evaluate(
            ["pmi"], splits_dir=splits_dir, predictions_dir=predictions_dir, output_dir=output_dir
        )

        assert results_dir == output_dir / "results"
        assert comparison_csv_path == output_dir / "comparison_table.csv"
        assert comparison_md_path == output_dir / "comparison_table.md"
        assert results_dir.is_dir()
        assert comparison_csv_path.is_file()
        assert comparison_md_path.is_file()


# --------------------------------------------------------------------------- #
# 予測が無い手法: 警告して除外
# --------------------------------------------------------------------------- #


class TestMissingMethodWarnsAndExcluded:
    def test_missing_methods_warn_and_are_excluded(self, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
        splits_dir = tmp_path / "splits"
        predictions_dir = tmp_path / "predictions"
        output_dir = tmp_path / "out"
        _write_split(splits_dir, "eval", _make_eval_input(), _make_eval_gt())
        _write_predictions(predictions_dir, "pmi", "eval", _make_predictions(["A", "B", "B", "C"]))
        # verbnet/srl/llm の予測ファイルは書かない

        with caplog.at_level(logging.WARNING):
            main(
                _argv(
                    splits_dir=splits_dir,
                    predictions_dir=predictions_dir,
                    output_dir=output_dir,
                    methods=["pmi", "verbnet", "srl", "llm"],
                )
            )

        warned_messages = " ".join(record.message for record in caplog.records)
        assert "verbnet" in warned_messages
        assert "srl" in warned_messages
        assert "llm" in warned_messages
        assert str(predictions_dir / "verbnet_eval.csv") in warned_messages

        comparison = pd.read_csv(output_dir / "comparison_table.csv")
        assert comparison["method"].tolist() == ["pmi"]
        assert not (output_dir / "results" / "verbnet_eval_results.csv").exists()
        assert not (output_dir / "results" / "srl_eval_metrics.json").exists()


# --------------------------------------------------------------------------- #
# 手法が1つも存在しない: エラーで何も書かない
# --------------------------------------------------------------------------- #


class TestNoAvailableMethods:
    def test_raises_and_writes_nothing(self, tmp_path: Path) -> None:
        splits_dir = tmp_path / "splits"
        predictions_dir = tmp_path / "predictions"
        predictions_dir.mkdir(parents=True)
        output_dir = tmp_path / "out"
        _write_split(splits_dir, "eval", _make_eval_input(), _make_eval_gt())
        # 予測ファイルを一切書かない

        with pytest.raises(ValueError):
            main(
                _argv(
                    splits_dir=splits_dir,
                    predictions_dir=predictions_dir,
                    output_dir=output_dir,
                    methods=["pmi", "verbnet"],
                )
            )

        assert not (output_dir / "results").exists()
        assert not (output_dir / "comparison_table.csv").exists()
        assert not (output_dir / "comparison_table.md").exists()


# --------------------------------------------------------------------------- #
# 行数・順序不一致: エラーで何も書かない
# --------------------------------------------------------------------------- #


class TestRowMismatch:
    def test_row_count_mismatch_raises_and_writes_nothing(self, tmp_path: Path) -> None:
        splits_dir = tmp_path / "splits"
        predictions_dir = tmp_path / "predictions"
        output_dir = tmp_path / "out"
        _write_split(splits_dir, "eval", _make_eval_input(), _make_eval_gt())
        short_predictions = _make_predictions(["A", "B", "B", "C"]).iloc[:-1]
        _write_predictions(predictions_dir, "pmi", "eval", short_predictions)

        with pytest.raises(ValueError):
            main(_argv(splits_dir=splits_dir, predictions_dir=predictions_dir, output_dir=output_dir, methods=["pmi"]))

        assert not (output_dir / "results").exists()
        assert not (output_dir / "comparison_table.csv").exists()

    def test_row_order_mismatch_raises_and_writes_nothing(self, tmp_path: Path) -> None:
        splits_dir = tmp_path / "splits"
        predictions_dir = tmp_path / "predictions"
        output_dir = tmp_path / "out"
        _write_split(splits_dir, "eval", _make_eval_input(), _make_eval_gt())
        shuffled_predictions = _make_predictions(["A", "B", "B", "C"]).iloc[::-1].reset_index(drop=True)
        _write_predictions(predictions_dir, "pmi", "eval", shuffled_predictions)

        with pytest.raises(ValueError):
            main(_argv(splits_dir=splits_dir, predictions_dir=predictions_dir, output_dir=output_dir, methods=["pmi"]))

        assert not (output_dir / "results").exists()

    def test_one_method_mismatch_writes_nothing_even_if_other_methods_are_fine(self, tmp_path: Path) -> None:
        """全手法を検証してから書き出すため、1手法の不整合で全体が失敗し、何も書かれない。"""
        splits_dir = tmp_path / "splits"
        predictions_dir = tmp_path / "predictions"
        output_dir = tmp_path / "out"
        _write_split(splits_dir, "eval", _make_eval_input(), _make_eval_gt())
        _write_predictions(predictions_dir, "pmi", "eval", _make_predictions(["A", "B", "B", "C"]))
        short_predictions = _make_predictions(["A", "B", "B", "C"]).iloc[:-1]
        _write_predictions(predictions_dir, "verbnet", "eval", short_predictions)

        with pytest.raises(ValueError):
            main(
                _argv(
                    splits_dir=splits_dir,
                    predictions_dir=predictions_dir,
                    output_dir=output_dir,
                    methods=["pmi", "verbnet"],
                )
            )

        assert not (output_dir / "results").exists()


# --------------------------------------------------------------------------- #
# val は一切読まない
# --------------------------------------------------------------------------- #


class TestNeverReadsValFiles:
    def test_succeeds_despite_garbage_val_files(self, tmp_path: Path) -> None:
        splits_dir = tmp_path / "splits"
        predictions_dir = tmp_path / "predictions"
        output_dir = tmp_path / "out"
        _write_split(splits_dir, "eval", _make_eval_input(), _make_eval_gt())
        _write_predictions(predictions_dir, "pmi", "eval", _make_predictions(["A", "B", "B", "C"]))

        (splits_dir / "val_input.csv").write_text("this is not, a valid\ncsv{{{\n***")
        (splits_dir / "val_gt.csv").write_text("also not valid\n???,,,")
        (predictions_dir / "pmi_val.csv").write_text("garbage\n***,,,")

        # val ファイルを読めば ParserError 等になるはずだが、そうならず完走することを確認する。
        main(_argv(splits_dir=splits_dir, predictions_dir=predictions_dir, output_dir=output_dir, methods=["pmi"]))

        assert (output_dir / "comparison_table.csv").is_file()

    def test_read_csv_never_called_with_val_only_paths(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        splits_dir = tmp_path / "splits"
        predictions_dir = tmp_path / "predictions"
        output_dir = tmp_path / "out"
        _write_split(splits_dir, "eval", _make_eval_input(), _make_eval_gt())
        _write_predictions(predictions_dir, "pmi", "eval", _make_predictions(["A", "B", "B", "C"]))
        (splits_dir / "val_input.csv").write_text("verb\nrely\n")
        (splits_dir / "val_gt.csv").write_text("_row_idx,gt_construction\n0,v\n")
        (predictions_dir / "pmi_val.csv").write_text("verb\nrely\n")

        forbidden_paths = {
            (splits_dir / "val_input.csv").resolve(),
            (splits_dir / "val_gt.csv").resolve(),
            (predictions_dir / "pmi_val.csv").resolve(),
        }

        original_read_csv = pd.read_csv

        def _checked_read_csv(filepath_or_buffer, *args, **kwargs):  # type: ignore[no-untyped-def]
            if isinstance(filepath_or_buffer, (str, Path)):
                resolved = Path(filepath_or_buffer).resolve()
                assert resolved not in forbidden_paths, f"val ファイルを読み込もうとしました: {resolved}"
            return original_read_csv(filepath_or_buffer, *args, **kwargs)

        monkeypatch.setattr(pd, "read_csv", _checked_read_csv)

        main(_argv(splits_dir=splits_dir, predictions_dir=predictions_dir, output_dir=output_dir, methods=["pmi"]))

        assert (output_dir / "comparison_table.csv").is_file()


# --------------------------------------------------------------------------- #
# eval GT が無い場合
# --------------------------------------------------------------------------- #


class TestMissingEvalFiles:
    def test_missing_eval_gt_raises_file_not_found_naming_file(self, tmp_path: Path) -> None:
        splits_dir = tmp_path / "splits"
        predictions_dir = tmp_path / "predictions"
        output_dir = tmp_path / "out"
        _write_split(splits_dir, "eval", _make_eval_input())  # GT を書かない
        _write_predictions(predictions_dir, "pmi", "eval", _make_predictions(["A", "B", "B", "C"]))

        with pytest.raises(FileNotFoundError, match="eval_gt.csv"):
            main(_argv(splits_dir=splits_dir, predictions_dir=predictions_dir, output_dir=output_dir, methods=["pmi"]))

    def test_missing_eval_input_raises_file_not_found_naming_file(self, tmp_path: Path) -> None:
        splits_dir = tmp_path / "splits"
        splits_dir.mkdir(parents=True)
        predictions_dir = tmp_path / "predictions"
        output_dir = tmp_path / "out"
        _make_eval_gt().to_csv(splits_dir / "eval_gt.csv", index=False)  # input を書かない

        with pytest.raises(FileNotFoundError, match="eval_input.csv"):
            main(_argv(splits_dir=splits_dir, predictions_dir=predictions_dir, output_dir=output_dir, methods=["pmi"]))

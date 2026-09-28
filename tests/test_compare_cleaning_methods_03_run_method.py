"""scripts/compare_cleaning_methods/03_run_method.py のユニットテスト。

pmi は実際の `build_pipeline`/`PmiOblCorrector` を使ってエンドツーエンドで検証する（重い
依存を必要としない）。verbnet/srl/llm はスクリプトの名前空間上の `build_pipeline` と
`check_ollama` を patch し、SRL モデルのロード・nltk コーパス参照・Ollama への実通信を
一切発生させずに、スクリプト側の分岐（設定の組み立て・実行条件の記録・疎通確認）だけを
検証する。
"""

from __future__ import annotations

import importlib.util
import json
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest

_MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "compare_cleaning_methods" / "03_run_method.py"
_spec = importlib.util.spec_from_file_location("compare_cleaning_methods_run_method", _MODULE_PATH)
_run_method_module = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_run_method_module)

main = _run_method_module.main
run_method = _run_method_module.run_method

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


def _make_split_input() -> pd.DataFrame:
    """4行: PMI で除去される obl、PMI で保持される obl、PMI 参照不可の obl、obl を含まない行。

    列の形式は data/processed/llm_training/val_input.csv と同じ（tokens/token_ids/
    sentence_tokens/sentence_token_ids は Python リテラルの文字列表現）。
    """
    return pd.DataFrame(
        [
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
        ],
        columns=_SPLIT_INPUT_COLUMNS,
    )


def _make_pmi_table() -> pd.DataFrame:
    """rely-on は閾値2.0未満、depend-on は閾値2.0以上。agree-with はテーブルに存在しない。"""
    return pd.DataFrame(
        [
            {
                "verb": "rely",
                "preposition": "on",
                "verb_preposition_frequency": 3,
                "verb_frequency": 4,
                "preposition_frequency": 5,
                "n_tokens": 6,
                "pmi": 1.5,
            },
            {
                "verb": "depend",
                "preposition": "on",
                "verb_preposition_frequency": 2,
                "verb_frequency": 2,
                "preposition_frequency": 5,
                "n_tokens": 6,
                "pmi": 3.0,
            },
        ],
        columns=_PMI_TABLE_COLUMNS,
    )


def _write_split_input(splits_dir: Path, split: str, df: pd.DataFrame) -> Path:
    splits_dir.mkdir(parents=True, exist_ok=True)
    path = splits_dir / f"{split}_input.csv"
    df.to_csv(path, index=False)
    return path


def _write_pmi_table(pmi_table_path: Path, df: pd.DataFrame) -> Path:
    pmi_table_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(pmi_table_path, index=False)
    return pmi_table_path


def _write_selected_threshold(path: Path, threshold: float) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"threshold": threshold}))
    return path


def _argv(
    *,
    method: str,
    split: str,
    splits_dir: Path,
    output_dir: Path,
    threshold: float | None = None,
    pmi_table: Path | None = None,
    selected_threshold: Path | None = None,
) -> list[str]:
    args = [
        "--method",
        method,
        "--split",
        split,
        "--splits-dir",
        str(splits_dir),
        "--output-dir",
        str(output_dir),
    ]
    if threshold is not None:
        args += ["--threshold", str(threshold)]
    if pmi_table is not None:
        args += ["--pmi-table", str(pmi_table)]
    if selected_threshold is not None:
        args += ["--selected-threshold", str(selected_threshold)]
    return args


def _no_temp_files_left(output_dir: Path) -> bool:
    return not any(p.name.startswith(".") for p in output_dir.glob(".*"))


# --------------------------------------------------------------------------- #
# pmi: エンドツーエンド（実の build_pipeline / PmiOblCorrector を使用）
# --------------------------------------------------------------------------- #


class TestPmiEndToEnd:
    def test_threshold_from_cli(self, tmp_path: Path) -> None:
        splits_dir = tmp_path / "splits"
        pmi_table_path = tmp_path / "pmi" / "verb_preposition_pmi.csv"
        output_dir = tmp_path / "predictions"
        _write_split_input(splits_dir, "val", _make_split_input())
        _write_pmi_table(pmi_table_path, _make_pmi_table())

        main(
            _argv(
                method="pmi",
                split="val",
                splits_dir=splits_dir,
                output_dir=output_dir,
                threshold=2.0,
                pmi_table=pmi_table_path,
            )
        )

        output_csv = output_dir / "pmi_val.csv"
        conditions_json = output_dir / "pmi_val_conditions.json"
        assert output_csv.is_file()
        assert conditions_json.is_file()

        result = pd.read_csv(output_csv)
        by_verb = dict(zip(result["verb"], result["construction"]))
        assert by_verb["rely"] == "v"  # 1.5 < 2.0 -> removed
        assert by_verb["depend"] == "v-obl[on]"  # 3.0 >= 2.0 -> kept
        assert by_verb["agree"] == "v-obl[with]"  # lookup 不可 -> kept
        assert by_verb["suppose"] == "v-comp[to-inf]"  # obl なし -> 不変

        conditions = json.loads(conditions_json.read_text())
        assert conditions["method"] == "pmi"
        assert conditions["split"] == "val"
        assert conditions["input_path"] == str(splits_dir / "val_input.csv")
        assert conditions["n_rows"] == 4
        assert conditions["pmi_threshold"] == 2.0
        assert conditions["threshold_source"] == "cli"
        assert conditions["pmi_table"] == str(pmi_table_path)
        datetime.fromisoformat(conditions["created_at"])

    def test_coverage_in_conditions_json(self, tmp_path: Path) -> None:
        splits_dir = tmp_path / "splits"
        pmi_table_path = tmp_path / "pmi" / "verb_preposition_pmi.csv"
        output_dir = tmp_path / "predictions"
        _write_split_input(splits_dir, "val", _make_split_input())
        _write_pmi_table(pmi_table_path, _make_pmi_table())

        main(
            _argv(
                method="pmi",
                split="val",
                splits_dir=splits_dir,
                output_dir=output_dir,
                threshold=2.0,
                pmi_table=pmi_table_path,
            )
        )

        conditions = json.loads((output_dir / "pmi_val_conditions.json").read_text())
        coverage = conditions["coverage"]
        # obl を含む行は rely/on, depend/on, agree/with の3行。
        assert coverage["n_obl_rows"] == 3
        assert coverage["n_rows_all_resolved"] == 2  # rely/on, depend/on
        assert coverage["n_rows_with_unresolved"] == 1  # agree/with

    def test_threshold_from_selected_threshold_json(self, tmp_path: Path) -> None:
        splits_dir = tmp_path / "splits"
        pmi_table_path = tmp_path / "pmi" / "verb_preposition_pmi.csv"
        selected_threshold_path = tmp_path / "pmi_threshold" / "selected_threshold.json"
        output_dir = tmp_path / "predictions"
        _write_split_input(splits_dir, "eval", _make_split_input())
        _write_pmi_table(pmi_table_path, _make_pmi_table())
        _write_selected_threshold(selected_threshold_path, 2.0)

        main(
            _argv(
                method="pmi",
                split="eval",
                splits_dir=splits_dir,
                output_dir=output_dir,
                pmi_table=pmi_table_path,
                selected_threshold=selected_threshold_path,
            )
        )

        conditions = json.loads((output_dir / "pmi_eval_conditions.json").read_text())
        assert conditions["pmi_threshold"] == 2.0
        assert conditions["threshold_source"] == "selected_threshold.json"

        result = pd.read_csv(output_dir / "pmi_eval.csv")
        by_verb = dict(zip(result["verb"], result["construction"]))
        assert by_verb["rely"] == "v"
        assert by_verb["depend"] == "v-obl[on]"

    def test_stops_when_neither_threshold_nor_selected_threshold_given(self, tmp_path: Path) -> None:
        splits_dir = tmp_path / "splits"
        pmi_table_path = tmp_path / "pmi" / "verb_preposition_pmi.csv"
        selected_threshold_path = tmp_path / "pmi_threshold" / "selected_threshold.json"  # 存在しない
        output_dir = tmp_path / "predictions"
        _write_split_input(splits_dir, "eval", _make_split_input())
        _write_pmi_table(pmi_table_path, _make_pmi_table())

        with pytest.raises((FileNotFoundError, ValueError)):
            main(
                _argv(
                    method="pmi",
                    split="eval",
                    splits_dir=splits_dir,
                    output_dir=output_dir,
                    pmi_table=pmi_table_path,
                    selected_threshold=selected_threshold_path,
                )
            )

        assert not (output_dir / "pmi_eval.csv").exists()
        assert not (output_dir / "pmi_eval_conditions.json").exists()

    def test_missing_pmi_table_raises_file_not_found_naming_file(self, tmp_path: Path) -> None:
        splits_dir = tmp_path / "splits"
        pmi_table_path = tmp_path / "pmi" / "verb_preposition_pmi.csv"  # 存在しない
        output_dir = tmp_path / "predictions"
        _write_split_input(splits_dir, "val", _make_split_input())

        with pytest.raises(FileNotFoundError, match="verb_preposition_pmi.csv"):
            main(
                _argv(
                    method="pmi",
                    split="val",
                    splits_dir=splits_dir,
                    output_dir=output_dir,
                    threshold=2.0,
                    pmi_table=pmi_table_path,
                )
            )

        assert not (output_dir / "pmi_val.csv").exists()

    def test_missing_split_input_raises_file_not_found_naming_file(self, tmp_path: Path) -> None:
        splits_dir = tmp_path / "splits"  # 空
        splits_dir.mkdir(parents=True)
        pmi_table_path = tmp_path / "pmi" / "verb_preposition_pmi.csv"
        output_dir = tmp_path / "predictions"
        _write_pmi_table(pmi_table_path, _make_pmi_table())

        with pytest.raises(FileNotFoundError, match="val_input.csv"):
            main(
                _argv(
                    method="pmi",
                    split="val",
                    splits_dir=splits_dir,
                    output_dir=output_dir,
                    threshold=2.0,
                    pmi_table=pmi_table_path,
                )
            )

        assert not output_dir.exists()

    def test_row_order_and_count_preserved(self, tmp_path: Path) -> None:
        splits_dir = tmp_path / "splits"
        pmi_table_path = tmp_path / "pmi" / "verb_preposition_pmi.csv"
        output_dir = tmp_path / "predictions"
        split_input = _make_split_input()
        _write_split_input(splits_dir, "val", split_input)
        _write_pmi_table(pmi_table_path, _make_pmi_table())

        main(
            _argv(
                method="pmi",
                split="val",
                splits_dir=splits_dir,
                output_dir=output_dir,
                threshold=2.0,
                pmi_table=pmi_table_path,
            )
        )

        result = pd.read_csv(output_dir / "pmi_val.csv")
        assert len(result) == len(split_input)
        assert result["verb"].tolist() == split_input["verb"].tolist()
        assert result["sentence"].tolist() == split_input["sentence"].tolist()

    def test_overwrite_on_rerun(self, tmp_path: Path) -> None:
        splits_dir = tmp_path / "splits"
        pmi_table_path = tmp_path / "pmi" / "verb_preposition_pmi.csv"
        output_dir = tmp_path / "predictions"
        _write_split_input(splits_dir, "val", _make_split_input())
        _write_pmi_table(pmi_table_path, _make_pmi_table())

        main(
            _argv(
                method="pmi",
                split="val",
                splits_dir=splits_dir,
                output_dir=output_dir,
                threshold=2.0,
                pmi_table=pmi_table_path,
            )
        )
        first = pd.read_csv(output_dir / "pmi_val.csv")
        assert dict(zip(first["verb"], first["construction"]))["depend"] == "v-obl[on]"

        # 閾値を上げて再実行すると depend-on も除去され、内容が上書きされる。
        main(
            _argv(
                method="pmi",
                split="val",
                splits_dir=splits_dir,
                output_dir=output_dir,
                threshold=10.0,
                pmi_table=pmi_table_path,
            )
        )
        second = pd.read_csv(output_dir / "pmi_val.csv")
        assert dict(zip(second["verb"], second["construction"]))["depend"] == "v"

        assert len(list(output_dir.glob("pmi_val*.csv"))) == 1
        assert len(list(output_dir.glob("pmi_val*.json"))) == 1
        assert _no_temp_files_left(output_dir)

        second_conditions = json.loads((output_dir / "pmi_val_conditions.json").read_text())
        assert second_conditions["pmi_threshold"] == 10.0


# --------------------------------------------------------------------------- #
# verbnet / srl / llm: build_pipeline / check_ollama を script 名前空間で patch
# --------------------------------------------------------------------------- #


class _FakePipeline:
    """`pipeline.correct(input_path, output_path)` を模した、行を一切変更しない偽 corrector。"""

    def __init__(self) -> None:
        self.correct_calls: list[tuple[Path, Path]] = []

    def correct(self, input_path: Path, output_path: Path) -> pd.DataFrame:
        self.correct_calls.append((input_path, output_path))
        df = pd.read_csv(input_path)
        df["is_correct"] = 1
        df["is_fixed"] = 0
        df.to_csv(output_path, index=False)
        return df


class TestVerbnetMocked:
    def test_uses_build_pipeline_and_writes_predictions(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        splits_dir = tmp_path / "splits"
        output_dir = tmp_path / "predictions"
        split_input = _make_split_input()
        _write_split_input(splits_dir, "eval", split_input)

        fake_pipeline = _FakePipeline()
        mock_build_pipeline = MagicMock(return_value=fake_pipeline)
        monkeypatch.setattr(_run_method_module, "build_pipeline", mock_build_pipeline)

        main(
            _argv(
                method="verbnet",
                split="eval",
                splits_dir=splits_dir,
                output_dir=output_dir,
            )
        )

        mock_build_pipeline.assert_called_once()
        assert mock_build_pipeline.call_args.args[0] == "verbnet"
        assert len(fake_pipeline.correct_calls) == 1

        output_csv = output_dir / "verbnet_eval.csv"
        assert output_csv.is_file()
        result = pd.read_csv(output_csv)
        assert len(result) == len(split_input)

        conditions = json.loads((output_dir / "verbnet_eval_conditions.json").read_text())
        assert conditions["method"] == "verbnet"
        assert conditions["split"] == "eval"
        assert conditions["n_rows"] == len(split_input)
        assert "pmi_threshold" not in conditions
        assert "llm_model" not in conditions
        assert "srl_model" not in conditions

    def test_row_count_mismatch_raises_and_writes_nothing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        splits_dir = tmp_path / "splits"
        output_dir = tmp_path / "predictions"
        split_input = _make_split_input()
        _write_split_input(splits_dir, "eval", split_input)

        class _BrokenPipeline:
            def correct(self, input_path: Path, output_path: Path) -> pd.DataFrame:
                df = pd.read_csv(input_path).iloc[:-1]  # 1行減らす
                df["is_correct"] = 1
                df["is_fixed"] = 0
                df.to_csv(output_path, index=False)
                return df

        monkeypatch.setattr(_run_method_module, "build_pipeline", MagicMock(return_value=_BrokenPipeline()))

        with pytest.raises(RuntimeError):
            main(
                _argv(
                    method="verbnet",
                    split="eval",
                    splits_dir=splits_dir,
                    output_dir=output_dir,
                )
            )

        assert not (output_dir / "verbnet_eval.csv").exists()
        assert not (output_dir / "verbnet_eval_conditions.json").exists()
        assert _no_temp_files_left(output_dir)


class TestSrlMocked:
    def test_records_srl_model_in_conditions(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        splits_dir = tmp_path / "splits"
        output_dir = tmp_path / "predictions"
        _write_split_input(splits_dir, "eval", _make_split_input())

        fake_pipeline = _FakePipeline()
        monkeypatch.setattr(_run_method_module, "build_pipeline", MagicMock(return_value=fake_pipeline))

        main(
            _argv(
                method="srl",
                split="eval",
                splits_dir=splits_dir,
                output_dir=output_dir,
            )
        )

        conditions = json.loads((output_dir / "srl_eval_conditions.json").read_text())
        assert conditions["srl_model"] == "dannashao/bert-base-uncased-finetuned-advanced-srl_arg"
        assert "pmi_threshold" not in conditions
        assert "llm_model" not in conditions


class TestLlmMocked:
    def test_stops_on_connection_error_without_writing_predictions(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        splits_dir = tmp_path / "splits"
        output_dir = tmp_path / "predictions"
        _write_split_input(splits_dir, "eval", _make_split_input())

        mock_check_ollama = MagicMock(
            side_effect=ConnectionError("Ollama サーバ (http://localhost:11434) に接続できません")
        )
        mock_build_pipeline = MagicMock()
        monkeypatch.setattr(_run_method_module, "check_ollama", mock_check_ollama)
        monkeypatch.setattr(_run_method_module, "build_pipeline", mock_build_pipeline)

        with pytest.raises(ConnectionError):
            main(
                _argv(
                    method="llm",
                    split="eval",
                    splits_dir=splits_dir,
                    output_dir=output_dir,
                )
            )

        mock_check_ollama.assert_called_once()
        mock_build_pipeline.assert_not_called()
        assert not (output_dir / "llm_eval.csv").exists()
        assert not (output_dir / "llm_eval_conditions.json").exists()

    def test_success_checks_ollama_and_records_model_and_url(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        splits_dir = tmp_path / "splits"
        output_dir = tmp_path / "predictions"
        _write_split_input(splits_dir, "eval", _make_split_input())

        mock_check_ollama = MagicMock(return_value=None)
        fake_pipeline = _FakePipeline()
        monkeypatch.setattr(_run_method_module, "check_ollama", mock_check_ollama)
        monkeypatch.setattr(_run_method_module, "build_pipeline", MagicMock(return_value=fake_pipeline))

        main(
            _argv(
                method="llm",
                split="eval",
                splits_dir=splits_dir,
                output_dir=output_dir,
            )
        )

        mock_check_ollama.assert_called_once_with("http://localhost:11434")

        conditions = json.loads((output_dir / "llm_eval_conditions.json").read_text())
        assert conditions["llm_model"] == "qwen3.5:9b"
        assert conditions["ollama_url"] == "http://localhost:11434"


# --------------------------------------------------------------------------- #
# run_method() を直接呼ぶテスト（main() の CLI 経路以外の確認）
# --------------------------------------------------------------------------- #


class TestRunMethodReturnValue:
    def test_returns_output_and_conditions_paths(self, tmp_path: Path) -> None:
        splits_dir = tmp_path / "splits"
        pmi_table_path = tmp_path / "pmi" / "verb_preposition_pmi.csv"
        selected_threshold_path = tmp_path / "pmi_threshold" / "selected_threshold.json"
        output_dir = tmp_path / "predictions"
        _write_split_input(splits_dir, "val", _make_split_input())
        _write_pmi_table(pmi_table_path, _make_pmi_table())

        output_csv_path, conditions_json_path = run_method(
            "pmi",
            "val",
            threshold=2.0,
            pmi_table_path=pmi_table_path,
            splits_dir=splits_dir,
            selected_threshold_path=selected_threshold_path,
            output_dir=output_dir,
        )

        assert output_csv_path == output_dir / "pmi_val.csv"
        assert conditions_json_path == output_dir / "pmi_val_conditions.json"
        assert output_csv_path.is_file()
        assert conditions_json_path.is_file()

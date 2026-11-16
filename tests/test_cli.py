"""ヘッドレス CLI の入出力とパイプライン連携のテスト。"""

import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from vsf_freq_counter.cli import main


@pytest.fixture
def mocked_pipeline():
    token_table = pd.DataFrame({"verb": ["eat"], "txt_file": ["a.txt"]})
    freq_table = pd.DataFrame({"verb_construction_frequency": [1]}, index=pd.Index(["eat"], name="verb"))
    with patch("vsf_freq_counter.cli.run_vcat", return_value=(token_table, freq_table)) as run:
        yield run, token_table, freq_table


@pytest.mark.parametrize("device", ["auto", "cpu", "cuda", "cuda:2", "-1", "3", " CPU "])
def test_main_writes_csvs_and_forwards_options(tmp_path: Path, capsys, mocked_pipeline, device: str) -> None:
    run, token_table, freq_table = mocked_pipeline
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    for name in ["b.txt", "a.txt", "ignored.csv"]:
        (input_dir / name).write_text("I eat apples.", encoding="utf-8")
    nested = input_dir / "nested"
    nested.mkdir()
    (nested / "c.txt").write_text("I eat apples.", encoding="utf-8")
    output_dir = tmp_path / "new" / "output"

    def report_progress(files, **kwargs):
        for i, path in enumerate(files, 1):
            kwargs["progress_callback"](i, len(files), path.name)
        return token_table, freq_table

    run.side_effect = report_progress
    assert (
        main(
            [
                "--input-dir",
                str(input_dir),
                "--output-dir",
                str(output_dir),
                "--device",
                device,
                "--min-frequency",
                "2",
                "--normalization-unit",
                "1000",
                "--batch-size",
                "8",
            ]
        )
        == 0
    )

    files = run.call_args.args[0]
    assert files == [input_dir / "a.txt", input_dir / "b.txt"]
    assert run.call_args.kwargs["device"] == device.strip().lower()
    assert run.call_args.kwargs["min_frequency"] == 2
    assert run.call_args.kwargs["normalization_unit"] == 1000
    assert run.call_args.kwargs["batch_size"] == 8
    assert "corrector" not in run.call_args.kwargs
    pd.testing.assert_frame_equal(pd.read_csv(output_dir / "token_table.csv"), token_table)
    pd.testing.assert_frame_equal(pd.read_csv(output_dir / "freq_table.csv", index_col=0), freq_table)
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "[1/2] a.txt" in captured.err
    assert "[2/2] b.txt" in captured.err
    assert "2 files" in captured.err
    assert "1 rows" in captured.err
    assert str(output_dir / "token_table.csv") in captured.err
    assert str(output_dir / "freq_table.csv") in captured.err


def test_main_recursive_defaults_and_duplicate_warning(tmp_path: Path, capsys, mocked_pipeline) -> None:
    run, _, _ = mocked_pipeline
    input_dir = tmp_path / "input"
    for folder in [input_dir, input_dir / "nested"]:
        folder.mkdir(exist_ok=True)
        for name in ["b.txt", "a.txt"]:
            (folder / name).write_text("I eat apples.", encoding="utf-8")
    output_dir = tmp_path / "output"
    output_dir.mkdir()

    assert main(["--input-dir", str(input_dir), "--output-dir", str(output_dir), "--recursive"]) == 0

    assert run.call_args.args[0] == sorted(input_dir.glob("**/*.txt"))
    assert len(run.call_args.args[0]) == 4
    assert run.call_args.kwargs["device"] == "auto"
    assert run.call_args.kwargs["min_frequency"] is None
    assert run.call_args.kwargs["normalization_unit"] == 1_000_000
    assert run.call_args.kwargs["batch_size"] == 32
    error = capsys.readouterr().err
    assert "warning" in error.lower()
    assert "a.txt" in error
    assert "b.txt" in error


@pytest.mark.parametrize(("exists", "expected"), [(False, 2), (True, 1)])
def test_main_input_errors(tmp_path: Path, capsys, mocked_pipeline, exists: bool, expected: int) -> None:
    run, _, _ = mocked_pipeline
    input_dir = tmp_path / "input"
    if exists:
        input_dir.mkdir()
        (input_dir / "ignored.csv").write_text("ignored", encoding="utf-8")
    assert main(["--input-dir", str(input_dir), "--output-dir", str(tmp_path / "output")]) == expected
    captured = capsys.readouterr()
    assert "error" in captured.err.lower()
    assert captured.out == ""
    run.assert_not_called()


def test_main_real_pipeline(tmp_path: Path, capsys) -> None:
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    (input_dir / "first.txt").write_text("I want to eat an apple. She decided to go home.", encoding="utf-8")
    (input_dir / "second.txt").write_text("He made me laugh. They enjoy reading books.", encoding="utf-8")
    output_dir = tmp_path / "output"
    fake_pipe = MagicMock(side_effect=lambda sentences, **kwargs: [[] for _ in sentences])

    with patch(
        "vsf_freq_counter.pipeline.verb_construction_correction_modules.llm_error_corrector._build_pipeline",
        return_value=fake_pipe,
    ) as build:
        assert main(["--input-dir", str(input_dir), "--output-dir", str(output_dir), "--device", "cpu"]) == 0

    build.assert_called_once_with("dannashao/bert-base-uncased-finetuned-advanced-srl_arg", -1)
    token_table = pd.read_csv(output_dir / "token_table.csv")
    freq_table = pd.read_csv(output_dir / "freq_table.csv", index_col=0)
    assert set(token_table["txt_file"]) == {"first.txt", "second.txt"}
    assert "delta_p" in freq_table.columns
    assert freq_table["verb_construction_frequency"].sum() == len(token_table)
    error = capsys.readouterr().err
    assert "[1/2] first.txt" in error
    assert "[2/2] second.txt" in error


@pytest.mark.parametrize("device", ["MPS", "gpu", "cuda:x", "-2"])
def test_main_rejects_bad_device(tmp_path: Path, capsys, mocked_pipeline, device: str) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--input-dir", str(tmp_path), "--output-dir", str(tmp_path / "out"), "--device", device])
    assert exc.value.code == 2
    assert "argument --device:" in capsys.readouterr().err
    mocked_pipeline[0].assert_not_called()


@pytest.mark.parametrize("error_type", [ValueError, OSError, RuntimeError, AssertionError])
def test_main_runtime_error(tmp_path: Path, capsys, mocked_pipeline, error_type) -> None:
    (tmp_path / "input.txt").write_text("text", encoding="utf-8")
    mocked_pipeline[0].side_effect = error_type("invalid model configuration")
    assert main(["--input-dir", str(tmp_path), "--output-dir", str(tmp_path / "out")]) == 1
    assert capsys.readouterr().err == "error: invalid model configuration\n"


@pytest.mark.parametrize("error_type", [ValueError, OSError, RuntimeError, AssertionError])
def test_main_debug_reraises_runtime_error(tmp_path: Path, mocked_pipeline, error_type) -> None:
    (tmp_path / "input.txt").write_text("text", encoding="utf-8")
    mocked_pipeline[0].side_effect = error_type("invalid model configuration")
    with pytest.raises(error_type, match="invalid model configuration"):
        main(["--input-dir", str(tmp_path), "--output-dir", str(tmp_path / "out"), "--debug"])


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("--batch-size", "0"), ("--batch-size", "-1"),
        ("--normalization-unit", "0"), ("--normalization-unit", "-1"), ("--min-frequency", "-1"),
    ],
)
def test_main_rejects_invalid_numeric_options(tmp_path: Path, capsys, mocked_pipeline, option, value) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--input-dir", str(tmp_path), "--output-dir", str(tmp_path / "out"), option, value])
    assert exc.value.code == 2
    assert f"argument {option}:" in capsys.readouterr().err
    mocked_pipeline[0].assert_not_called()


def test_main_zero_min_frequency_disables_filter(tmp_path: Path, mocked_pipeline) -> None:
    (tmp_path / "input.txt").write_text("text", encoding="utf-8")
    assert main([
        "--input-dir", str(tmp_path), "--output-dir", str(tmp_path / "out"), "--min-frequency", "0",
    ]) == 0
    assert mocked_pipeline[0].call_args.kwargs["min_frequency"] is None


def test_importing_module_entry_point_does_not_run_cli() -> None:
    import runpy

    with patch("vsf_freq_counter.cli.main") as run:
        runpy.run_module("vsf_freq_counter.__main__", run_name="imported_entry_point")
    run.assert_not_called()


def test_main_output_directory_is_file(tmp_path: Path, capsys, mocked_pipeline) -> None:
    (tmp_path / "input.txt").write_text("text", encoding="utf-8")
    output = tmp_path / "out"
    output.write_text("file", encoding="utf-8")
    assert main(["--input-dir", str(tmp_path), "--output-dir", str(output)]) == 1
    error = capsys.readouterr().err
    assert error.startswith("error: ")
    assert "Traceback" not in error
    mocked_pipeline[0].assert_not_called()


@pytest.mark.parametrize("recursive", [False, True])
def test_main_accepts_uppercase_txt(tmp_path: Path, mocked_pipeline, recursive: bool) -> None:
    folder = tmp_path / "nested" if recursive else tmp_path
    folder.mkdir(exist_ok=True)
    source = folder / "input.TXT"
    source.write_text("text", encoding="utf-8")
    args = ["--input-dir", str(tmp_path), "--output-dir", str(tmp_path / "out")]
    assert main(args + (["--recursive"] if recursive else [])) == 0
    assert mocked_pipeline[0].call_args.args[0] == [source]


def test_module_help_from_other_directory(tmp_path: Path) -> None:
    result = subprocess.run(
        [sys.executable, "-m", "vsf_freq_counter", "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "--input-dir" in result.stdout
    assert "Exit codes" in result.stdout

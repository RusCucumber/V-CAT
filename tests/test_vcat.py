"""ノートブックから抽出した V-CAT パイプラインのテスト。"""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from vsf_freq_counter.pipeline import BasicMultiFileVSFProcessor
from vsf_freq_counter.vcat import TOKEN_TABLE_COLUMNS, build_corrector, build_processor, resolve_device, run_vcat


@pytest.fixture(scope="module")
def processor() -> BasicMultiFileVSFProcessor:
    return build_processor()


@pytest.mark.parametrize("available", [False, True])
@pytest.mark.parametrize("device", [None, "auto", " AUTO "])
def test_resolve_device_auto(device: str | None, available: bool) -> None:
    with patch("torch.cuda.is_available", return_value=available):
        assert resolve_device(device) == (0 if available else -1)


@pytest.mark.parametrize(
    ("device", "expected"),
    [("CPU", -1), (" cuda:2 ", 2), ("cpu", -1), ("cuda", 0), ("cuda:2", 2), (-1, -1), (3, 3), ("-1", -1), ("2", 2)],
)
def test_resolve_device_explicit(device: int | str, expected: int) -> None:
    with patch("torch.cuda.is_available") as is_available:
        assert resolve_device(device) == expected
    is_available.assert_not_called()


@pytest.mark.parametrize("device", ["MPS", "gpu", "cuda:x", "-2", -2, "cuda:-1", "cuda:1.5", 1.5, True, False])
def test_resolve_device_rejects_unsupported(device) -> None:
    with pytest.raises(ValueError, match="Unsupported device"):
        resolve_device(device)


def test_parse_device_auto_does_not_import_torch() -> None:
    import builtins

    from vsf_freq_counter.vcat import parse_device

    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        assert name != "torch"
        return original_import(name, *args, **kwargs)

    with patch("builtins.__import__", side_effect=guarded_import):
        assert parse_device(" AUTO ") == "auto"


def test_build_corrector_configuration() -> None:
    with patch(
        "vsf_freq_counter.pipeline.verb_construction_correction_modules.llm_error_corrector._build_pipeline"
    ) as build:
        corrector = build_corrector(device="cuda:2", batch_size=16)
    build.assert_called_once_with("dannashao/bert-base-uncased-finetuned-advanced-srl_arg", 2)
    assert corrector.llm_error_corrector._config.batch_size == 16


def test_build_processor_uses_injected_constructor() -> None:
    constructor = MagicMock()
    constructor.__bool__.return_value = False
    with patch("vsf_freq_counter.vcat.VerbTypeTaggedVSFConstructor") as build:
        processor = build_processor(vsf_constructor=constructor)
    assert processor.vsf_constructor is constructor
    build.assert_not_called()


@pytest.mark.parametrize("batch_size", [0, -1])
def test_build_corrector_rejects_non_positive_batch_size(batch_size: int) -> None:
    with patch("vsf_freq_counter.vcat.BertSrlCorrector") as build:
        with pytest.raises(ValueError, match="batch_size must be positive"):
            build_corrector(device="cpu", batch_size=batch_size)
    build.assert_not_called()


def test_run_vcat_real_processor(tmp_path: Path, processor: BasicMultiFileVSFProcessor) -> None:
    first = tmp_path / "first.txt"
    second = tmp_path / "second.txt"
    first.write_text("I want to eat an apple. She decided to go home.", encoding="utf-8")
    second.write_text("He made me laugh. They enjoy reading books.", encoding="utf-8")
    callback = MagicMock()
    fake_pipe = MagicMock(side_effect=lambda sentences, **kwargs: [[] for _ in sentences])

    with (
        patch(
            "vsf_freq_counter.pipeline.verb_construction_correction_modules.llm_error_corrector._build_pipeline",
            return_value=fake_pipe,
        ) as build,
        patch("vsf_freq_counter.vcat.build_corrector", wraps=build_corrector) as build_corr,
    ):
        token_table, freq_table = run_vcat(
            [first, str(second)], device=-1, batch_size=7, processor=processor, progress_callback=callback
        )

    build_corr.assert_called_once_with(device=-1, batch_size=7)
    build.assert_called_once_with("dannashao/bert-base-uncased-finetuned-advanced-srl_arg", -1)
    assert list(token_table.columns) == TOKEN_TABLE_COLUMNS
    assert set(token_table["txt_file"]) == {first.name, second.name}
    assert token_table["tokens"].map(type).eq(str).all()
    assert token_table["token_ids"].map(type).eq(str).all()
    assert "delta_p" in freq_table.columns
    assert freq_table["verb_construction_frequency"].sum() == len(token_table)
    assert list(token_table.index) == list(range(len(token_table)))
    assert callback.call_count == 2


def test_run_vcat_injected_components() -> None:
    token_table = pd.DataFrame([dict.fromkeys(TOKEN_TABLE_COLUMNS, "original")])
    cleaned = token_table.assign(
        verb="eat", construction="v-obj", tokens=[["eat", "apple"]], token_ids=[[1, 3]], is_fixed=1
    )
    cleaned.index = [7]
    processor = MagicMock()
    corrector = MagicMock()
    processor.__bool__.return_value = False
    corrector.__bool__.return_value = False
    callback = MagicMock()
    processor.process_files.return_value = (token_table, pd.DataFrame())
    corrector.correct_df.return_value = cleaned
    raw = pd.DataFrame({"verb_construction_frequency": [1]}, index=pd.Index(["eat"], name="verb"))
    processor.freq_table_maker.make_vsf_frequency_table.return_value = raw
    summarized = pd.DataFrame({"verb_construction_frequency": [1]})
    processor.freq_table_summarizer.summarize_vsf_frequency_table.return_value = summarized
    processor.association_calculator.calculate.return_value = summarized.assign(delta_p=0.5)

    with (
        patch("vsf_freq_counter.vcat.build_processor") as build_proc,
        patch("vsf_freq_counter.vcat.build_corrector") as build_corr,
    ):
        result, freq = run_vcat(
            (name for name in ["first.txt", "second.txt"]),
            device="ignored",
            batch_size=7,
            min_frequency=2,
            normalization_unit=100,
            processor=processor,
            corrector=corrector,
            progress_callback=callback,
        )

    build_proc.assert_not_called()
    build_corr.assert_not_called()
    processor.process_files.assert_called_once_with([Path("first.txt"), Path("second.txt")], callback)
    corrector.correct_df.assert_called_once()
    assert corrector.correct_df.call_args.args[0] is token_table
    assert list(result.columns) == TOKEN_TABLE_COLUMNS
    assert result.loc[0, "txt_file"] == "original"
    assert result.loc[0, "tokens"] == "['eat', 'apple']"
    assert result.loc[0, "token_ids"] == "[1, 3]"
    processor.freq_table_maker.make_vsf_frequency_table.assert_called_once_with(["eat"], ["v-obj"])
    pd.testing.assert_frame_equal(
        processor.freq_table_summarizer.summarize_vsf_frequency_table.call_args.args[0][0], raw.reset_index()
    )
    assert processor.association_calculator.calculate.call_args.args[0] is summarized
    assert freq is processor.association_calculator.calculate.return_value


def test_run_vcat_package_export() -> None:
    from vsf_freq_counter import run_vcat as exported

    assert exported is run_vcat

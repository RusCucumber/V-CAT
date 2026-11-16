"""V-CAT の抽出・訂正・頻度集計パイプライン。"""

import re
from collections.abc import Callable, Iterable
from pathlib import Path

import pandas as pd

from vsf_freq_counter.pipeline import (
    BasicMultiFileVSFProcessor,
    BasicVerbConstructionTokenTableBuilder,
    BasicVSFFrequencyTableMaker,
    BasicVSFFrequencyTableSummarizer,
    DeltaPCalculator,
    TxtFileDocumentLoader,
    VerbTypeTaggedVSFConstructor,
    VSFConstructor,
)
from vsf_freq_counter.pipeline.verb_construction_correction_modules.llm_error_corrector import (
    BertSrlConfig,
    BertSrlCorrector,
)
from vsf_freq_counter.pipeline.verb_construction_correction_modules.llm_error_detector import PseudoLLMErrorDetector
from vsf_freq_counter.pipeline.verb_construction_correction_modules.rule_based_corrector import (
    OvertaggedElementRemover,
)
from vsf_freq_counter.pipeline.verb_construction_correction_modules.rule_based_detector import (
    WhitelistOblRuleBasedDetector,
)
from vsf_freq_counter.pipeline.verb_construction_corrector import BasicVerbConstructionCorrector

TOKEN_TABLE_COLUMNS = [
    "verb",
    "construction",
    "tokens",
    "token_ids",
    "sentence",
    "sentence_tokens",
    "sentence_token_ids",
    "txt_file",
]


def build_processor(
    min_frequency: int | None = None,
    normalization_unit: int = 1_000_000,
    vsf_constructor: VSFConstructor | None = None,
) -> BasicMultiFileVSFProcessor:
    """ノートブックと同じ構成の抽出・頻度集計プロセッサを生成する。"""
    return BasicMultiFileVSFProcessor(
        document_loader=TxtFileDocumentLoader(concat_sentences=False),
        vsf_constructor=VerbTypeTaggedVSFConstructor() if vsf_constructor is None else vsf_constructor,
        token_table_builder=BasicVerbConstructionTokenTableBuilder(),
        freq_table_maker=BasicVSFFrequencyTableMaker(
            min_frequency=min_frequency, normalization_unit=normalization_unit
        ),
        freq_table_summarizer=BasicVSFFrequencyTableSummarizer(normalization_unit=normalization_unit),
        association_calculator=DeltaPCalculator(),
    )


def parse_device(device: int | str | None) -> int | str:
    """torch を読み込まずにデバイス指定を検証・正規化する。"""
    normalized = device.strip().lower() if isinstance(device, str) else device
    if normalized is None:
        return "auto"
    if isinstance(normalized, bool):
        raise ValueError(f"Unsupported device {device!r}; use auto, cpu, cuda, cuda:N or an integer")
    if isinstance(normalized, int) and normalized >= -1:
        return normalized
    if isinstance(normalized, str):
        if normalized in {"auto", "cpu", "cuda"}:
            return normalized
        if re.fullmatch(r"[+-]?[0-9]+", normalized) and int(normalized) >= -1:
            return normalized
        if re.fullmatch(r"cuda:[0-9]+", normalized):
            return normalized
    raise ValueError(f"Unsupported device {device!r}; use auto, cpu, cuda, cuda:N or an integer")


def resolve_device(device: int | str | None) -> int:
    """デバイス指定を SRL モデル用の番号に変換する（CPU は -1）。"""
    device = parse_device(device)
    if device == "auto":
        import torch

        return 0 if torch.cuda.is_available() else -1
    if device == "cpu":
        return -1
    if device == "cuda":
        return 0
    if isinstance(device, str) and device.startswith("cuda:"):
        return int(device.split(":", 1)[1])
    return int(device)


def build_corrector(device: int | str | None = None, batch_size: int = 32) -> BasicVerbConstructionCorrector:
    """ルール検出・SRL 訂正・過剰タグ除去を組み合わせた訂正器を生成する。"""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    return BasicVerbConstructionCorrector(
        rule_based_detector=WhitelistOblRuleBasedDetector(),
        llm_error_detector=PseudoLLMErrorDetector(),
        llm_error_corrector=BertSrlCorrector(BertSrlConfig(batch_size=batch_size, device=resolve_device(device))),
        rule_based_corrector=OvertaggedElementRemover(),
    )


def run_vcat(
    txt_files: Iterable[str | Path],
    *,
    device: int | str | None = None,
    batch_size: int = 32,
    min_frequency: int | None = None,
    normalization_unit: int = 1_000_000,
    processor: BasicMultiFileVSFProcessor | None = None,
    corrector: BasicVerbConstructionCorrector | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """テキスト群を解析・訂正し、ファイル名付きトークン表と訂正後の頻度表を返す。

    注入された processor/corrector を優先する。processor を注入した場合は
    min_frequency/normalization_unit、corrector を注入した場合は device/batch_size を無視する。
    """
    if processor is None:
        processor = build_processor(min_frequency, normalization_unit)
    if corrector is None:
        corrector = build_corrector(device=device, batch_size=batch_size)
    token_table, _ = processor.process_files([Path(p) for p in txt_files], progress_callback)
    cleaned = corrector.correct_df(token_table)
    cleaned["tokens"] = cleaned["tokens"].apply(str)
    cleaned["token_ids"] = cleaned["token_ids"].apply(str)
    cleaned = cleaned[TOKEN_TABLE_COLUMNS]

    raw = processor.freq_table_maker.make_vsf_frequency_table(
        cleaned["verb"].tolist(), cleaned["construction"].tolist()
    )
    freq = processor.freq_table_summarizer.summarize_vsf_frequency_table([raw.reset_index()])
    freq = processor.association_calculator.calculate(freq)
    return cleaned.reset_index(drop=True), freq

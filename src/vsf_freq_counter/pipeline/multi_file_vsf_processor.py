from abc import ABCMeta, abstractmethod
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from vsf_freq_counter.pipeline.document_loader import DocumentLoader
from vsf_freq_counter.pipeline.verb_construction_association_calculator import (
    VerbConstructionAssociationMeasureCalculator,
)
from vsf_freq_counter.pipeline.verb_construction_token_table_builder import VerbConstructionTokenTableBuilder
from vsf_freq_counter.pipeline.vsf_constructor import BatchVSFConstructor, VSFConstructor
from vsf_freq_counter.pipeline.vsf_frequency_table_maker import VSFFrequencyTableMaker
from vsf_freq_counter.pipeline.vsf_frequency_table_summarizer import VSFFrequencyTableSummarizer


class MultiFileVSFProcessor(metaclass=ABCMeta):
    @property
    @abstractmethod
    def document_loader(self) -> DocumentLoader:
        raise NotImplementedError

    @property
    @abstractmethod
    def vsf_constructor(self) -> VSFConstructor | BatchVSFConstructor:
        raise NotImplementedError

    @property
    @abstractmethod
    def token_table_builder(self) -> VerbConstructionTokenTableBuilder:
        raise NotImplementedError

    @property
    @abstractmethod
    def freq_table_maker(self) -> VSFFrequencyTableMaker:
        raise NotImplementedError

    @property
    @abstractmethod
    def freq_table_summarizer(self) -> VSFFrequencyTableSummarizer:
        raise NotImplementedError

    @property
    @abstractmethod
    def association_calculator(self) -> VerbConstructionAssociationMeasureCalculator:
        raise NotImplementedError

    @abstractmethod
    def process_folder(
        self,
        folder_path: str | Path,
        progress_callback: Callable[[int, int, str], None] | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        raise NotImplementedError

    @abstractmethod
    def process_files(
        self,
        file_paths: list[str | Path],
        progress_callback: Callable[[int, int, str], None] | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        raise NotImplementedError


class BasicMultiFileVSFProcessor(MultiFileVSFProcessor):
    def __init__(
        self,
        document_loader: DocumentLoader,
        vsf_constructor: VSFConstructor,
        token_table_builder: VerbConstructionTokenTableBuilder,
        freq_table_maker: VSFFrequencyTableMaker,
        freq_table_summarizer: VSFFrequencyTableSummarizer,
        association_calculator: VerbConstructionAssociationMeasureCalculator,
    ) -> None:
        self._document_loader = document_loader
        self._vsf_constructor = vsf_constructor
        self._token_table_builder = token_table_builder
        self._freq_table_maker = freq_table_maker
        self._freq_table_summarizer = freq_table_summarizer
        self._association_calculator = association_calculator

    @property
    def document_loader(self) -> DocumentLoader:
        return self._document_loader

    @property
    def vsf_constructor(self) -> VSFConstructor:
        return self._vsf_constructor

    @property
    def token_table_builder(self) -> VerbConstructionTokenTableBuilder:
        return self._token_table_builder

    @property
    def freq_table_maker(self) -> VSFFrequencyTableMaker:
        return self._freq_table_maker

    @property
    def freq_table_summarizer(self) -> VSFFrequencyTableSummarizer:
        return self._freq_table_summarizer

    @property
    def association_calculator(self) -> VerbConstructionAssociationMeasureCalculator:
        return self._association_calculator

    def _process_txt_files(
        self,
        txt_files: list[Path],
        progress_callback: Callable[[int, int, str], None] | None,
        empty_error_msg: str,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        total_files = len(txt_files)
        token_dfs: list[pd.DataFrame] = []
        freq_dfs: list[pd.DataFrame] = []

        for i, txt_path in enumerate(txt_files):
            doc_list = self._document_loader.load_document(txt_path)

            for doc in doc_list:
                verb_list, vsf_result_list = self._vsf_constructor.construct(doc)

                # 不変条件: Token ライフタイム保証のため、construct() の直後（同一イテレーション内）で
                # vsf_result_list から文字列とトークンを抽出し、build_verb_construction_token_table() を呼ぶ。
                # Token オブジェクトはこのイテレーション外では無効になる可能性がある。
                vsf_string = [item[0] for item in vsf_result_list]
                vsf_tokens = [item[1] for item in vsf_result_list]

                token_df = self._token_table_builder.build_verb_construction_token_table(
                    verb_list, vsf_string, vsf_tokens
                )
                token_df["txt_file"] = txt_path.name
                token_dfs.append(token_df)

                freq_df = self._freq_table_maker.make_vsf_frequency_table(verb_list, vsf_string)
                freq_dfs.append(freq_df.reset_index())

            if progress_callback is not None:
                progress_callback(i + 1, total_files, txt_path.name)

        if len(token_dfs) == 0:
            raise ValueError(empty_error_msg)

        token_table = pd.concat(token_dfs, ignore_index=True)

        if token_table.empty:
            raise ValueError(empty_error_msg)

        freq_table = self._freq_table_summarizer.summarize_vsf_frequency_table(freq_dfs)
        freq_table = self._association_calculator.calculate(freq_table)

        return token_table, freq_table

    def process_folder(
        self,
        folder_path: str | Path,
        progress_callback: Callable[[int, int, str], None] | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Process all .txt files in a folder and return token_table and freq_table.

        Returns:
            token_table (pd.DataFrame): Detailed concordance table.
                columns: verb, construction, tokens, token_ids, sentence,
                         sentence_tokens, sentence_token_ids, txt_file
            freq_table (pd.DataFrame): Aggregated frequency table.
                index:   verb, construction, verb_construction
                columns: verb_frequency, construction_frequency,
                         verb_construction_frequency,
                         normalized_verb_frequency,
                         normalized_construction_frequency,
                         normalized_verb_construction_frequency
        Raises:
            FileNotFoundError: If folder_path does not exist.
            NotADirectoryError: If folder_path is not a directory.
            FileNotFoundError: If no .txt files are found in folder_path.
            ValueError: If no verb constructions are detected after processing.
        """
        folder = Path(folder_path)

        if not folder.exists():
            raise FileNotFoundError(f"Folder not found: {folder}")

        if not folder.is_dir():
            raise NotADirectoryError(f"Not a directory: {folder}")

        txt_files = list(folder.glob("*.txt"))
        if not txt_files:
            raise FileNotFoundError(f"No .txt files found in: {folder}")

        return self._process_txt_files(
            txt_files,
            progress_callback,
            f"No verb constructions were detected in any file under: {folder}",
        )

    def process_files(
        self,
        file_paths: list[str | Path],
        progress_callback: Callable[[int, int, str], None] | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Process an explicit list of .txt files and return token_table and freq_table.

        Returns:
            token_table (pd.DataFrame): Detailed concordance table.
                columns: verb, construction, tokens, token_ids, sentence,
                         sentence_tokens, sentence_token_ids, txt_file
            freq_table (pd.DataFrame): Aggregated frequency table.
                index:   verb, construction, verb_construction
                columns: verb_frequency, construction_frequency,
                         verb_construction_frequency,
                         normalized_verb_frequency,
                         normalized_construction_frequency,
                         normalized_verb_construction_frequency
        Raises:
            ValueError: If file_paths is empty.
            FileNotFoundError: If any path in file_paths does not exist.
            IsADirectoryError: If any path in file_paths is a directory.
            ValueError: If any path in file_paths does not have a .txt suffix.
            ValueError: If no verb constructions are detected after processing.
        """
        if not file_paths:
            raise ValueError("file_paths must not be empty")

        txt_files = [Path(p) for p in file_paths]
        for txt_path in txt_files:
            if not txt_path.exists():
                raise FileNotFoundError(f"File not found: {txt_path}")
            if not txt_path.is_file():
                raise IsADirectoryError(f"Not a file: {txt_path}")
            if txt_path.suffix != ".txt":
                raise ValueError(f"Not a .txt file: {txt_path}")

        return self._process_txt_files(
            txt_files,
            progress_callback,
            "No verb constructions were detected in any of the provided files",
        )


class BatchProcessingMultiFileVSFProcessor(MultiFileVSFProcessor):
    def __init__(
        self,
        document_loader: DocumentLoader,
        vsf_constructor: BatchVSFConstructor,
        token_table_builder: VerbConstructionTokenTableBuilder,
        freq_table_maker: VSFFrequencyTableMaker,
        freq_table_summarizer: VSFFrequencyTableSummarizer,
        association_calculator: VerbConstructionAssociationMeasureCalculator,
    ) -> None:
        self._document_loader = document_loader
        self._vsf_constructor = vsf_constructor
        self._token_table_builder = token_table_builder
        self._freq_table_maker = freq_table_maker
        self._freq_table_summarizer = freq_table_summarizer
        self._association_calculator = association_calculator

    @property
    def document_loader(self) -> DocumentLoader:
        return self._document_loader

    @property
    def vsf_constructor(self) -> BatchVSFConstructor:
        return self._vsf_constructor

    @property
    def token_table_builder(self) -> VerbConstructionTokenTableBuilder:
        return self._token_table_builder

    @property
    def freq_table_maker(self) -> VSFFrequencyTableMaker:
        return self._freq_table_maker

    @property
    def freq_table_summarizer(self) -> VSFFrequencyTableSummarizer:
        return self._freq_table_summarizer

    @property
    def association_calculator(self) -> VerbConstructionAssociationMeasureCalculator:
        return self._association_calculator

    def _process_txt_files(
        self,
        txt_files: list[Path],
        progress_callback: Callable[[int, int, str], None] | None,
        empty_error_msg: str,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        total_files = len(txt_files)
        token_dfs: list[pd.DataFrame] = []
        freq_dfs: list[pd.DataFrame] = []

        for i, txt_path in enumerate(txt_files):
            doc_list = self._document_loader.load_document(txt_path)

            batch_results = self._vsf_constructor.construct_batch(doc_list)

            # per-doc 結果を即座に消費（Token ライフタイム保証）
            for verb_list, vsf_result_list in batch_results:
                vsf_string = [item[0] for item in vsf_result_list]
                vsf_tokens = [item[1] for item in vsf_result_list]

                if len(vsf_string) == 1 and len(vsf_tokens) == 1 and vsf_string[0] is None and vsf_tokens[0] is None:
                    continue

                token_df = self._token_table_builder.build_verb_construction_token_table(
                    verb_list, vsf_string, vsf_tokens
                )
                token_df["txt_file"] = txt_path.name
                token_dfs.append(token_df)

                freq_df = self._freq_table_maker.make_vsf_frequency_table(verb_list, vsf_string)
                freq_dfs.append(freq_df.reset_index())

            if progress_callback is not None:
                progress_callback(i + 1, total_files, txt_path.name)

        if len(token_dfs) == 0:
            raise ValueError(empty_error_msg)

        token_table = pd.concat(token_dfs, ignore_index=True)

        if token_table.empty:
            raise ValueError(empty_error_msg)

        freq_table = self._freq_table_summarizer.summarize_vsf_frequency_table(freq_dfs)
        freq_table = self._association_calculator.calculate(freq_table)

        return token_table, freq_table

    def process_folder(
        self,
        folder_path: str | Path,
        progress_callback: Callable[[int, int, str], None] | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        folder = Path(folder_path)

        if not folder.exists():
            raise FileNotFoundError(f"Folder not found: {folder}")

        if not folder.is_dir():
            raise NotADirectoryError(f"Not a directory: {folder}")

        txt_files = list(folder.glob("*.txt"))
        if not txt_files:
            raise FileNotFoundError(f"No .txt files found in: {folder}")

        return self._process_txt_files(
            txt_files,
            progress_callback,
            f"No verb constructions were detected in any file under: {folder}",
        )

    def process_files(
        self,
        file_paths: list[str | Path],
        progress_callback: Callable[[int, int, str], None] | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        if not file_paths:
            raise ValueError("file_paths must not be empty")

        txt_files = [Path(p) for p in file_paths]
        for txt_path in txt_files:
            if not txt_path.exists():
                raise FileNotFoundError(f"File not found: {txt_path}")
            if not txt_path.is_file():
                raise IsADirectoryError(f"Not a file: {txt_path}")
            if txt_path.suffix != ".txt":
                raise ValueError(f"Not a .txt file: {txt_path}")

        return self._process_txt_files(
            txt_files,
            progress_callback,
            "No verb constructions were detected in any of the provided files",
        )

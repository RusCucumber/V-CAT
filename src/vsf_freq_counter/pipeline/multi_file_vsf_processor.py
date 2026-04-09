from abc import ABCMeta, abstractmethod
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from vsf_freq_counter.pipeline.document_loader import DocumentLoader
from vsf_freq_counter.pipeline.verb_construction_token_table_builder import VerbConstructionTokenTableBuilder
from vsf_freq_counter.pipeline.vsf_constructor import VSFConstructor
from vsf_freq_counter.pipeline.vsf_frequency_table_maker import VSFFrequencyTableMaker
from vsf_freq_counter.pipeline.vsf_frequency_table_summarizer import VSFFrequencyTableSummarizer


class MultiFileVSFProcessor(metaclass=ABCMeta):
    @property
    @abstractmethod
    def document_loader(self) -> DocumentLoader:
        raise NotImplementedError

    @property
    @abstractmethod
    def vsf_constructor(self) -> VSFConstructor:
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
    ) -> None:
        self._document_loader = document_loader
        self._vsf_constructor = vsf_constructor
        self._token_table_builder = token_table_builder
        self._freq_table_maker = freq_table_maker
        self._freq_table_summarizer = freq_table_summarizer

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
            raise ValueError(f"No verb constructions were detected in any file under: {folder}")

        token_table = pd.concat(token_dfs, ignore_index=True)

        if token_table.empty:
            raise ValueError(f"No verb constructions were detected in any file under: {folder}")

        freq_table = self._freq_table_summarizer.summarize_vsf_frequency_table(freq_dfs)

        return token_table, freq_table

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
            ValueError: If no verb constructions are detected after processing.
        """
        if not file_paths:
            raise ValueError("file_paths must not be empty")

        txt_files = [Path(p) for p in file_paths]
        for txt_path in txt_files:
            if not txt_path.exists():
                raise FileNotFoundError(f"File not found: {txt_path}")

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
            raise ValueError("No verb constructions were detected in any of the provided files")

        token_table = pd.concat(token_dfs, ignore_index=True)

        if token_table.empty:
            raise ValueError("No verb constructions were detected in any of the provided files")

        freq_table = self._freq_table_summarizer.summarize_vsf_frequency_table(freq_dfs)

        return token_table, freq_table

from abc import ABCMeta, abstractmethod
from collections.abc import Collection
from typing import Optional

import pandas as pd

from vsf_freq_counter.pipeline.vsf_constructor import (
    RefinedTAASSCVACConstructor,
    VerbTypeTaggedVSFConstructor,
    VSFConstructor,
)
from vsf_freq_counter.pipeline.vsf_frequency_table_maker import BasicVSFFrequencyTableMaker, VSFFrequencyTableMaker


#TODO: creater から builder へと名称を変更
#TODO: document_loader を追加
#TODO: document_loader が文字列のリストを返すことを前提とした仕組みに変更
class VSFFrequencyCorpusBuilder(metaclass=ABCMeta):
    @abstractmethod
    def create_vsf_frequency_corpus(self, doc: str) -> pd.DataFrame:
        raise NotImplementedError

    @property
    @abstractmethod
    def vsf_constructor(self) -> VSFConstructor:
        raise NotImplementedError

    @property
    @abstractmethod
    def vsf_frequency_table_maker(self) -> VSFFrequencyTableMaker:
        raise NotImplementedError

class RefinedTAASSCVACFrequencyCorpusBuilder(VSFFrequencyCorpusBuilder):
    def __init__(
            self,
            verb_xpos_list: Collection[str] = ["VB", "VBD", "VBG", "VBN", "VBP", "VBZ"],
            ineligible_dependency_list: Collection[str] = ["aux", "aux:pass", "nsubj", "nsubj:pass", "iobj", "amod"],
            target_verb_list: Optional[Collection[str]] = None,
            punct_dep_list: Collection[str] = ["punct", "discourse"],
            min_frequency: Optional[int]=1000,
            normalization_unit: Optional[int]=1_000_000
    ) -> None:
        self._vsf_constructor = RefinedTAASSCVACConstructor(
            verb_xpos_list,
            ineligible_dependency_list,
            target_verb_list,
            punct_dep_list
        )
        self._vsf_frequency_table_maker = BasicVSFFrequencyTableMaker(
            min_frequency,
            normalization_unit
        )

    @property
    def vsf_constructor(self) -> VSFConstructor:
        return self._vsf_constructor

    @property
    def vsf_frequency_table_maker(self) -> VSFFrequencyTableMaker:
        return self._vsf_frequency_table_maker

    def create_vsf_frequency_corpus(self, doc: str) -> pd.DataFrame:
        verb_list, vsf_result_list = self.vsf_constructor.construct(doc)
        vsf_string_list: list[str | None] = []

        for item in vsf_result_list:
            vsf_string_list.append(item[0])  # タプルの最初の要素（VSF文字列）を抽出してリストに追加

        df_vsf_frequency_table = self.vsf_frequency_table_maker.make_vsf_frequency_table(verb_list, vsf_string_list)

        return df_vsf_frequency_table

class VerbTypeTaggedVSFFrequencyCorpusBuilder(VSFFrequencyCorpusBuilder):
    def __init__(
            self,
            verb_xpos_list: Collection[str] = ["VB", "VBD", "VBG", "VBN", "VBP", "VBZ"],
            ineligible_dependency_list: Collection[str] = ["aux", "aux:pass", "nsubj", "nsubj:pass", "iobj", "amod"],
            target_verb_list: Optional[Collection[str]] = None,
            punct_dep_list: Collection[str] = ["punct", "discourse"],
            min_frequency: Optional[int]=1000,
            normalization_unit: Optional[int]=1_000_000
    ) -> None:
        self._vsf_constructor = VerbTypeTaggedVSFConstructor(
            verb_xpos_list,
            ineligible_dependency_list,
            target_verb_list,
            punct_dep_list
        )
        self._vsf_frequency_table_maker = BasicVSFFrequencyTableMaker(
            min_frequency,
            normalization_unit
        )

    @property
    def vsf_constructor(self) -> VSFConstructor:
        return self._vsf_constructor

    @property
    def vsf_frequency_table_maker(self) -> VSFFrequencyTableMaker:
        return self._vsf_frequency_table_maker

    def create_vsf_frequency_corpus(self, doc: str) -> pd.DataFrame:
        verb_list, vsf_result_list = self.vsf_constructor.construct(doc)
        vsf_string_list: list[str | None] = []

        for item in vsf_result_list:
            vsf_string_list.append(item[0])  # タプルの最初の要素（VSF文字列）を抽出してリストに追加

        df_vsf_frequency_table = self.vsf_frequency_table_maker.make_vsf_frequency_table(verb_list, vsf_string_list)

        return df_vsf_frequency_table

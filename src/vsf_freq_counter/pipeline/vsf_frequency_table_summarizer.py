from abc import ABCMeta, abstractmethod
from typing import Optional

import pandas as pd


class VSFFrequencyTableSummarizer(metaclass=ABCMeta):
    @abstractmethod
    def summarize_vsf_frequency_table(self, vsf_frequency_table_list: list[pd.DataFrame]) -> pd.DataFrame:
        raise NotImplementedError

class BasicVSFFrequencyTableSummarizer(VSFFrequencyTableSummarizer):
    INDEX = [
        "verb",
        "construction",
        "verb_construction"
    ]

    def __init__(self, normalization_unit: Optional[int]=1_000_000):
        self._normalization_unit = normalization_unit

    @property
    def normalization_unit(self) -> int|None:
        return self._normalization_unit

    def add_vsf_frequency(self, vsf_frequency_table_list: list[pd.DataFrame]) -> pd.DataFrame:
        # 1. verb_construction_frequency 列の合計を計算
        df_concat = pd.concat(vsf_frequency_table_list)
        df_verb_construction_frequency = df_concat.groupby(by=self.INDEX).agg(
            verb_construction_frequency=("verb_construction_frequency", "sum")
        )

        # 2. verb_frequency 列の計算
        ## 2-1. 各 DataFrame から重複した動詞を取り除き，DataFrame を concat する
        df_concat_verb = pd.concat(
            [df.drop_duplicates(subset=["verb"]) for df in vsf_frequency_table_list]
        )
        df_concat_construction = pd.concat(
            [df.drop_duplicates(subset=["construction"]) for df in vsf_frequency_table_list]
        )

        ## 2-2. verb_frequency 列と construction_frequency 列を計算
        df_verb_frequency = df_concat_verb.groupby("verb").agg(
            verb_frequency=("verb_frequency", "sum")
        )

        df_construction_frequency = df_concat_construction.groupby("construction").agg(
            construction_frequency=("construction_frequency", "sum")
        )

        # 3. multiindex に single index を結合して最終的な DataFrame を作成
        df_added_vsf_frequency = df_verb_construction_frequency.merge(
            df_verb_frequency, how="left", left_on="verb", right_index=True
        ).merge(
            df_construction_frequency, how="left", left_on="construction", right_index=True
        ).sort_index()

        column_order = ["verb_frequency", "construction_frequency", "verb_construction_frequency"]
        df_added_vsf_frequency = df_added_vsf_frequency[column_order]

        return df_added_vsf_frequency


    def re_normalize_vsf_frequency(self, df_vsf_frequency: pd.DataFrame) -> pd.DataFrame:
        if df_vsf_frequency.index.names != self.INDEX:
            raise ValueError(f"The index of df_vsf_frequency must be {self.INDEX}.")

        column_mapper = {
            "verb_frequency": "normalized_verb_frequency",
            "construction_frequency": "normalized_construction_frequency",
            "verb_construction_frequency": "normalized_verb_construction_frequency",
        }
        df_normalized_vsf_frequency = df_vsf_frequency.rename(columns=column_mapper)

        if self.normalization_unit is None:
            return df_normalized_vsf_frequency

        n_construction = df_vsf_frequency["verb_construction_frequency"].sum()
        df_normalized_vsf_frequency = (df_normalized_vsf_frequency / n_construction) * self.normalization_unit

        df_vsf_frequency_table = df_vsf_frequency.join(df_normalized_vsf_frequency, how="left")

        return df_vsf_frequency_table

    def summarize_vsf_frequency_table(self, vsf_frequency_table_list: list[pd.DataFrame]) -> pd.DataFrame:
        df_added_vsf_frequency = self.add_vsf_frequency(vsf_frequency_table_list)
        df_summarized_vsf_frequency = self.re_normalize_vsf_frequency(df_added_vsf_frequency)

        return df_summarized_vsf_frequency

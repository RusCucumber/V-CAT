from typing import Optional

import pandas as pd
from spacy.tokens import Token

from vsf_freq_counter.common.value_checker import validate_natural_number


class VSFFrequencyTableGenerator:
    def __init__(self, min_frequency: Optional[int]=1000, normalization_unit: Optional[int]=1_000_000):
        self._min_frequency = None
        self._normalization_unit = None

        if min_frequency is not None:
            validate_natural_number(min_frequency) # type: ignore
            self._min_frequency = min_frequency

        if normalization_unit is not None:
            validate_natural_number(normalization_unit) # type: ignore
            self._normalization_unit = normalization_unit

    @property
    def min_frequency(self) -> int|None:
        return self._min_frequency

    @property
    def normalization_unit(self) -> int|None:
        return self._normalization_unit

    def count_vsf_frequency(self, verb_list: list[Token], vsf_string_list: list[str]) -> pd.DataFrame:
        pass

    def filter_vsf_frequency_by_min(self, df_vsf_frequency: pd.DataFrame) -> pd.DataFrame:
        pass

    def normalize_vsf_frequency(self, df_vsf_frequency: pd.DataFrame) -> pd.DataFrame:
        pass

    def generate_vsf_frequency_table(self, verb_list: list[Token], vsf_string_list: list[str]) -> pd.DataFrame:
        # 入力値の validation

        df_vsf_frequency_raw = self.count_vsf_frequency(verb_list, vsf_string_list)

        df_filtered_vsf_frequency = self.filter_vsf_frequency_by_min(df_vsf_frequency_raw)
        df_normalized_vsf_frequency = self.normalize_vsf_frequency(df_vsf_frequency_raw)

        df_vsf_frequency_table = df_filtered_vsf_frequency.join(df_normalized_vsf_frequency, how="left")

        return df_vsf_frequency_table

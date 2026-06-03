from abc import ABCMeta, abstractmethod
from typing import Optional

import pandas as pd
from spacy.tokens import Token

from vsf_freq_counter.common.value_checker import validate_all_lengths_same, validate_natural_number


class VSFFrequencyTableMaker(metaclass=ABCMeta):
    @abstractmethod
    def make_vsf_frequency_table(
        self, verb_list: list[Token | str], vsf_string_list: list[str | None]
    ) -> pd.DataFrame:
        raise NotImplementedError


class BasicVSFFrequencyTableMaker(VSFFrequencyTableMaker):
    def __init__(self, min_frequency: Optional[int] = 1000, normalization_unit: Optional[int] = 1_000_000):
        self._min_frequency = None
        self._normalization_unit = None

        if min_frequency is not None:
            validate_natural_number(min_frequency)  # type: ignore
            self._min_frequency = min_frequency

        if normalization_unit is not None:
            validate_natural_number(normalization_unit)  # type: ignore
            self._normalization_unit = normalization_unit

    @property
    def min_frequency(self) -> int | None:
        return self._min_frequency

    @property
    def normalization_unit(self) -> int | None:
        return self._normalization_unit

    def preprocess_df_verb_vsf(self, df_verb_vsf: pd.DataFrame) -> pd.DataFrame:
        df_preprocessed = df_verb_vsf.copy()

        mask_non_alphabets = df_preprocessed["verb"].str.contains(r"[^a-zA-Z]", regex=True)

        df_preprocessed = df_preprocessed.loc[~mask_non_alphabets, :]

        df_preprocessed["verb"] = df_preprocessed["verb"].str.lower()
        df_preprocessed["verb_construction"] = df_preprocessed["verb_construction"].str.lower()

        return df_preprocessed

    def count_vsf_frequency(self, verb_list: list[Token | str], vsf_string_list: list[str | None]) -> pd.DataFrame:
        validate_all_lengths_same(verb_list, vsf_string_list)

        if len(verb_list) == 0 or all(s is None for s in vsf_string_list):
            return pd.DataFrame(
                columns=["verb_frequency", "construction_frequency", "verb_construction_frequency"],
                index=pd.MultiIndex.from_tuples([], names=["verb", "construction", "verb_construction"]),
            )

        verb_lemma_list = [verb if isinstance(verb, str) else verb.lemma_ for verb in verb_list]

        df_verb_vsf = (
            pd.DataFrame({"verb": verb_lemma_list, "construction": vsf_string_list})
            .dropna(axis=0)
            .assign(verb_construction=lambda df: df["verb"].astype(str) + "_" + df["construction"].astype(str))
        )

        df_verb_vsf = self.preprocess_df_verb_vsf(df_verb_vsf)

        group_verb_vsf = df_verb_vsf.groupby(by=["verb", "construction", "verb_construction"])  # type: ignore
        df_verb_construction_frequency = group_verb_vsf.agg(verb_construction_frequency=("verb_construction", "count"))

        sr_verb_frequency = df_verb_construction_frequency.groupby("verb")["verb_construction_frequency"].transform(
            "sum"
        )
        sr_verb_frequency = sr_verb_frequency.rename("verb_frequency")

        sr_construction_frequency = df_verb_construction_frequency.groupby("construction")[
            "verb_construction_frequency"
        ].transform("sum")
        sr_construction_frequency = sr_construction_frequency.rename("construction_frequency")

        df_vsf_frequency = df_verb_construction_frequency.join(
            [sr_verb_frequency, sr_construction_frequency], how="left"
        ).sort_values(by=["verb_construction_frequency", "verb_construction"], ascending=[False, True])

        column_order = ["verb_frequency", "construction_frequency", "verb_construction_frequency"]
        df_vsf_frequency = df_vsf_frequency[column_order]

        return df_vsf_frequency

    def filter_by_min_frequency(self, df_vsf_frequency: pd.DataFrame) -> pd.DataFrame:
        if self.min_frequency is None:
            return df_vsf_frequency

        df_filtered_vsf_frequency = df_vsf_frequency.query(f"verb_construction_frequency >= {self.min_frequency}")
        return df_filtered_vsf_frequency

    def normalize_vsf_frequency(self, df_vsf_frequency: pd.DataFrame) -> pd.DataFrame:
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

        return df_normalized_vsf_frequency

    def make_vsf_frequency_table(
        self, verb_list: list[Token | str], vsf_string_list: list[str | None]
    ) -> pd.DataFrame:
        df_vsf_frequency_raw = self.count_vsf_frequency(verb_list, vsf_string_list)

        df_filtered_vsf_frequency = self.filter_by_min_frequency(df_vsf_frequency_raw)
        df_normalized_vsf_frequency = self.normalize_vsf_frequency(df_vsf_frequency_raw)

        df_vsf_frequency_table = df_filtered_vsf_frequency.join(df_normalized_vsf_frequency, how="left")

        return df_vsf_frequency_table

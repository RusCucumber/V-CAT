from abc import ABCMeta, abstractmethod

import pandas as pd


class VerbConstructionAssociationMeasureCalculator(metaclass=ABCMeta):
    @abstractmethod
    def calculate(self, freq_table: pd.DataFrame) -> pd.DataFrame:
        raise NotImplementedError

    def __call__(self, freq_table: pd.DataFrame) -> pd.DataFrame:
        return self.calculate(freq_table)


class DeltaPCalculator(VerbConstructionAssociationMeasureCalculator):
    def calculate(self, freq_table: pd.DataFrame) -> pd.DataFrame:
        required = {"verb_construction_frequency", "verb_frequency", "construction_frequency"}
        missing = required - set(freq_table.columns)
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        result = freq_table.copy()
        n = result["verb_construction_frequency"].sum()

        p_cv = result["verb_construction_frequency"] / result["verb_frequency"]

        # verb_frequency == N → denominator = 0 → replaced with NaN → no exception raised
        denominator = (n - result["verb_frequency"]).replace(0, float("nan"))
        numerator = result["construction_frequency"] - result["verb_construction_frequency"]
        p_cnv = numerator / denominator

        result["delta_p"] = p_cv - p_cnv
        return result

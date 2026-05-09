"""Summarize token table as frequency & delta P tables."""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

import pandas as pd

from vsf_freq_counter.pipeline.verb_construction_association_calculator import DeltaPCalculator
from vsf_freq_counter.pipeline.vsf_frequency_table_maker import BasicVSFFrequencyTableMaker

REPO_ROOT = Path(__file__).parent.parent.parent
DATA_DIR = REPO_ROOT / "data" / "processed" / "extract_verb_construction_from_coca"
CLEANED_TOKEN_TABLE_FILE = DATA_DIR / "coca_sample_cleaned_token_table.csv"
WORDFAMILY_CORPUS_FILE = REPO_ROOT / "data" / "external" / "BNC_COCA_lists.xlsx"
OUTPUT_DIR = DATA_DIR / "verb_construction_lists"


def _search_frequency_band(verb: str, df_coca_bnc_word_family: pd.DataFrame) -> str | None:
    """COCA/BNC Word Family Corpus から動詞の頻度帯を検索する関数。見つからない場合は None を返す。"""
    row = df_coca_bnc_word_family[df_coca_bnc_word_family["Headword "] == verb]

    if not row.empty:
        if len(row) > 1:
            print(f"Warning: Multiple entries found for verb '{verb}' in frequency band table. Using the first one.")

        return row.iloc[0]["List "]

    related_form_regex = rf"(?:^|,\s){re.escape(verb)}\s\(\d+\)(?:,|$)"  # 例: "run (3)"

    mask_related_form = df_coca_bnc_word_family["Related forms"].str.contains(
        related_form_regex,
        regex=True,
        na=False,
    )
    row_related_form = df_coca_bnc_word_family[mask_related_form]

    if not row_related_form.empty:
        if len(row_related_form) > 1:
            print(
                f"Warning: Multiple entries found for verb '{verb}' in related forms of frequency band table. "
                "Using the first one."
            )

        return row_related_form.iloc[0]["List "]

    print(f"Warning: Verb '{verb}' not found in frequency band table.")
    return None


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    frequency_table_maker = BasicVSFFrequencyTableMaker(min_frequency=None, normalization_unit=1_000_000)
    association_calculator = DeltaPCalculator()

    df_full = pd.read_csv(CLEANED_TOKEN_TABLE_FILE)
    df_coca_bnc_word_family = pd.read_excel(WORDFAMILY_CORPUS_FILE, engine="openpyxl")

    output_file = OUTPUT_DIR / "coca_sample_verb_construction_list.csv"
    if not output_file.exists():
        freq_table = frequency_table_maker.make_vsf_frequency_table(
            df_full["verb"].tolist(), df_full["construction"].tolist()
        )
        freq_table = association_calculator.calculate(freq_table)
        freq_table = freq_table.reset_index()

        freq_table["frequency_band"] = freq_table["verb"].apply(
            lambda v: _search_frequency_band(v, df_coca_bnc_word_family)
        )

        freq_table = freq_table.sort_values(
            by=["frequency_band", "verb_frequency", "construction_frequency"], ascending=[True, False, False]
        )

        freq_table.to_csv(output_file, index=False)
        print(f"Saved verb construction list to: {output_file}")
    else:
        print(f"Output file already exists, skipping: {output_file}")

    txt_files = df_full["txt_file"].unique().tolist()

    for txt_file in txt_files:
        output_file = OUTPUT_DIR / f"{Path(txt_file).stem}_verb_construction_list.csv"

        if output_file.exists():
            print(f"Output file already exists, skipping: {output_file}")
            continue

        df_genre = df_full[df_full["txt_file"] == txt_file]
        freq_table = frequency_table_maker.make_vsf_frequency_table(
            df_genre["verb"].tolist(), df_genre["construction"].tolist()
        )
        freq_table = association_calculator.calculate(freq_table)
        freq_table = freq_table.reset_index()

        freq_table["frequency_band"] = freq_table["verb"].apply(
            lambda v: _search_frequency_band(v, df_coca_bnc_word_family)
        )

        freq_table = freq_table.sort_values(
            by=["frequency_band", "verb_frequency", "construction_frequency"], ascending=[True, False, False]
        )
        freq_table.to_csv(output_file, index=False)
        print(f"Saved verb construction list to: {output_file}")


if __name__ == "__main__":
    main()

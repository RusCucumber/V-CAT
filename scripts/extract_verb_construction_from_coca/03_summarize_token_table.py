"""Summarize token table as frequency & delta P tables."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

import pandas as pd

from vsf_freq_counter.pipeline.verb_construction_association_calculator import DeltaPCalculator
from vsf_freq_counter.pipeline.vsf_frequency_table_maker import BasicVSFFrequencyTableMaker

REPO_ROOT = Path(__file__).parent.parent.parent
DATA_DIR = REPO_ROOT / "data" / "processed" / "extract_verb_construction_from_coca"
CLEANED_TOKEN_TABLE_FILE = DATA_DIR / "coca_sample_cleaned_token_table.csv"
OUTPUT_DIR = DATA_DIR / "verb_construction_lists"


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    frequency_table_maker = BasicVSFFrequencyTableMaker(min_frequency=None, normalization_unit=1_000_000)
    association_calculator = DeltaPCalculator()

    df_full = pd.read_csv(CLEANED_TOKEN_TABLE_FILE)

    output_file = OUTPUT_DIR / "coca_sample_verb_construction_list.csv"
    if not output_file.exists():
        freq_table = frequency_table_maker.make_vsf_frequency_table(
            df_full["verb"].tolist(), df_full["construction"].tolist()
        )
        freq_table = association_calculator.calculate(freq_table)

        # TODO: ここに COCA/BNC Word Family Corpus からの frequency-band 情報をマージする処理を入れる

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
        )  # TODO: BasicVSFFrequencyTableMaker は verb_list に list[Token] を要求するため、メソッドを要修正
        freq_table = association_calculator.calculate(freq_table)

        # TODO: ここに COCA/BNC Word Family Corpus からの frequency-band 情報をマージする処理を入れる

        freq_table.to_csv(output_file, index=False)
        print(f"Saved verb construction list to: {output_file}")

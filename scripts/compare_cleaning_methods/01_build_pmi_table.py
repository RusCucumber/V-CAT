"""Build a (verb, preposition) PMI table from an uncleaned COCA token table.

Only the ``verb`` and ``construction`` columns are read. GT (ground truth) files
are never read by this script.
"""

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from vsf_freq_counter.pipeline.verb_construction_association_calculator import (
    VerbPrepositionMutualInformationCalculator,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).parent.parent.parent
DEFAULT_TOKEN_TABLE_FILE = (
    REPO_ROOT / "data" / "processed" / "extract_verb_construction_from_coca" / "coca_sample_uncleaned_token_table.csv"
)
DEFAULT_OUTPUT_FILE = (
    REPO_ROOT / "data" / "processed" / "compare_cleaning_methods" / "pmi" / "verb_preposition_pmi.csv"
)

REQUIRED_COLUMNS = ["verb", "construction"]

OUTPUT_COLUMNS = [
    "verb",
    "preposition",
    "verb_preposition_frequency",
    "verb_frequency",
    "preposition_frequency",
    "n_tokens",
    "pmi",
]


def _validate_token_table(token_table_path: Path) -> None:
    """Raise FileNotFoundError/ValueError naming the missing file or columns, before reading full data."""
    if not token_table_path.is_file():
        raise FileNotFoundError(f"Token table file not found: {token_table_path}")

    header = pd.read_csv(token_table_path, nrows=0)
    missing = [column for column in REQUIRED_COLUMNS if column not in header.columns]
    if missing:
        raise ValueError(f"Missing required columns in {token_table_path}: {', '.join(missing)}")


def _build_verb_construction_freq_table(df_tokens: pd.DataFrame) -> pd.DataFrame:
    """Build the MultiIndex (verb, construction, verb_construction) frequency table.

    Expected by VerbPrepositionMutualInformationCalculator.calculate_verb_preposition_table:
    columns verb_construction_frequency, verb_frequency.
    """
    df = df_tokens.assign(verb_construction=lambda d: d["verb"].astype(str) + "_" + d["construction"].astype(str))

    df_vcf = df.groupby(["verb", "construction", "verb_construction"]).size()
    df_vcf = df_vcf.rename("verb_construction_frequency").to_frame()

    df_vcf["verb_frequency"] = df_vcf.groupby("verb")["verb_construction_frequency"].transform("sum")

    return df_vcf


def build_pmi_table(token_table_path: Path) -> pd.DataFrame:
    _validate_token_table(token_table_path)

    logger.info("Loading token table: %s", token_table_path)
    df_tokens = pd.read_csv(token_table_path, usecols=REQUIRED_COLUMNS)
    logger.info("Loaded %d token rows", len(df_tokens))

    freq_table = _build_verb_construction_freq_table(df_tokens)
    logger.info("Built (verb, construction) frequency table with %d rows", len(freq_table))

    n_tokens = int(freq_table["verb_construction_frequency"].sum())

    calculator = VerbPrepositionMutualInformationCalculator(use_ppmi=False)
    pmi_table = calculator.calculate_verb_preposition_table(freq_table)
    pmi_table["n_tokens"] = n_tokens
    pmi_table = pmi_table[OUTPUT_COLUMNS]
    logger.info("Computed PMI table with %d (verb, preposition) rows", len(pmi_table))

    return pmi_table


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build a (verb, preposition) PMI table from a COCA token table.")
    parser.add_argument("--token-table", type=Path, default=DEFAULT_TOKEN_TABLE_FILE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_FILE)
    args = parser.parse_args(argv)

    pmi_table = build_pmi_table(args.token_table)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pmi_table.to_csv(args.output, index=False)
    logger.info("Saved PMI table to %s", args.output)


if __name__ == "__main__":
    main()

"""Clean verb construction token table by removing redundant verb arguments"""

import logging
import sys
import tempfile
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from vsf_freq_counter.pipeline.verb_construction_correction_modules.llm_error_corrector import (
    BertSrlConfig,
    BertSrlCorrector,
)
from vsf_freq_counter.pipeline.verb_construction_correction_modules.llm_error_detector import PseudoLLMErrorDetector
from vsf_freq_counter.pipeline.verb_construction_correction_modules.rule_based_corrector import (
    OvertaggedElementRemover,
)
from vsf_freq_counter.pipeline.verb_construction_correction_modules.rule_based_detector import (
    WhitelistOblRuleBasedDetector,
)
from vsf_freq_counter.pipeline.verb_construction_corrector import BasicVerbConstructionCorrector

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).parent.parent.parent
DATA_DIR = REPO_ROOT / "data" / "processed" / "extract_verb_construction_from_coca"
UNCLEANED_TOKEN_TABLE_FILE = DATA_DIR / "coca_sample_uncleaned_token_table.csv"
OUTPUT_TOKEN_TABLE_FILE = DATA_DIR / "coca_sample_cleaned_token_table.csv"
CHECKPOINT_FILE = DATA_DIR / "02_checkpoint.txt"


def _load_checkpoint() -> set[str]:
    if not CHECKPOINT_FILE.exists():
        return set()
    return set(CHECKPOINT_FILE.read_text().splitlines())


def _save_checkpoint(txt_file: str) -> None:
    with CHECKPOINT_FILE.open("a") as f:
        f.write(txt_file + "\n")


def main() -> None:
    device = 0 if torch.cuda.is_available() else -1
    if device == 0:
        logger.info("GPU detected: %s", torch.cuda.get_device_name(0))
    else:
        logger.info("No GPU detected, using CPU")

    corrector = BasicVerbConstructionCorrector(
        rule_based_detector=WhitelistOblRuleBasedDetector(),
        llm_error_detector=PseudoLLMErrorDetector(),
        llm_error_corrector=BertSrlCorrector(BertSrlConfig(batch_size=32, device=device)),
        rule_based_corrector=OvertaggedElementRemover(),
    )

    logger.info("Loading uncleaned token table: %s", UNCLEANED_TOKEN_TABLE_FILE)
    df_full = pd.read_csv(UNCLEANED_TOKEN_TABLE_FILE)
    txt_files = df_full["txt_file"].unique().tolist()
    logger.info("Found %d source files in uncleaned table", len(txt_files))

    processed = _load_checkpoint()
    logger.info("Already processed: %d / %d files", len(processed), len(txt_files))

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        for txt_file in txt_files:
            if txt_file in processed:
                logger.info("Skipping (already done): %s", txt_file)
                continue

            logger.info("Processing: %s", txt_file)
            df_chunk = df_full[df_full["txt_file"] == txt_file]

            temp_input = tmp_path / "input.csv"
            temp_output = tmp_path / "output.csv"
            df_chunk.to_csv(temp_input, index=False)

            corrector.correct(temp_input, temp_output)

            df_cleaned = pd.read_csv(temp_output)
            write_header = not OUTPUT_TOKEN_TABLE_FILE.exists()
            df_cleaned.to_csv(OUTPUT_TOKEN_TABLE_FILE, mode="a", header=write_header, index=False)

            _save_checkpoint(txt_file)
            logger.info("Done: %s (%d rows)", txt_file, len(df_cleaned))


if __name__ == "__main__":
    main()

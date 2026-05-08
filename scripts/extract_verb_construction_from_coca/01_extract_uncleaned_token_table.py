"""Extract uncleaned verb construction token table from COCA samples."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from vsf_freq_counter.pipeline.document_loader import COCATxtFileDocumentLoader
from vsf_freq_counter.pipeline.multi_file_vsf_processor import BatchProcessingMultiFileVSFProcessor
from vsf_freq_counter.pipeline.verb_construction_association_calculator import DeltaPCalculator
from vsf_freq_counter.pipeline.verb_construction_token_table_builder import BasicVerbConstructionTokenTableBuilder
from vsf_freq_counter.pipeline.vsf_constructor import BatchProcessingVerbTypeTaggedVSFConstructor
from vsf_freq_counter.pipeline.vsf_frequency_table_maker import BasicVSFFrequencyTableMaker
from vsf_freq_counter.pipeline.vsf_frequency_table_summarizer import BasicVSFFrequencyTableSummarizer

REPO_ROOT = Path(__file__).parent.parent.parent
COCA_DIR = REPO_ROOT / "data" / "external" / "coca-samples-text"
OUTPUT_DIR = REPO_ROOT / "data" / "processed" / "extract_verb_construction_from_coca"
TOKEN_TABLE_FILE = OUTPUT_DIR / "coca_sample_uncleaned_token_table.csv"


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    constructor = BatchProcessingVerbTypeTaggedVSFConstructor(batch_size=128)
    processor = BatchProcessingMultiFileVSFProcessor(
        document_loader=COCATxtFileDocumentLoader(concat_sentences=False, simple_sentence_splitting=True),
        vsf_constructor=constructor,
        token_table_builder=BasicVerbConstructionTokenTableBuilder(),
        freq_table_maker=BasicVSFFrequencyTableMaker(min_frequency=None, normalization_unit=1_000_000),
        freq_table_summarizer=BasicVSFFrequencyTableSummarizer(normalization_unit=1_000_000),
        association_calculator=DeltaPCalculator(),
    )

    def progress(current: int, total: int, filename: str) -> None:
        print(f"  [{current}/{total}] {filename}")

    print("Running pipeline...")
    token_table, _ = processor.process_folder(COCA_DIR, progress_callback=progress)

    token_table.to_csv(TOKEN_TABLE_FILE, index=False)

    print(f"\nSaved {len(token_table)} rows to {TOKEN_TABLE_FILE}")
    print(f"Unique verbs: {token_table['verb'].nunique()}")


if __name__ == "__main__":
    main()

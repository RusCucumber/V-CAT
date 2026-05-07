"""Step 1: Build token table from COCA corpus with target verb filtering."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from vsf_freq_counter.pipeline.document_loader import COCATxtFileDocumentLoader
from vsf_freq_counter.pipeline.multi_file_vsf_processor import BasicMultiFileVSFProcessor
from vsf_freq_counter.pipeline.verb_construction_association_calculator import DeltaPCalculator
from vsf_freq_counter.pipeline.verb_construction_token_table_builder import BasicVerbConstructionTokenTableBuilder
from vsf_freq_counter.pipeline.vsf_constructor import VerbTypeTaggedVSFConstructor
from vsf_freq_counter.pipeline.vsf_frequency_table_maker import BasicVSFFrequencyTableMaker
from vsf_freq_counter.pipeline.vsf_frequency_table_summarizer import BasicVSFFrequencyTableSummarizer

REPO_ROOT = Path(__file__).parent.parent.parent
TARGET_VERB_FILE = REPO_ROOT / "data" / "external" / "target_verb.txt"
COCA_DIR = REPO_ROOT / "data" / "external" / "coca-samples-text"
OUTPUT_DIR = REPO_ROOT / "data" / "processed" / "llm_training"
OUTPUT_FILE = OUTPUT_DIR / "full_token_table.csv"


def main() -> None:
    target_verbs = [v for v in TARGET_VERB_FILE.read_text().splitlines() if v.strip()]
    print(f"Target verbs: {len(target_verbs)}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    constructor = VerbTypeTaggedVSFConstructor(target_verb_list=target_verbs)
    processor = BasicMultiFileVSFProcessor(
        document_loader=COCATxtFileDocumentLoader(max_length=50_000),
        vsf_constructor=constructor,
        token_table_builder=BasicVerbConstructionTokenTableBuilder(),
        freq_table_maker=BasicVSFFrequencyTableMaker(),
        freq_table_summarizer=BasicVSFFrequencyTableSummarizer(),
        association_calculator=DeltaPCalculator(),
    )

    def progress(current: int, total: int, filename: str) -> None:
        print(f"  [{current}/{total}] {filename}")

    print("Running pipeline...")
    token_table, _ = processor.process_folder(COCA_DIR, progress_callback=progress)

    token_table.to_csv(OUTPUT_FILE, index=False)
    print(f"\nSaved {len(token_table)} rows to {OUTPUT_FILE}")

    coverage = token_table["verb"].nunique()
    print(f"Verb coverage: {coverage} / {len(target_verbs)}")

    missing = set(target_verbs) - set(token_table["verb"].unique())
    if missing:
        print(f"Missing verbs ({len(missing)}): {sorted(missing)}")

    counts = token_table.groupby("verb").size().sort_values()
    print(f"\nSample count per verb (min/median/max): {counts.min()} / {int(counts.median())} / {counts.max()}")


if __name__ == "__main__":
    main()

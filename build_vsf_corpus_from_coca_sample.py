from pathlib import Path
from typing import Generator
import pandas as pd
from tqdm import tqdm

from vsf_freq_counter.vsf_frequency_corpus_builder import VerbTypeTaggedVSFFrequencyCorpusBuilder
from vsf_freq_counter.pipeline.document_loader import COCATxtFileDocumentLoader

RAW_DATA_DIR = Path(__file__).parent / "data/raw/"
PROCESSED_DATA_DIR = Path(__file__).parent / "data/processed/"

def coca_sample_text_path_generator() -> Generator[Path, None, None]:
    for file_path in RAW_DATA_DIR.glob("Coca Samples Text/*.txt"):
        yield file_path

def summarize_df_vsf_frequency_list(
        df_vsf_frequency_list: list[pd.DataFrame], 
        builder: VerbTypeTaggedVSFFrequencyCorpusBuilder
) -> pd.DataFrame:
    df_vsf_frequency_concat = pd.concat(df_vsf_frequency_list, axis=0)

    df_vsf_frequency_summary = df_vsf_frequency_concat.groupby(
        by=["verb", "construction", "verb_construction"]
    ).sum()

    frequency_columns = [
        "verb_frequency", 
        "construction_frequency", 
        "verb_construction_frequency"
    ]
    df_vsf_frequency_summary = df_vsf_frequency_summary.loc[:, frequency_columns]

    df_vsf_normalized_frequency_summary = builder.vsf_frequency_table_maker.normalize_vsf_frequency(  # type: ignore
        df_vsf_frequency_summary
    )

    df_vsf_frequency_summary = df_vsf_frequency_summary.join(df_vsf_normalized_frequency_summary, how="left")

    return df_vsf_frequency_summary

def main() -> None:
    processed_data_dir = PROCESSED_DATA_DIR / "coca_sample_vsf_frequency_corpus"
    processed_data_dir.mkdir(parents=True, exist_ok=True)

    builder = VerbTypeTaggedVSFFrequencyCorpusBuilder(min_frequency=None)
    coca_document_loader = COCATxtFileDocumentLoader(max_length=100000)

    df_vsf_frequency_summary_list = []

    pbar = tqdm(list(coca_sample_text_path_generator()), unit="file")
    for coca_sample_text_path in pbar:
        doc_list = coca_document_loader.load_document(coca_sample_text_path)

        df_vsf_frequency_list = []
        for idx, doc in enumerate(doc_list):
            pbar.set_description(f"Processing {coca_sample_text_path.name} part {idx+1}/{len(doc_list)}")
            output_file_path = processed_data_dir / f"{coca_sample_text_path.stem}_part{idx+1:02}_vsf_frequency.csv"

            if output_file_path.exists():
                df_vsf_frequency = pd.read_csv(output_file_path, index_col=[0,1,2])
                df_vsf_frequency_list.append(df_vsf_frequency)
                continue

            df_vsf_frequency = builder.create_vsf_frequency_corpus(doc)            
            df_vsf_frequency.to_csv(output_file_path)
            df_vsf_frequency_list.append(df_vsf_frequency)
        
        output_file_path = processed_data_dir / f"{coca_sample_text_path.stem}_vsf_frequency_summary.csv"
        if output_file_path.exists():
            df_vsf_frequency_summary = pd.read_csv(output_file_path, index_col=[0,1,2])
            df_vsf_frequency_summary_list.append(df_vsf_frequency_summary)
            continue

        df_vsf_frequency_summary = summarize_df_vsf_frequency_list(
            df_vsf_frequency_list, builder
        )
        df_vsf_frequency_summary.to_csv(output_file_path)
        df_vsf_frequency_summary_list.append(df_vsf_frequency_summary)

    output_file_path = processed_data_dir / "all_vsf_frequency_summary.csv"
    if not output_file_path.exists():
        df_vsf_frequency_summary = summarize_df_vsf_frequency_list(
            df_vsf_frequency_summary_list, builder
        )
        df_vsf_frequency_summary.to_csv(output_file_path)

if __name__ == "__main__":
    main()
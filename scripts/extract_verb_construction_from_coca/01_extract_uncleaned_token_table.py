"""Extract uncleaned verb construction token table from COCA samples."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

import pandas as pd

from vsf_freq_counter.pipeline.document_loader import COCATxtFileDocumentLoader
from vsf_freq_counter.pipeline.verb_construction_token_table_builder import BasicVerbConstructionTokenTableBuilder
from vsf_freq_counter.pipeline.vsf_constructor import BatchProcessingVerbTypeTaggedVSFConstructor

REPO_ROOT = Path(__file__).parent.parent.parent
COCA_DIR = REPO_ROOT / "data" / "external" / "coca-samples-text"
OUTPUT_DIR = REPO_ROOT / "data" / "processed" / "extract_verb_construction_from_coca"
TOKEN_TABLE_FILE = OUTPUT_DIR / "coca_sample_uncleaned_token_table.csv"
CHECKPOINT_FILE = OUTPUT_DIR / "checkpoint.txt"
TEMP_FILE = OUTPUT_DIR / "_temp_current_file.csv"

# construct_batch に一度に渡す文数。Doc オブジェクトのメモリ使用量を抑える。
# T4 16GB では batch_size=64 まで安全。CHUNK_SIZE は batch_size の整数倍が効率的。
# GPU OOM が発生する場合は batch_size を 32 に戻し、CHUNK_SIZE も合わせて下げる。
CHUNK_SIZE = 512


def load_checkpoint() -> set[str]:
    if not CHECKPOINT_FILE.exists():
        return set()
    return set(CHECKPOINT_FILE.read_text().splitlines())


def save_checkpoint(filename: str) -> None:
    with CHECKPOINT_FILE.open("a") as f:
        f.write(filename + "\n")


def append_temp_to_main(first_write: bool) -> int:
    """_temp.csv をメイン CSV に追記し、追記した行数を返す。"""
    if not TEMP_FILE.exists():
        return 0
    temp_df = pd.read_csv(TEMP_FILE)
    temp_df.to_csv(TOKEN_TABLE_FILE, mode="a", index=False, header=first_write)
    TEMP_FILE.unlink()
    return len(temp_df)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    processed_files = load_checkpoint()
    is_resume = len(processed_files) > 0

    if is_resume:
        print(f"Resuming: {len(processed_files)} files already processed.")
    else:
        TOKEN_TABLE_FILE.unlink(missing_ok=True)

    document_loader = COCATxtFileDocumentLoader(concat_sentences=False, simple_sentence_splitting=True)
    constructor = BatchProcessingVerbTypeTaggedVSFConstructor(batch_size=64)
    token_table_builder = BasicVerbConstructionTokenTableBuilder()

    txt_files = sorted(COCA_DIR.glob("*.txt"))
    total_files = len(txt_files)
    total_rows = 0
    first_write = not is_resume

    print("Running pipeline...")
    for i, txt_path in enumerate(txt_files):
        if txt_path.name in processed_files:
            print(f"  [{i+1}/{total_files}] {txt_path.name} (skipped)")
            continue

        # 前回クラッシュで残った一時ファイルを削除して再処理
        TEMP_FILE.unlink(missing_ok=True)

        print(f"  [{i+1}/{total_files}] {txt_path.name}")
        doc_list = document_loader.load_document(txt_path)

        temp_first_write = True
        for chunk_start in range(0, len(doc_list), CHUNK_SIZE):
            chunk = doc_list[chunk_start : chunk_start + CHUNK_SIZE]
            batch_results = constructor.construct_batch(chunk)

            chunk_token_dfs: list[pd.DataFrame] = []
            for verb_list, vsf_result_list in batch_results:
                vsf_string = [item[0] for item in vsf_result_list]
                vsf_tokens = [item[1] for item in vsf_result_list]

                if len(vsf_string) == 1 and vsf_string[0] is None:
                    continue

                token_df = token_table_builder.build_verb_construction_token_table(
                    verb_list, vsf_string, vsf_tokens
                )
                token_df["txt_file"] = txt_path.name
                chunk_token_dfs.append(token_df)

            if chunk_token_dfs:
                chunk_df = pd.concat(chunk_token_dfs, ignore_index=True)
                chunk_df.to_csv(TEMP_FILE, mode="a", index=False, header=temp_first_write)
                temp_first_write = False

        # ファイル全チャンク完了後にメイン CSV へ結合してからチェックポイント更新
        rows_added = append_temp_to_main(first_write)
        total_rows += rows_added
        if rows_added > 0:
            first_write = False

        save_checkpoint(txt_path.name)

    print(f"\nSaved {total_rows} rows to {TOKEN_TABLE_FILE}")
    print(f"Unique verbs: {pd.read_csv(TOKEN_TABLE_FILE)['verb'].nunique()}")


if __name__ == "__main__":
    main()

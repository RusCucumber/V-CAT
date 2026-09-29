"""Extract uncleaned verb construction token table from COCA samples.

ファイル単位で multiprocessing (spawn) により並列化する。
各ワーカーは自前の constructor (GPU) を持ち、part_{k}.csv / checkpoint_{k}.txt に書き出す。
全ワーカー完了後に part をメイン CSV へ結合する。
"""

import argparse
import csv
import multiprocessing as mp
import signal
import sys
import traceback
from pathlib import Path
from queue import Empty
from typing import Any

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

import pandas as pd
from tqdm import tqdm

from vsf_freq_counter.pipeline.document_loader import COCATxtFileDocumentLoader
from vsf_freq_counter.pipeline.verb_construction_token_table_builder import BasicVerbConstructionTokenTableBuilder
from vsf_freq_counter.pipeline.vsf_constructor import BatchProcessingVerbTypeTaggedVSFConstructor

REPO_ROOT = Path(__file__).parent.parent.parent
COCA_DIR = REPO_ROOT / "data" / "external" / "coca-full-text"
OUTPUT_DIR = REPO_ROOT / "data" / "processed" / "extract_verb_construction_from_coca_full"
TOKEN_TABLE_NAME = "coca_full_uncleaned_token_table.csv"
CHECKPOINT_NAME = "checkpoint.txt"

# construct_batch に一度に渡す文数。Doc オブジェクトのメモリ使用量を抑える。
# CHUNK_SIZE は batch_size (128) の整数倍 (640 = 128 x 5) が効率的。
# GPU 使用量は 1 ワーカーあたり約 3.8GB (batch_size=128) なので、ワーカー数 N に対し約 3.8GB x N を消費する。
# GPU OOM が発生する場合は --num-workers を減らすか、batch_size / CHUNK_SIZE を下げる。
CHUNK_SIZE = 640
BATCH_SIZE = 128

# 巨大フィールド対策 (csv モジュールの既定は 128KB)
csv.field_size_limit(sys.maxsize if sys.maxsize < 2**31 else 2**31 - 1)


def _read_checkpoint(path: Path) -> list[list[str]]:
    """checkpoint を読む。checkpoint_{k}.txt の各行は "ファイル名\t追記後の part サイズ(bytes)"。"""
    if not path.exists():
        return []
    return [line.split("\t") for line in path.read_text().splitlines() if line]


def load_processed(output_dir: Path) -> set[str]:
    """checkpoint.txt と全 checkpoint_*.txt の和集合を返す。"""
    processed: set[str] = set()
    for path in [output_dir / CHECKPOINT_NAME, *sorted(output_dir.glob("checkpoint_*.txt"))]:
        processed.update(fields[0] for fields in _read_checkpoint(path))
    return processed


def find_inconsistent_parts(output_dir: Path) -> list[str]:
    """part_{k}.csv のサイズが checkpoint_{k}.txt の最終記録と一致しないものを列挙する。

    ワーカーが part への追記中、または追記後 checkpoint 記録前に中断されると、
    未チェックポイントの行が part に残り、再処理時に重複する。自動では修正せず報告のみ行う。
    """
    problems: list[str] = []
    for part_file in sorted(output_dir.glob("part_*.csv")):
        k = part_file.stem.removeprefix("part_")
        entries = _read_checkpoint(output_dir / f"checkpoint_{k}.txt")
        expected = int(entries[-1][1]) if entries else 0
        actual = part_file.stat().st_size
        if actual != expected:
            if expected == 0:
                fix = f"rm {part_file}"
            else:
                fix = f"truncate -s {expected} {part_file}"
            problems.append(f"{part_file.name}: size={actual}, checkpointed={expected} -> 確認後に手動で: {fix}")
    return problems


def append_csv(src: Path, dst: Path) -> int:
    """src CSV を dst に追記し、追記したデータ行数を返す（src は削除）。

    dst が存在しなければヘッダ込みで書き、存在すれば src のヘッダを除いて追記する。
    引用符付きフィールド内の改行に備え、csv モジュールで行を数える。
    """
    if not src.exists():
        return 0

    write_header = not dst.exists()
    rows = 0
    with src.open("r", newline="", encoding="utf-8") as fin, dst.open("a", newline="", encoding="utf-8") as fout:
        reader = csv.reader(fin)
        writer = csv.writer(fout, lineterminator="\n")
        header = next(reader, None)
        if header is not None and write_header:
            writer.writerow(header)
        for row in reader:
            writer.writerow(row)
            rows += 1
    src.unlink()
    return rows


def process_file(
    txt_path: Path,
    loader: COCATxtFileDocumentLoader,
    constructor: BatchProcessingVerbTypeTaggedVSFConstructor,
    builder: BasicVerbConstructionTokenTableBuilder,
    temp_file: Path,
) -> None:
    """1 ファイルを処理し、トークンテーブルを temp_file に書き出す。"""
    doc_list = loader.load_document(txt_path)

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

            token_df = builder.build_verb_construction_token_table(verb_list, vsf_string, vsf_tokens)
            token_df["txt_file"] = txt_path.name
            chunk_token_dfs.append(token_df)

        if chunk_token_dfs:
            chunk_df = pd.concat(chunk_token_dfs, ignore_index=True)
            chunk_df.to_csv(temp_file, mode="a", index=False, header=temp_first_write)
            temp_first_write = False


def worker_main(
    k: int,
    task_q: Any,
    result_q: Any,
    input_dir: Path,
    output_dir: Path,
) -> None:
    """ワーカープロセス本体。task_q からファイル名を取り出して処理する。"""
    part_file = output_dir / f"part_{k}.csv"
    checkpoint_file = output_dir / f"checkpoint_{k}.txt"
    temp_file = output_dir / f"_temp_worker_{k}.csv"
    current = ""
    # Ctrl+C はメインプロセスだけが受け、ワーカーは処理中のファイルを完了させてから終了する
    signal.signal(signal.SIGINT, signal.SIG_IGN)

    try:
        loader = COCATxtFileDocumentLoader(concat_sentences=False, simple_sentence_splitting=True)
        constructor = BatchProcessingVerbTypeTaggedVSFConstructor(batch_size=BATCH_SIZE)
        builder = BasicVerbConstructionTokenTableBuilder()

        while True:
            filename = task_q.get()
            if filename is None:
                break
            current = filename

            temp_file.unlink(missing_ok=True)
            process_file(input_dir / filename, loader, constructor, builder, temp_file)
            rows = append_csv(temp_file, part_file)
            # part の確定サイズを記録し、中断時の不整合を find_inconsistent_parts で検出できるようにする
            part_size = part_file.stat().st_size if part_file.exists() else 0
            with checkpoint_file.open("a") as f:
                f.write(f"{filename}\t{part_size}\n")
            result_q.put(("done", k, filename, rows))
    except Exception:
        result_q.put(("error", k, current, traceback.format_exc()))


def _merge_checkpoint(worker_checkpoint: Path, checkpoint_file: Path) -> None:
    """checkpoint_{k}.txt のファイル名だけを checkpoint.txt に追記し、checkpoint_{k}.txt を削除する。"""
    with checkpoint_file.open("a") as f:
        f.writelines(fields[0] + "\n" for fields in _read_checkpoint(worker_checkpoint))
    worker_checkpoint.unlink()


def merge_parts(output_dir: Path) -> int:
    """part_*.csv をメイン CSV に、checkpoint_*.txt を checkpoint.txt に結合し、結合行数を返す。

    注意: メイン CSV への追記後、checkpoint の追記が終わる前にクラッシュすると、
    再実行時に同じ part が重複して追記される可能性がある（結合は最後に一度だけのため許容）。
    """
    token_table_file = output_dir / TOKEN_TABLE_NAME
    checkpoint_file = output_dir / CHECKPOINT_NAME

    total_rows = 0
    for part_file in sorted(output_dir.glob("part_*.csv")):
        k = part_file.stem.removeprefix("part_")
        worker_checkpoint = output_dir / f"checkpoint_{k}.txt"

        total_rows += append_csv(part_file, token_table_file)
        if worker_checkpoint.exists():
            _merge_checkpoint(worker_checkpoint, checkpoint_file)

    # part を持たない（行が 0 だった）ワーカーの checkpoint も取り込む
    for worker_checkpoint in sorted(output_dir.glob("checkpoint_*.txt")):
        _merge_checkpoint(worker_checkpoint, checkpoint_file)

    return total_rows


def collect_results(result_q: Any, workers: list[Any], total: int) -> tuple[int, bool]:
    """結果キューを読んで tqdm を更新する。(完了ファイル数, エラー有無) を返す。"""
    received = 0
    workers_exited = False
    with tqdm(total=total, desc="Processing files", unit="file") as pbar:
        while received < total:
            try:
                kind, k, filename, payload = result_q.get(timeout=5)
            except KeyboardInterrupt:
                tqdm.write("Interrupted: waiting for workers to finish their current file...")
                return received, True
            except Empty:
                # ワーカーが結果報告なしに全滅した場合は待ち続けない。
                # ただし終了直前に送られた報告を取りこぼさないよう、全滅を確認してからもう 1 回だけ待つ
                if workers_exited:
                    break
                workers_exited = not any(w.is_alive() for w in workers)
                continue
            if kind == "error":
                tqdm.write(f"[worker {k}] error while processing {filename}:\n{payload}")
                return received, True
            received += 1
            pbar.update(1)
            pbar.set_postfix({"file": filename, "worker": k})
    return received, False


def run_workers(pending: list[str], num_workers: int, input_dir: Path, output_dir: Path) -> bool:
    """ワーカーを起動して pending を処理させる。失敗があれば True を返す。"""
    num_workers = max(1, min(num_workers, len(pending)))
    ctx = mp.get_context("spawn")
    task_q = ctx.Queue()
    result_q = ctx.Queue()
    for name in pending:
        task_q.put(name)
    for _ in range(num_workers):
        task_q.put(None)

    print(f"Running pipeline with {num_workers} workers...")
    workers = [
        ctx.Process(target=worker_main, args=(k, task_q, result_q, input_dir, output_dir)) for k in range(num_workers)
    ]
    for w in workers:
        w.start()

    received, failed = collect_results(result_q, workers, len(pending))
    if failed:
        # 強制終了すると part への追記途中で止まり得るため、未着手タスクを捨てて各ワーカーの自然終了を待つ
        try:
            while True:
                task_q.get_nowait()
        except Empty:
            pass
        for _ in workers:
            task_q.put(None)
    for w in workers:
        w.join()
    return failed or received < len(pending) or any(w.exitcode != 0 for w in workers)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-workers", type=int, default=2, help="並列ワーカー数 (default: 2)")
    parser.add_argument("--input-dir", type=Path, default=COCA_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    num_workers: int = args.num_workers
    input_dir: Path = args.input_dir
    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    # 前回クラッシュで残った処理途中の一時ファイルを削除（該当ファイルは再処理される）
    for temp in [*output_dir.glob("_temp_worker_*.csv"), output_dir / "_temp_current_file.csv"]:
        temp.unlink(missing_ok=True)

    problems = find_inconsistent_parts(output_dir)
    if problems:
        print("ERROR: part ファイルに未チェックポイントの行があります（前回の中断による不整合）:")
        print("\n".join(f"  {p}" for p in problems))
        sys.exit(1)

    processed = load_processed(output_dir)
    token_table_file = output_dir / TOKEN_TABLE_NAME
    if not processed and token_table_file.exists():
        print(f"ERROR: checkpoint が空ですが {token_table_file} が存在します。")
        print("新規実行する場合は手動で削除してください。")
        sys.exit(1)

    txt_files = sorted(input_dir.glob("*.txt"))
    pending = [p.name for p in txt_files if p.name not in processed]
    n_done = len(txt_files) - len(pending)
    print(f"Total: {len(txt_files)} files, already processed: {n_done}, pending: {len(pending)}")

    failed = run_workers(pending, num_workers, input_dir, output_dir) if pending else False

    if failed:
        print("Worker failure detected; skipping merge. Progress is kept in checkpoint_*.txt / part_*.csv.")
        sys.exit(1)

    merged_rows = merge_parts(output_dir)

    print(f"\nMerged {merged_rows} rows into {token_table_file}")
    if token_table_file.exists():
        print(f"Unique verbs: {pd.read_csv(token_table_file, usecols=['verb'])['verb'].nunique()}")


if __name__ == "__main__":
    main()

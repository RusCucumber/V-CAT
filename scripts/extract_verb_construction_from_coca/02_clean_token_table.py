"""Clean verb construction token table by removing redundant verb arguments

入力 CSV を chunksize ごとに読み込み、CPU 前処理（rule 検出・LLM 検出・indexed 列の構築）を
ProcessPoolExecutor で並列化し、GPU 処理（SRL 訂正）と出力書き込みをメインプロセスで行う。
chunk 単位でチェックポイント（JSON）を保存し、中断した場合は出力を切り詰めて途中から再開する。
"""

import argparse
import collections
import concurrent.futures
import itertools
import json
import logging
import multiprocessing
import os
import signal
import sys
import time
from collections.abc import Callable
from pathlib import Path

import pandas as pd
from tqdm import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from vsf_freq_counter.pipeline.verb_construction_correction_modules.llm_error_detector import (  # noqa: E402
    LLMErrorDetector,
    PseudoLLMErrorDetector,
)
from vsf_freq_counter.pipeline.verb_construction_correction_modules.rule_based_detector import (  # noqa: E402
    RuleBasedDetector,
    WhitelistOblRuleBasedDetector,
)
from vsf_freq_counter.pipeline.verb_construction_corrector import (  # noqa: E402
    postprocess_token_table,
    preprocess_token_table,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).parent.parent.parent
DATA_DIR = REPO_ROOT / "data" / "processed" / "extract_verb_construction_from_coca_full"
UNCLEANED_TOKEN_TABLE_FILE = DATA_DIR / "coca_full_uncleaned_token_table.csv"
OUTPUT_TOKEN_TABLE_FILE = DATA_DIR / "coca_full_cleaned_token_table.csv"
CHECKPOINT_FILE = DATA_DIR / "02_checkpoint.json"

DEFAULT_CHUNKSIZE = 100_000
DEFAULT_NUM_WORKERS = 3
DEFAULT_BATCH_SIZE = 32

_worker_rule_detector: RuleBasedDetector | None = None
_worker_llm_detector: LLMErrorDetector | None = None


def _init_worker() -> None:
    """ワーカープロセスの初期化。検出器を作る（SRL モデルは作らない）。"""
    global _worker_rule_detector, _worker_llm_detector
    _worker_rule_detector = WhitelistOblRuleBasedDetector()
    _worker_llm_detector = PseudoLLMErrorDetector()


def _preprocess_worker(df: pd.DataFrame) -> pd.DataFrame:
    assert _worker_rule_detector is not None and _worker_llm_detector is not None
    return preprocess_token_table(df, _worker_rule_detector, _worker_llm_detector)


def _make_process_pool(num_workers: int) -> concurrent.futures.Executor:
    return concurrent.futures.ProcessPoolExecutor(
        max_workers=num_workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_init_worker,
    )


def _load_checkpoint(checkpoint_path: Path) -> dict | None:
    if not checkpoint_path.exists():
        return None
    return json.loads(checkpoint_path.read_text())


def _save_checkpoint(checkpoint_path: Path, state: dict) -> None:
    """チェックポイントを同一ディレクトリの tmp ファイル経由でアトミックに保存する。"""
    tmp_path = checkpoint_path.with_name(checkpoint_path.name + ".tmp")
    with tmp_path.open("w") as f:
        json.dump(state, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, checkpoint_path)


def _terminate_workers(executor: concurrent.futures.Executor) -> None:
    """ProcessPoolExecutor のワーカープロセスを強制終了する（スレッドプールなら何もしない）。"""
    processes = getattr(executor, "_processes", None)
    if not processes:
        return
    for process in list(processes.values()):
        try:
            process.terminate()
        except Exception:  # noqa: BLE001 - 既に終了済みなどは無視
            pass


def _prepare_state(input_path: Path, output_path: Path, checkpoint_path: Path, chunksize: int) -> dict:
    """チェックポイントを検証して再開状態を返す。新規実行なら初期状態を返す。"""
    input_size = input_path.stat().st_size
    input_path_str = str(input_path.resolve())
    state = _load_checkpoint(checkpoint_path)

    if state is None:
        if output_path.exists():
            raise RuntimeError(
                f"Output file already exists without a checkpoint: {output_path}. "
                "Remove it (or specify a different --output) to start from scratch."
            )
        state = {
            "input_path": input_path_str,
            "input_size": input_size,
            "chunksize": chunksize,
            "n_done_chunks": 0,
            "output_bytes": 0,
            "n_rows_out": 0,
        }
        # 出力ファイルを作る前に初期チェックポイントを保存する（最初の chunk 前に落ちても再開できるように）
        _save_checkpoint(checkpoint_path, state)
        return state

    for key, current in (("input_path", input_path_str), ("input_size", input_size), ("chunksize", chunksize)):
        if state[key] != current:
            raise RuntimeError(
                f"Checkpoint mismatch for {key}: checkpoint={state[key]!r}, current={current!r}. "
                f"Remove {checkpoint_path} and the output file to start from scratch."
            )

    output_bytes = state["output_bytes"]
    if output_bytes > 0 and (not output_path.exists() or output_path.stat().st_size < output_bytes):
        raise RuntimeError(f"Output file {output_path} is shorter than checkpoint output_bytes={output_bytes}.")
    if output_path.exists():
        with output_path.open("r+b") as f:
            f.truncate(output_bytes)
    return state


def run(
    input_path: Path,
    output_path: Path,
    checkpoint_path: Path,
    chunksize: int,
    num_workers: int,
    postprocess_fn: Callable[[pd.DataFrame], pd.DataFrame],
    executor_factory: Callable[[], concurrent.futures.Executor] | None = None,
) -> dict:
    """input を chunk ごとに処理して output に追記し、chunk ごとにチェックポイントを保存する。

    実行中の future は最大 num_workers * 2 個に抑える（入力を先読みしきって OOM になるのを防ぐ）。
    """
    state = _prepare_state(input_path, output_path, checkpoint_path, chunksize)
    n_done = state["n_done_chunks"]
    if n_done:
        logger.info(
            "Resuming: %d chunks already done (%d rows, %d bytes)", n_done, state["n_rows_out"], state["output_bytes"]
        )

    if executor_factory is None:

        def executor_factory() -> concurrent.futures.Executor:
            return _make_process_pool(num_workers)

    reader = pd.read_csv(input_path, chunksize=chunksize)
    if n_done:
        logger.info(
            "Skipping %d already-processed chunks (this re-parses the skipped input and may take a while)", n_done
        )
        reader = itertools.islice(reader, n_done, None)
    max_in_flight = num_workers * 2
    in_flight: collections.deque[concurrent.futures.Future[pd.DataFrame]] = collections.deque()
    exhausted = False
    start_time = time.monotonic()
    start_rows = state["n_rows_out"]
    # 入力の総行数は数えると遅いので、出力 byte / 入力 byte を進捗の近似として残り時間を推定する
    # （出力は入力とほぼ同じサイズになる）。smoothing=0 で今回の実行開始からの平均速度を使う。
    pbar = tqdm(
        total=state["input_size"],
        initial=state["output_bytes"],
        desc="Cleaning (output/input bytes)",
        unit="B",
        unit_scale=True,
        unit_divisor=1024,
        smoothing=0,
        dynamic_ncols=True,
    )

    with executor_factory() as executor, output_path.open("ab") as out_f, pbar, logging_redirect_tqdm():

        def fill() -> None:
            nonlocal exhausted
            while not exhausted and len(in_flight) < max_in_flight:
                try:
                    chunk = next(reader)
                except StopIteration:
                    exhausted = True
                    return
                in_flight.append(executor.submit(_preprocess_worker, chunk))

        try:
            fill()
            while in_flight:
                future = in_flight.popleft()
                fill()
                pre_df = future.result()
                n_srl_targets = int((pre_df["is_correct"] == 0).sum())
                out_df = postprocess_fn(pre_df)

                out_df.to_csv(out_f, header=(state["output_bytes"] == 0), index=False)
                out_f.flush()
                os.fsync(out_f.fileno())

                state["n_done_chunks"] += 1
                state["n_rows_out"] += len(out_df)
                prev_output_bytes = state["output_bytes"]
                state["output_bytes"] = os.fstat(out_f.fileno()).st_size
                _save_checkpoint(checkpoint_path, state)
                pbar.set_postfix(chunks=state["n_done_chunks"], rows=f"{state['n_rows_out']:,}", refresh=False)
                pbar.update(state["output_bytes"] - prev_output_bytes)

                elapsed = max(time.monotonic() - start_time, 1e-9)
                logger.info(
                    "chunk %d done: cumulative rows=%d, %.0f rows/sec, SRL target rows=%d, "
                    "progress~%.1f%% (approx., output bytes / input bytes)",
                    state["n_done_chunks"],
                    state["n_rows_out"],
                    (state["n_rows_out"] - start_rows) / elapsed,
                    n_srl_targets,
                    100.0 * state["output_bytes"] / max(state["input_size"], 1),
                )
        except BaseException:
            logger.error("Aborting at chunk index %d; shutting down workers", state["n_done_chunks"], exc_info=True)
            executor.shutdown(wait=False, cancel_futures=True)
            _terminate_workers(executor)
            raise

    return state


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=UNCLEANED_TOKEN_TABLE_FILE)
    parser.add_argument("--output", type=Path, default=OUTPUT_TOKEN_TABLE_FILE)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT_FILE)
    parser.add_argument("--chunksize", type=int, default=DEFAULT_CHUNKSIZE)
    parser.add_argument("--num-workers", type=int, default=DEFAULT_NUM_WORKERS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    return parser.parse_args(argv)


def _raise_system_exit(signum: int, frame: object) -> None:
    raise SystemExit(128 + signum)


def main(argv: list[str] | None = None) -> None:
    """エントリポイント。

    SIGTERM (`kill <pid>`) は SystemExit に変換し、run() のワーカー後始末を通す。
    `kill -9` は捕捉できずワーカーが残るため、その場合はプロセスグループごと kill すること。
    """
    signal.signal(signal.SIGTERM, _raise_system_exit)
    args = _parse_args(argv)

    # torch / transformers はワーカー（spawn）に読み込ませないため、main() 内で import する
    import torch

    from vsf_freq_counter.pipeline.verb_construction_correction_modules.llm_error_corrector import (
        BertSrlConfig,
        BertSrlCorrector,
    )
    from vsf_freq_counter.pipeline.verb_construction_correction_modules.rule_based_corrector import (
        OvertaggedElementRemover,
    )

    device = 0 if torch.cuda.is_available() else -1
    if device == 0:
        logger.info("GPU detected: %s", torch.cuda.get_device_name(0))
    else:
        logger.info("No GPU detected, using CPU")

    srl_corrector = BertSrlCorrector(BertSrlConfig(batch_size=args.batch_size, device=device))
    rule_corrector = OvertaggedElementRemover()

    def postprocess_fn(df: pd.DataFrame) -> pd.DataFrame:
        return postprocess_token_table(df, srl_corrector, rule_corrector)

    logger.info("Cleaning token table: %s -> %s", args.input, args.output)
    run(
        input_path=args.input,
        output_path=args.output,
        checkpoint_path=args.checkpoint,
        chunksize=args.chunksize,
        num_workers=args.num_workers,
        postprocess_fn=postprocess_fn,
    )
    logger.info("All chunks done")


if __name__ == "__main__":
    main()

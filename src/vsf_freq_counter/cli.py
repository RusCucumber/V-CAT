"""V-CAT のヘッドレス CLI。"""

import argparse
import sys
from collections import Counter
from pathlib import Path

from vsf_freq_counter.vcat import parse_device, run_vcat


def positive_int(value: str) -> int:
    """正の整数だけを argparse の引数として受け付ける。"""
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def non_negative_int(value: str) -> int:
    """0 以上の整数だけを argparse の引数として受け付ける。"""
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be a non-negative integer")
    return number


def main(argv: list[str] | None = None) -> int:
    """テキスト群を解析し、トークン表と頻度表を CSV に保存する。"""
    parser = argparse.ArgumentParser(
        prog="vcat",
        description="Extract V-CAT token and frequency tables.",
        epilog="Exit codes: 0 = success; 1 = runtime error or no .txt files; "
        "2 = usage error (including a missing input directory).",
    )
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--device", type=parse_device, default="auto", help="auto, cpu, cuda, cuda:N, or an integer")
    parser.add_argument(
        "--min-frequency", type=non_negative_int, default=None,
        help="minimum frequency (non-negative integer; 0 = no filter, default: no filter)",
    )
    parser.add_argument("--normalization-unit", type=positive_int, default=1_000_000)
    parser.add_argument("--batch-size", type=positive_int, default=32)
    parser.add_argument("--debug", action="store_true", help="re-raise runtime errors to show the traceback")
    args = parser.parse_args(argv)

    if not args.input_dir.is_dir():
        print(f"error: input directory does not exist: {args.input_dir}", file=sys.stderr)
        return 2
    pattern = "**/*" if args.recursive else "*"
    files = sorted(
        path for path in args.input_dir.glob(pattern) if path.is_file() and path.suffix.lower() == ".txt"
    )
    if not files:
        print(f"error: no .txt files found in {args.input_dir}", file=sys.stderr)
        return 1

    duplicate_names = sorted(name for name, count in Counter(path.name for path in files).items() if count > 1)
    if duplicate_names:
        print(
            f"warning: duplicate filenames make txt_file ambiguous: {', '.join(duplicate_names)}",
            file=sys.stderr,
        )

    def report_progress(index: int, total: int, filename: str) -> None:
        print(f"[{index}/{total}] {filename}", file=sys.stderr)

    try:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        token_table, freq_table = run_vcat(
            files,
            device=args.device,
            min_frequency=args.min_frequency or None,
            normalization_unit=args.normalization_unit,
            batch_size=args.batch_size,
            progress_callback=report_progress,
        )
        token_path = args.output_dir / "token_table.csv"
        freq_path = args.output_dir / "freq_table.csv"
        token_table.to_csv(token_path, index=False)
        freq_table.to_csv(freq_path, index=True)
    except (ValueError, OSError, RuntimeError, AssertionError) as e:
        if args.debug:
            raise
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"Processed {len(files)} files: {len(token_table)} rows in {token_path}", file=sys.stderr)
    print(f"Frequency table: {len(freq_table)} rows in {freq_path}", file=sys.stderr)
    return 0

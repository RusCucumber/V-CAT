"""Summarize cleaned token table as normalized verb construction frequency lists (COCA 全体 + ジャンル別).

cleaned token table を 1 パスで chunk 読み込みし、(ジャンル, verb_construction) ごとの件数を集計する。
出力は COCA 全体とジャンルごとの頻度リストで、列は verb_construction と
normalized_verb_construction_frequency（リスト内の総件数あたり 100 万件に正規化した頻度）のみ。
"""

import argparse
import logging
from pathlib import Path

import pandas as pd
from tqdm import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).parent.parent.parent
DATA_DIR = REPO_ROOT / "data" / "processed" / "extract_verb_construction_from_coca_full"
CLEANED_TOKEN_TABLE_FILE = DATA_DIR / "coca_full_cleaned_token_table.csv"
OUTPUT_DIR = DATA_DIR / "verb_construction_lists"

NORMALIZATION_UNIT = 1_000_000
_GENRE_PATTERN = r"^text_([a-z]+)[_.]"  # 例: text_acad_1990.txt (full) / text_acad.txt (sample) -> acad
EXPECTED_GENRES = {"acad", "blog", "fic", "mag", "news", "spok", "tvm", "web"}
_FOLD_EVERY = 16  # chunk ごとの件数をこの数だけ溜めたら累積値へ畳み込む


def count_chunk(df: pd.DataFrame) -> pd.Series:
    """chunk 内の (genre, verb_construction) ごとの件数を返す。

    除外・正規化の規則は BasicVSFFrequencyTableMaker と同じ（verb / construction が欠損の行と、
    verb に英字以外を含む行を除外し、verb_construction を小文字化する）。ただし construction も
    小文字化してから集計するため、大文字小文字だけが異なる construction は 1 件にまとまる。
    """
    df = df.dropna(subset=["verb", "construction"])
    df = df[~df["verb"].str.contains(r"[^a-zA-Z]", regex=True)]

    genre = df["txt_file"].str.extract(_GENRE_PATTERN, expand=False)
    if genre.isna().any():
        bad = df.loc[genre.isna(), "txt_file"].unique().tolist()
        raise ValueError(f"Cannot extract genre from txt_file: {bad}")

    verb_construction = (df["verb"] + "_" + df["construction"]).str.lower()
    return pd.Series(1, index=df.index).groupby([genre.rename("genre"), verb_construction.rename("vc")]).sum()


def make_frequency_list(counts: pd.Series) -> pd.DataFrame:
    """verb_construction ごとの件数から、正規化頻度の降順に並べた頻度リストを作る。"""
    df = pd.DataFrame(
        {
            "verb_construction": counts.index.astype(str),
            "normalized_verb_construction_frequency": counts.to_numpy() / counts.sum() * NORMALIZATION_UNIT,
        }
    )
    return df.sort_values(
        by=["normalized_verb_construction_frequency", "verb_construction"], ascending=[False, True]
    ).reset_index(drop=True)


def _fold(total: pd.Series | None, pending: list[pd.Series]) -> pd.Series | None:
    parts = ([] if total is None else [total]) + pending
    if not parts:
        return total
    return pd.concat(parts).groupby(level=[0, 1], sort=False).sum()


def summarize(input_path: Path, output_dir: Path, chunksize: int) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    total: pd.Series | None = None
    pending: list[pd.Series] = []
    n_rows = 0

    with (
        input_path.open("rb") as f,
        tqdm(
            total=input_path.stat().st_size,
            desc="Counting (input bytes)",
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            smoothing=0,
            dynamic_ncols=True,
        ) as pbar,
        logging_redirect_tqdm(),
    ):
        reader = pd.read_csv(f, usecols=["verb", "construction", "txt_file"], dtype=str, chunksize=chunksize)
        for chunk in reader:
            n_rows += len(chunk)
            counts = count_chunk(chunk)
            if not counts.empty:
                pending.append(counts)
            if len(pending) >= _FOLD_EVERY:
                total = _fold(total, pending)
                pending = []
            pbar.set_postfix(rows=f"{n_rows:,}", refresh=False)
            pbar.update(f.tell() - pbar.n)
        total = _fold(total, pending)

    if total is None or total.empty:
        raise ValueError(f"No countable rows in {input_path}")

    genres = set(total.index.get_level_values("genre"))
    if genres != EXPECTED_GENRES:
        logger.warning("Genres differ from expected: found %s, expected %s", sorted(genres), sorted(EXPECTED_GENRES))

    lists = {"full": total.groupby(level="vc").sum()}
    for genre, counts in total.groupby(level="genre"):
        lists[str(genre)] = counts.droplevel("genre")

    for name, counts in lists.items():
        output_file = output_dir / f"coca_{name}_verb_construction_list.csv"
        make_frequency_list(counts).to_csv(output_file, index=False)
        logger.info("Saved %s: %d verb constructions, N=%d", output_file, len(counts), int(counts.sum()))
    logger.info("Read %d rows", n_rows)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=CLEANED_TOKEN_TABLE_FILE)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--chunksize", type=int, default=1_000_000)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    summarize(args.input, args.output_dir, args.chunksize)


if __name__ == "__main__":
    main()

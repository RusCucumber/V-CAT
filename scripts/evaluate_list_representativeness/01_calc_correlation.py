"""
NOTE
- 目的:
    - COCA sample と COCA full の verb-construction combination の normalized frequency の相関から、
        COCA sample list の representativeness を評価
- データ:
    - COCA sample: data/processed/extract_verb_construction_from_coca/verb_construction_lists
    - COCA full: data/processed/extract_verb_construction_from_coca_full/verb_construction_lists
- 方法:
    - 両リストの normalized_verb_construction_frequency を log(x+1) で変換
    - COCA sample と対応する COCA full との Pearson's r を計算
- 補足:
    - 相関は両リストに出現する verb_construction (共通部分) のみで計算する
    - Spearman's rho も併記し、ペアごとの散布図を HTML で出力する
"""

import argparse
import logging
from pathlib import Path
from typing import Any

import altair as alt
import numpy as np
import pandas as pd
from scipy import stats

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).parent.parent.parent
SAMPLE_DIR = REPO_ROOT / "data" / "processed" / "extract_verb_construction_from_coca" / "verb_construction_lists"
FULL_DIR = REPO_ROOT / "data" / "processed" / "extract_verb_construction_from_coca_full" / "verb_construction_lists"
OUTPUT_DIR = REPO_ROOT / "data" / "processed" / "evaluate_list_representativeness"

GENRES = ["acad", "blog", "fic", "mag", "news", "spok", "tvm", "web"]
VC_COL = "verb_construction"
FREQ_COL = "normalized_verb_construction_frequency"
RESULT_COLUMNS = [
    "label",
    "n_sample",
    "n_full",
    "n_common",
    "sample_coverage",
    "pearson_r",
    "pearson_p",
    "spearman_rho",
    "spearman_p",
]
_MIN_COMMON = 3


def list_pairs(sample_dir: Path, full_dir: Path) -> list[tuple[str, Path, Path]]:
    """(label, sample リスト, 対応する full リスト) の組を返す。欠けているファイルがあれば FileNotFoundError。"""
    pairs = [
        (
            "full",
            sample_dir / "coca_sample_verb_construction_list.csv",
            full_dir / "coca_full_verb_construction_list.csv",
        )
    ]
    pairs += [
        (
            genre,
            sample_dir / f"text_{genre}_verb_construction_list.csv",
            full_dir / f"coca_{genre}_verb_construction_list.csv",
        )
        for genre in GENRES
    ]

    missing = [str(path) for _, sample, full in pairs for path in (sample, full) if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing verb construction lists: {missing}")
    return pairs


def load_frequency_list(path: Path) -> pd.Series:
    """頻度リストを verb_construction (小文字化) -> normalized frequency の Series として読む。

    sample リスト (旧 03 の出力) は construction を小文字化せずに集計しているため、
    小文字化後に重複した verb_construction は合算して full リストと揃える。
    """
    df = pd.read_csv(path, usecols=[VC_COL, FREQ_COL], dtype={VC_COL: str}, keep_default_na=False)
    return df.groupby(df[VC_COL].str.lower(), sort=False)[FREQ_COL].sum().rename_axis(VC_COL)


def correlate(sample: pd.Series, full: pd.Series) -> tuple[dict[str, Any], pd.DataFrame]:
    """共通する verb_construction について log(x+1) 変換後の Pearson r / Spearman rho を計算する。

    n_sample / n_full は小文字化・合算後の verb_construction の型数 (CSV の行数ではない)。

    Returns:
        (統計量の dict, 共通部分の log1p 値を持つ DataFrame [verb_construction, log_sample, log_full])
    """
    common = sample.index.intersection(full.index)
    if len(common) < _MIN_COMMON:
        raise ValueError(f"Too few common verb constructions: {len(common)} (< {_MIN_COMMON})")

    merged = pd.DataFrame(
        {
            VC_COL: common,
            "log_sample": np.log1p(sample.loc[common].to_numpy()),
            "log_full": np.log1p(full.loc[common].to_numpy()),
        }
    )
    pearson = stats.pearsonr(merged["log_sample"], merged["log_full"])
    spearman = stats.spearmanr(merged["log_sample"], merged["log_full"])

    result = {
        "n_sample": len(sample),
        "n_full": len(full),
        "n_common": len(common),
        "sample_coverage": len(common) / len(sample),
        "pearson_r": float(pearson.statistic),
        "pearson_p": float(pearson.pvalue),
        "spearman_rho": float(spearman.statistic),
        "spearman_p": float(spearman.pvalue),
    }
    return result, merged


def make_scatter(merged: pd.DataFrame, label: str, pearson_r: float, spearman_rho: float) -> alt.LayerChart:
    """log1p(full) を x、log1p(sample) を y にとった散布図 (y = x の参照線付き)。"""
    upper = float(max(merged["log_sample"].max(), merged["log_full"].max()))
    points = (
        alt.Chart(merged)
        .mark_circle(size=8, opacity=0.3)
        .encode(
            x=alt.X("log_full:Q", title="log(full + 1)", scale=alt.Scale(domain=[0, upper])),
            y=alt.Y("log_sample:Q", title="log(sample + 1)", scale=alt.Scale(domain=[0, upper])),
            tooltip=[VC_COL, "log_full", "log_sample"],
        )
    )
    diagonal = (
        alt.Chart(pd.DataFrame({"x": [0.0, upper], "y": [0.0, upper]}))
        .mark_line(color="red", strokeDash=[4, 4])
        .encode(x="x:Q", y="y:Q")
    )
    title = f"{label}: Pearson r = {pearson_r:.3f}, Spearman rho = {spearman_rho:.3f} (n = {len(merged)})"
    return (points + diagonal).properties(title=title, width=500, height=500)


def calc_correlations(sample_dir: Path, full_dir: Path, output_dir: Path) -> pd.DataFrame:
    pairs = list_pairs(sample_dir, full_dir)
    scatter_dir = output_dir / "scatter"
    scatter_dir.mkdir(parents=True, exist_ok=True)
    alt.data_transformers.disable_max_rows()

    rows = []
    for label, sample_path, full_path in pairs:
        result, merged = correlate(load_frequency_list(sample_path), load_frequency_list(full_path))
        rows.append({"label": label, **result})

        scatter_file = scatter_dir / f"{label}.html"
        make_scatter(merged, label, result["pearson_r"], result["spearman_rho"]).save(scatter_file)
        logger.info(
            "%s: n_common=%d, coverage=%.3f, r=%.4f, rho=%.4f",
            label,
            result["n_common"],
            result["sample_coverage"],
            result["pearson_r"],
            result["spearman_rho"],
        )

    df_result = pd.DataFrame(rows, columns=RESULT_COLUMNS)
    output_file = output_dir / "correlation.csv"
    df_result.to_csv(output_file, index=False)
    logger.info("Saved %s\n%s", output_file, df_result.to_string(index=False))
    return df_result


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sample-dir", type=Path, default=SAMPLE_DIR)
    parser.add_argument("--full-dir", type=Path, default=FULL_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    calc_correlations(args.sample_dir, args.full_dir, args.output_dir)


if __name__ == "__main__":
    main()

"""split 入力行を input_sample の行番号経由で ground truth (GT) に一意対応付けるモジュール。

split（val/eval の入力）の各行は、元の全サンプル入力 `input_sample` のどこかの行に由来するが、
`input_sample` 内の行番号自体は明示的に保持されていない。本モジュールは `ALIGN_KEY_COLUMNS`
の完全一致により split の各行を `input_sample` の行番号に復元し、その行番号を GT ファイル
（`manual_annotation.csv` 相当、`_row_idx` 列を持つ）と結合して `gt_construction` を付与する。

ファイル I/O は行わない純粋なロジックのみを提供する。
"""

from __future__ import annotations

import pandas as pd

#: split_input / input_sample を対応付ける際に完全一致で比較する列。
ALIGN_KEY_COLUMNS: tuple[str, ...] = ("verb", "construction", "tokens", "token_ids", "sentence", "txt_file")

#: ground_truth に必須の列（行番号列と、対応付け後に取り出す construction 列）。
_GROUND_TRUTH_REQUIRED_COLUMNS: tuple[str, ...] = ("_row_idx", "construction")


class AlignmentError(ValueError):
    """split_input の行を input_sample / ground_truth に一意対応付けできなかった場合に送出する例外。

    複数行で失敗が起きた場合も、全ての失敗位置を収集したうえで一度だけ送出する。

    Attributes:
        unmatched_positions: `input_sample` 側に一致する行が0件だった split_input の位置
            （0始まりの位置インデックス）。
        ambiguous_positions: `input_sample` 側に一致する行が複数件あった split_input の位置。
        missing_gt_positions: `input_sample` 側には一意に一致したが、対応する行番号が
            `ground_truth` の `_row_idx` に存在しなかった split_input の位置。
    """

    def __init__(
        self,
        unmatched_positions: list[int],
        ambiguous_positions: list[int],
        missing_gt_positions: list[int],
    ) -> None:
        self.unmatched_positions = unmatched_positions
        self.ambiguous_positions = ambiguous_positions
        self.missing_gt_positions = missing_gt_positions

        detail_parts: list[str] = []
        if unmatched_positions:
            detail_parts.append(f"unmatched positions (0 matches in input_sample): {unmatched_positions}")
        if ambiguous_positions:
            detail_parts.append(f"ambiguous positions (>1 matches in input_sample): {ambiguous_positions}")
        if missing_gt_positions:
            detail_parts.append(f"positions whose row number is missing from ground_truth: {missing_gt_positions}")
        message = "Failed to align split_input rows with ground_truth: " + "; ".join(detail_parts)
        super().__init__(message)


def _missing_columns_message(
    split_input: pd.DataFrame, input_sample: pd.DataFrame, ground_truth: pd.DataFrame
) -> str | None:
    """必須列が欠けている場合にエラーメッセージを返す。欠けていなければ None を返す。"""
    missing_split = [c for c in ALIGN_KEY_COLUMNS if c not in split_input.columns]
    missing_sample = [c for c in ALIGN_KEY_COLUMNS if c not in input_sample.columns]
    missing_gt = [c for c in _GROUND_TRUTH_REQUIRED_COLUMNS if c not in ground_truth.columns]

    if not (missing_split or missing_sample or missing_gt):
        return None

    parts: list[str] = []
    if missing_split:
        parts.append(f"split_input is missing columns: {missing_split}")
    if missing_sample:
        parts.append(f"input_sample is missing columns: {missing_sample}")
    if missing_gt:
        parts.append(f"ground_truth is missing columns: {missing_gt}")
    return "Missing required columns for alignment: " + "; ".join(parts)


def _key_tuples(df: pd.DataFrame, columns: tuple[str, ...]) -> list[tuple[str, ...]]:
    """比較用に ALIGN_KEY_COLUMNS を文字列化・NaN 補完した行ごとの key tuple 列を返す。

    元の DataFrame は変更しない（列を選択したコピーに対してのみ fillna/astype を行う）。
    """
    normalized = df[list(columns)].fillna("").astype(str)
    return list(normalized.itertuples(index=False, name=None))


def align(split_input: pd.DataFrame, input_sample: pd.DataFrame, ground_truth: pd.DataFrame) -> pd.DataFrame:
    """split_input の各行を input_sample 経由で ground_truth に一意対応付けする。

    `split_input` の各行を `ALIGN_KEY_COLUMNS` の完全一致（文字列比較、NaN は空文字列として
    比較）で `input_sample` の行番号（0始まりの位置。GT ファイルの `_row_idx` と同じ値域）に
    対応付け、その行番号で `ground_truth["_row_idx"]` と結合して `gt_construction`
    （= `ground_truth["construction"]`）を取り出す。

    Args:
        split_input: 対応付け対象の入力（val_input.csv / eval_input.csv 相当）。
        input_sample: 全サンプルの入力（行番号が GT の `_row_idx` に対応する）。
        ground_truth: `_row_idx` と `construction` 列を持つ GT（manual_annotation.csv 相当）。

    Returns:
        `split_input` の値・順序・index をそのまま保った上で、`_row_idx`（int）と
        `gt_construction` 列を追加した新しい DataFrame。入力の DataFrame は変更しない。

    Raises:
        ValueError: `split_input` / `input_sample` に `ALIGN_KEY_COLUMNS` の列が不足しているか、
            `ground_truth` に `_row_idx` / `construction` 列が不足している場合。不足している
            列名を明示する。
        AlignmentError: `split_input` のいずれかの行が、`input_sample` に0件しか一致しない
            （`unmatched_positions`）、複数件一致する（`ambiguous_positions`）、または一致した
            行番号が `ground_truth` の `_row_idx` に存在しない（`missing_gt_positions`）場合。
            全ての失敗を収集してから送出する。
    """
    missing_columns_message = _missing_columns_message(split_input, input_sample, ground_truth)
    if missing_columns_message is not None:
        raise ValueError(missing_columns_message)

    sample_keys = _key_tuples(input_sample, ALIGN_KEY_COLUMNS)
    split_keys = _key_tuples(split_input, ALIGN_KEY_COLUMNS)

    key_to_positions: dict[tuple[str, ...], list[int]] = {}
    for row_number, key in enumerate(sample_keys):
        key_to_positions.setdefault(key, []).append(row_number)

    gt_construction_by_row_idx: dict[int, object] = dict(
        zip(ground_truth["_row_idx"].tolist(), ground_truth["construction"].tolist())
    )

    unmatched_positions: list[int] = []
    ambiguous_positions: list[int] = []
    missing_gt_positions: list[int] = []
    row_idx_by_position: dict[int, int] = {}

    for position, key in enumerate(split_keys):
        candidates = key_to_positions.get(key, [])
        if len(candidates) == 0:
            unmatched_positions.append(position)
            continue
        if len(candidates) > 1:
            ambiguous_positions.append(position)
            continue
        row_idx = candidates[0]
        if row_idx not in gt_construction_by_row_idx:
            missing_gt_positions.append(position)
            continue
        row_idx_by_position[position] = row_idx

    if unmatched_positions or ambiguous_positions or missing_gt_positions:
        raise AlignmentError(unmatched_positions, ambiguous_positions, missing_gt_positions)

    row_idx_values = [row_idx_by_position[position] for position in range(len(split_input))]
    gt_construction_values = [gt_construction_by_row_idx[row_idx] for row_idx in row_idx_values]

    result = split_input.copy()
    result["_row_idx"] = pd.Series(row_idx_values, index=split_input.index, dtype="int64")
    result["gt_construction"] = pd.Series(gt_construction_values, index=split_input.index)
    return result

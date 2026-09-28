from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from vsf_freq_counter.evaluation.construction_metrics import ConstructionMetricsReport


@dataclass(frozen=True)
class ThresholdSelection:
    """閾値 sweep から選択した結果。

    `tie_break_rule` は常に `"min_threshold"`。`n_tied` は最大 weighted F1 を
    共有する閾値の数（一意なら1）。
    """

    threshold: float
    weighted_f1: float
    tie_break_rule: Literal["min_threshold"] = "min_threshold"
    n_tied: int = 1


def select_threshold(sweep: Sequence[tuple[float, ConstructionMetricsReport]]) -> ThresholdSelection:
    """val の閾値 sweep 結果から、全行の weighted F1 が最大の閾値を選ぶ。

    各要素の `report.all_rows.weighted_f1` のみを比較に用いる
    （`report.obl_rows.weighted_f1` は無視する）。同点が複数ある場合は
    最小の閾値を選び、`n_tied` にその同点数を記録する。

    同点判定は F1 値の厳密な浮動小数点比較（`==`）で行う。これは
    `sweep` の各要素が `compute_report`（`construction_metrics.py`）による
    同一の計算から得られる値であり、同じ入力であれば bit-for-bit で
    同一の値になることを前提としている。

    `sweep` は閾値でソートされている必要はない（順不同でも結果は変わらない）。

    Args:
        sweep: `(threshold, report)` のタプルの列。

    Returns:
        選択した閾値・その weighted F1・同点数を持つ `ThresholdSelection`。

    Raises:
        ValueError: `sweep` が空の場合。
    """
    if len(sweep) == 0:
        raise ValueError("sweep が空です。閾値を選択できません。")

    max_f1 = max(report.all_rows.weighted_f1 for _, report in sweep)
    tied_thresholds = [threshold for threshold, report in sweep if report.all_rows.weighted_f1 == max_f1]

    selected_threshold = min(tied_thresholds)

    return ThresholdSelection(
        threshold=float(selected_threshold),
        weighted_f1=float(max_f1),
        n_tied=len(tied_thresholds),
    )

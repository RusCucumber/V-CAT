from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

_ZERO_METRICS_KWARGS: dict[str, float] = {
    "accuracy": 0.0,
    "weighted_precision": 0.0,
    "weighted_recall": 0.0,
    "weighted_f1": 0.0,
}


@dataclass(frozen=True)
class ConstructionMetrics:
    """construction 予測に対する多クラス分類指標。

    accuracy / weighted precision・recall・F1 はいずれも scikit-learn
    （`accuracy_score`, `precision_recall_fscore_support(..., average="weighted",
    zero_division=0)`）で算出したプレーンな Python float。

    `n_rows == 0`（対象行が0件）の場合は、算出不能のためクラッシュさせず
    全指標を 0.0 として返す（`compute_metrics` のドキュメント参照）。
    """

    n_rows: int
    accuracy: float
    weighted_precision: float
    weighted_recall: float
    weighted_f1: float


@dataclass(frozen=True)
class ConstructionMetricsReport:
    """全行・obl 部分集合それぞれの `ConstructionMetrics` をまとめたレポート。

    `primary_metric` は手法比較の主指標として常に `"weighted_f1"` を指す。
    """

    all_rows: ConstructionMetrics
    obl_rows: ConstructionMetrics
    primary_metric: Literal["weighted_f1"] = "weighted_f1"


def compute_metrics(pred: pd.Series, gold: pd.Series) -> ConstructionMetrics:
    """予測 construction と GT construction から多クラス分類指標を算出する。

    `pred` と `gold` は位置（`.to_numpy()` で取得した順序）で対応付けられる。
    pandas の index ラベルは無視するため、index が異なっていたり順序がずれて
    いても、同じ位置同士が比較される。

    行数が0件の場合、accuracy / precision / recall / F1 はいずれも算出不能
    なためクラッシュさせず 0.0 を返す（`n_rows=0` として明示する）。

    Args:
        pred: 予測 construction のラベル列。
        gold: 正解（GT）construction のラベル列。

    Returns:
        算出した `ConstructionMetrics`。

    Raises:
        ValueError: `pred` と `gold` の長さが異なる場合。
    """
    if len(pred) != len(gold):
        raise ValueError(f"pred と gold の長さが一致しません: len(pred)={len(pred)}, len(gold)={len(gold)}")

    n_rows = len(pred)
    if n_rows == 0:
        return ConstructionMetrics(n_rows=0, **_ZERO_METRICS_KWARGS)

    pred_values = pred.to_numpy()
    gold_values = gold.to_numpy()

    accuracy = accuracy_score(gold_values, pred_values)
    precision, recall, f1, _ = precision_recall_fscore_support(
        gold_values, pred_values, average="weighted", zero_division=0
    )

    return ConstructionMetrics(
        n_rows=n_rows,
        accuracy=float(accuracy),
        weighted_precision=float(precision),
        weighted_recall=float(recall),
        weighted_f1=float(f1),
    )


def compute_report(input_construction: pd.Series, pred: pd.Series, gold: pd.Series) -> ConstructionMetricsReport:
    """全行、および obl 部分集合の指標をまとめた `ConstructionMetricsReport` を算出する。

    `input_construction`, `pred`, `gold` は位置で対応付けられる（`compute_metrics`
    と同様、index ラベルは無視される）。

    `obl_rows` は `input_construction` の値に部分文字列 `"obl"` を含む行に限定する。
    これは `WhitelistOblRuleBasedDetector`（
    `src/vsf_freq_counter/pipeline/verb_construction_correction_modules/rule_based_detector.py`）
    の `if "obl" in construction` と同じ判定基準。obl 行が0件の場合は
    `ConstructionMetrics(n_rows=0, ...)`（全指標 0.0）を返す。

    Args:
        input_construction: 補正前の入力 construction 列（obl 部分集合の判定に用いる）。
        pred: 予測 construction のラベル列。
        gold: 正解（GT）construction のラベル列。

    Returns:
        `all_rows` と `obl_rows` の指標、および `primary_metric="weighted_f1"` を持つレポート。

    Raises:
        ValueError: `input_construction`, `pred`, `gold` の長さが一致しない場合。
    """
    if not (len(input_construction) == len(pred) == len(gold)):
        raise ValueError(
            "input_construction, pred, gold の長さが一致しません: "
            f"len(input_construction)={len(input_construction)}, len(pred)={len(pred)}, len(gold)={len(gold)}"
        )

    all_rows = compute_metrics(pred, gold)

    input_values = input_construction.to_numpy()
    pred_reset = pd.Series(pred.to_numpy())
    gold_reset = pd.Series(gold.to_numpy())
    obl_mask = [("obl" in str(c)) for c in input_values]

    obl_rows = compute_metrics(pred_reset[obl_mask], gold_reset[obl_mask])

    return ConstructionMetricsReport(all_rows=all_rows, obl_rows=obl_rows)

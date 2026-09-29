"""construction_metrics のユニットテスト"""

from __future__ import annotations

import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from vsf_freq_counter.evaluation.construction_metrics import (
    ConstructionMetrics,
    ConstructionMetricsReport,
    compute_metrics,
    compute_report,
)

# ---------------------------------------------------------------------------
# 手計算の既知例（4行、クラス A/B/C）
#
# gold = [A, A, B, C]
# pred = [A, B, B, C]
#
# 混同行列:
#   row1: gold=A, pred=A -> correct
#   row2: gold=A, pred=B -> wrong
#   row3: gold=B, pred=B -> correct
#   row4: gold=C, pred=C -> correct
#
# accuracy = 3/4 = 0.75
#
# クラスごとの precision/recall（予測数・正解数ベース）:
#   pred A件数=1, TP_A=1 -> precision_A = 1/1 = 1.0
#   pred B件数=2, TP_B=1(row3) -> precision_B = 1/2 = 0.5
#   pred C件数=1, TP_C=1 -> precision_C = 1/1 = 1.0
#
#   support A=2, TP_A=1 -> recall_A = 1/2 = 0.5
#   support B=1, TP_B=1 -> recall_B = 1/1 = 1.0
#   support C=1, TP_C=1 -> recall_C = 1/1 = 1.0
#
#   F1_A = 2*1.0*0.5/(1.0+0.5) = 1/1.5 = 2/3
#   F1_B = 2*0.5*1.0/(0.5+1.0) = 1/1.5 = 2/3
#   F1_C = 2*1.0*1.0/(1.0+1.0) = 1.0
#
# weighted average（重みは support / n_rows = 2/4, 1/4, 1/4）:
#   weighted_precision = 0.5*1.0 + 0.25*0.5 + 0.25*1.0 = 0.875
#   weighted_recall    = 0.5*0.5 + 0.25*1.0 + 0.25*1.0 = 0.75
#   weighted_f1        = 0.5*(2/3) + 0.25*(2/3) + 0.25*1.0
#                       = 4/12 + 2/12 + 3/12 = 9/12 = 0.75
# ---------------------------------------------------------------------------

_KNOWN_GOLD = ["A", "A", "B", "C"]
_KNOWN_PRED = ["A", "B", "B", "C"]


def test_compute_metrics_hand_computed_example() -> None:
    metrics = compute_metrics(pd.Series(_KNOWN_PRED), pd.Series(_KNOWN_GOLD))

    assert metrics.n_rows == 4
    assert metrics.accuracy == pytest.approx(0.75)
    assert metrics.weighted_precision == pytest.approx(0.875)
    assert metrics.weighted_recall == pytest.approx(0.75)
    assert metrics.weighted_f1 == pytest.approx(0.75)


def test_compute_metrics_cross_checked_against_sklearn() -> None:
    pred = pd.Series(_KNOWN_PRED)
    gold = pd.Series(_KNOWN_GOLD)

    expected_accuracy = accuracy_score(gold, pred)
    expected_precision, expected_recall, expected_f1, _ = precision_recall_fscore_support(
        gold, pred, average="weighted", zero_division=0
    )

    metrics = compute_metrics(pred, gold)

    assert metrics.accuracy == pytest.approx(float(expected_accuracy))
    assert metrics.weighted_precision == pytest.approx(float(expected_precision))
    assert metrics.weighted_recall == pytest.approx(float(expected_recall))
    assert metrics.weighted_f1 == pytest.approx(float(expected_f1))


def test_compute_metrics_perfect_prediction() -> None:
    gold = pd.Series(["A", "B", "C", "A"])
    pred = gold.copy()

    metrics = compute_metrics(pred, gold)

    assert metrics.n_rows == 4
    assert metrics.accuracy == pytest.approx(1.0)
    assert metrics.weighted_precision == pytest.approx(1.0)
    assert metrics.weighted_recall == pytest.approx(1.0)
    assert metrics.weighted_f1 == pytest.approx(1.0)


def test_compute_metrics_returned_values_are_plain_floats() -> None:
    metrics = compute_metrics(pd.Series(_KNOWN_PRED), pd.Series(_KNOWN_GOLD))

    assert type(metrics.accuracy) is float
    assert type(metrics.weighted_precision) is float
    assert type(metrics.weighted_recall) is float
    assert type(metrics.weighted_f1) is float


def test_compute_metrics_raises_on_length_mismatch() -> None:
    with pytest.raises(ValueError):
        compute_metrics(pd.Series(["A", "B"]), pd.Series(["A", "B", "C"]))


def test_compute_metrics_aligns_by_position_not_index_label() -> None:
    # index ラベルが逆順でズレていても、位置揃えで gold==pred の完全一致として扱われる
    pred = pd.Series(["A", "B"], index=[5, 1])
    gold = pd.Series(["A", "B"], index=[1, 5])

    metrics = compute_metrics(pred, gold)

    assert metrics.n_rows == 2
    assert metrics.accuracy == pytest.approx(1.0)
    assert metrics.weighted_f1 == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# compute_report: obl サブセット抽出
#
# input_construction:
#   row1: "v-obj"        -> obl を含まない
#   row2: "v-obl[on]"     -> obl を含む
#   row3: "v-obl[with]"   -> obl を含む
#   row4: "v-comp"        -> obl を含まない
#
# gold = [A, A, B, C]  (row2,row3 の gold は "A","B")
# pred = [A, B, B, C]  (row2,row3 の pred は "B","B")
#
# obl_rows サブセット (row2, row3): gold=[A,B], pred=[B,B]
#   accuracy = 1/2 = 0.5 (row2 wrong, row3 correct)
#
#   pred A件数=0, TP_A=0 -> precision_A = 0.0 (zero_division=0)
#   pred B件数=2, TP_B=1(row3) -> precision_B = 0.5
#   support A=1, TP_A=0 -> recall_A = 0.0
#   support B=1, TP_B=1 -> recall_B = 1.0
#   F1_A = 0.0 (precision=recall=0 -> zero_division=0)
#   F1_B = 2*0.5*1.0/(0.5+1.0) = 2/3
#
#   weights: support A=1/2=0.5, B=1/2=0.5
#   weighted_precision = 0.5*0.0 + 0.5*0.5 = 0.25
#   weighted_recall    = 0.5*0.0 + 0.5*1.0 = 0.5
#   weighted_f1        = 0.5*0.0 + 0.5*(2/3) = 1/3
# ---------------------------------------------------------------------------

_INPUT_CONSTRUCTIONS = ["v-obj", "v-obl[on]", "v-obl[with]", "v-comp"]


def test_compute_report_obl_subset_hand_computed_example() -> None:
    report = compute_report(
        pd.Series(_INPUT_CONSTRUCTIONS),
        pd.Series(_KNOWN_PRED),
        pd.Series(_KNOWN_GOLD),
    )

    assert isinstance(report, ConstructionMetricsReport)
    assert report.primary_metric == "weighted_f1"

    # all_rows は compute_metrics(全4行) と一致する
    assert report.all_rows.n_rows == 4
    assert report.all_rows.accuracy == pytest.approx(0.75)
    assert report.all_rows.weighted_f1 == pytest.approx(0.75)

    # obl_rows は row2, row3 のみを対象とする
    assert report.obl_rows.n_rows == 2
    assert report.obl_rows.accuracy == pytest.approx(0.5)
    assert report.obl_rows.weighted_precision == pytest.approx(0.25)
    assert report.obl_rows.weighted_recall == pytest.approx(0.5)
    assert report.obl_rows.weighted_f1 == pytest.approx(1.0 / 3.0)


def test_compute_report_obl_subset_matches_manual_filter_via_sklearn() -> None:
    obl_mask = [("obl" in c) for c in _INPUT_CONSTRUCTIONS]
    gold_obl = pd.Series(_KNOWN_GOLD)[obl_mask]
    pred_obl = pd.Series(_KNOWN_PRED)[obl_mask]

    expected_f1 = precision_recall_fscore_support(gold_obl, pred_obl, average="weighted", zero_division=0)[2]

    report = compute_report(
        pd.Series(_INPUT_CONSTRUCTIONS),
        pd.Series(_KNOWN_PRED),
        pd.Series(_KNOWN_GOLD),
    )

    assert report.obl_rows.weighted_f1 == pytest.approx(float(expected_f1))


def test_compute_report_empty_obl_subset_returns_zeroed_metrics() -> None:
    input_construction = pd.Series(["v-obj", "v-comp"])
    pred = pd.Series(["A", "B"])
    gold = pd.Series(["A", "B"])

    report = compute_report(input_construction, pred, gold)

    assert report.obl_rows == ConstructionMetrics(
        n_rows=0,
        accuracy=0.0,
        weighted_precision=0.0,
        weighted_recall=0.0,
        weighted_f1=0.0,
    )
    # all_rows は通常通り計算される（perfect prediction）
    assert report.all_rows.n_rows == 2
    assert report.all_rows.weighted_f1 == pytest.approx(1.0)


def test_compute_report_primary_metric_is_weighted_f1() -> None:
    report = compute_report(
        pd.Series(_INPUT_CONSTRUCTIONS),
        pd.Series(_KNOWN_PRED),
        pd.Series(_KNOWN_GOLD),
    )

    assert report.primary_metric == "weighted_f1"


def test_compute_report_aligns_by_position_not_index_label() -> None:
    input_construction = pd.Series(["v-obl[on]", "v-obj"], index=[9, 3])
    pred = pd.Series(["A", "B"], index=[3, 9])
    gold = pd.Series(["A", "B"], index=[9, 3])

    report = compute_report(input_construction, pred, gold)

    # 位置揃え: row0 = (input="v-obl[on]", pred="A"(idx3), gold="A"(idx9)) -> correct
    #           row1 = (input="v-obj",     pred="B"(idx9), gold="B"(idx3)) -> correct
    assert report.all_rows.n_rows == 2
    assert report.all_rows.accuracy == pytest.approx(1.0)
    assert report.obl_rows.n_rows == 1
    assert report.obl_rows.accuracy == pytest.approx(1.0)


def test_compute_report_raises_on_length_mismatch() -> None:
    with pytest.raises(ValueError):
        compute_report(pd.Series(["v-obj", "v-obl[on]"]), pd.Series(["A"]), pd.Series(["A", "B"]))


def test_compute_metrics_return_type_is_construction_metrics() -> None:
    metrics = compute_metrics(pd.Series(_KNOWN_PRED), pd.Series(_KNOWN_GOLD))
    assert isinstance(metrics, ConstructionMetrics)

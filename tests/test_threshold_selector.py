"""threshold_selector のユニットテスト"""

from __future__ import annotations

import pytest

from vsf_freq_counter.evaluation.construction_metrics import ConstructionMetrics, ConstructionMetricsReport
from vsf_freq_counter.evaluation.threshold_selector import ThresholdSelection, select_threshold


def _metrics(weighted_f1: float, n_rows: int = 10) -> ConstructionMetrics:
    return ConstructionMetrics(
        n_rows=n_rows,
        accuracy=weighted_f1,
        weighted_precision=weighted_f1,
        weighted_recall=weighted_f1,
        weighted_f1=weighted_f1,
    )


def _report(all_rows_f1: float, obl_rows_f1: float) -> ConstructionMetricsReport:
    return ConstructionMetricsReport(all_rows=_metrics(all_rows_f1), obl_rows=_metrics(obl_rows_f1))


def test_select_threshold_unique_max() -> None:
    sweep = [
        (0.1, _report(0.5, 0.9)),
        (0.2, _report(0.8, 0.1)),
        (0.3, _report(0.6, 0.9)),
    ]

    selection = select_threshold(sweep)

    assert selection.threshold == pytest.approx(0.2)
    assert selection.weighted_f1 == pytest.approx(0.8)
    assert selection.tie_break_rule == "min_threshold"
    assert selection.n_tied == 1


def test_select_threshold_tie_picks_min_threshold_and_reports_n_tied() -> None:
    sweep = [
        (0.5, _report(0.7, 0.0)),
        (0.1, _report(0.9, 0.0)),
        (0.3, _report(0.9, 0.0)),
        (0.2, _report(0.9, 0.0)),
    ]

    selection = select_threshold(sweep)

    assert selection.threshold == pytest.approx(0.1)
    assert selection.weighted_f1 == pytest.approx(0.9)
    assert selection.tie_break_rule == "min_threshold"
    assert selection.n_tied == 3


def test_select_threshold_input_order_does_not_matter() -> None:
    sweep_a = [
        (0.1, _report(0.9, 0.0)),
        (0.2, _report(0.9, 0.0)),
        (0.3, _report(0.7, 0.0)),
    ]
    sweep_b = list(reversed(sweep_a))

    selection_a = select_threshold(sweep_a)
    selection_b = select_threshold(sweep_b)

    assert selection_a == selection_b
    assert selection_a.threshold == pytest.approx(0.1)
    assert selection_a.n_tied == 2


def test_select_threshold_single_element() -> None:
    sweep = [(0.4, _report(0.6, 0.2))]

    selection = select_threshold(sweep)

    assert selection.threshold == pytest.approx(0.4)
    assert selection.weighted_f1 == pytest.approx(0.6)
    assert selection.tie_break_rule == "min_threshold"
    assert selection.n_tied == 1


def test_select_threshold_empty_sweep_raises_value_error() -> None:
    with pytest.raises(ValueError):
        select_threshold([])


def test_select_threshold_uses_all_rows_f1_not_obl_rows_f1() -> None:
    # obl_rows の F1 は選択に影響してはならない。
    # 0.2 は all_rows=0.9 (最大) だが obl_rows=0.1 (最小)。
    # 0.1 は all_rows=0.3 (最小) だが obl_rows=0.99 (最大)。
    sweep = [
        (0.1, _report(all_rows_f1=0.3, obl_rows_f1=0.99)),
        (0.2, _report(all_rows_f1=0.9, obl_rows_f1=0.1)),
    ]

    selection = select_threshold(sweep)

    assert selection.threshold == pytest.approx(0.2)
    assert selection.weighted_f1 == pytest.approx(0.9)


def test_select_threshold_supports_negative_thresholds() -> None:
    sweep = [
        (-0.5, _report(0.9, 0.0)),
        (-1.0, _report(0.9, 0.0)),
        (0.5, _report(0.4, 0.0)),
    ]

    selection = select_threshold(sweep)

    assert selection.threshold == pytest.approx(-1.0)
    assert selection.weighted_f1 == pytest.approx(0.9)
    assert selection.n_tied == 2


def test_select_threshold_returns_plain_floats() -> None:
    sweep = [(0.1, _report(0.5, 0.0)), (0.2, _report(0.8, 0.0))]

    selection = select_threshold(sweep)

    assert type(selection.threshold) is float
    assert type(selection.weighted_f1) is float


def test_threshold_selection_is_frozen_dataclass() -> None:
    selection = ThresholdSelection(threshold=0.1, weighted_f1=0.9, tie_break_rule="min_threshold", n_tied=1)

    with pytest.raises(AttributeError):
        selection.threshold = 0.2  # type: ignore[misc]

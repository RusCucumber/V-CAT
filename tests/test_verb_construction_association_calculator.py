from abc import ABCMeta

import pandas as pd
import pytest

from vsf_freq_counter.pipeline.verb_construction_association_calculator import (
    VerbConstructionAssociationMeasureCalculator,
)

# ---------------------------------------------------------------------------
# Task 3.1: VerbConstructionAssociationMeasureCalculator の契約テスト
# ---------------------------------------------------------------------------


def test_uses_abcmeta():
    """ABCMeta を metaclass として使用していることを確認する"""
    assert isinstance(VerbConstructionAssociationMeasureCalculator, ABCMeta)


def test_cannot_be_instantiated_directly():
    """直接インスタンス化すると TypeError が発生することを確認する"""
    with pytest.raises(TypeError):
        VerbConstructionAssociationMeasureCalculator()  # type: ignore[abstract]


def test_calculate_is_abstract():
    """`calculate` が __abstractmethods__ に含まれることを確認する"""
    assert "calculate" in VerbConstructionAssociationMeasureCalculator.__abstractmethods__


def test_call_is_not_abstract():
    """`__call__` は抽象メソッドでないことを確認する（基底クラスが非抽象で提供）"""
    assert "__call__" not in VerbConstructionAssociationMeasureCalculator.__abstractmethods__


def test_concrete_subclass_can_be_instantiated():
    """calculate を実装した具体サブクラスはインスタンス化できることを確認する"""

    class ConcreteCalculator(VerbConstructionAssociationMeasureCalculator):
        def calculate(self, freq_table: pd.DataFrame) -> pd.DataFrame:
            return freq_table.copy()

    calc = ConcreteCalculator()
    assert calc is not None


def test_call_delegates_to_calculate():
    """`__call__` が `calculate` と同じ結果を返すことを確認する"""

    class ConcreteCalculator(VerbConstructionAssociationMeasureCalculator):
        def calculate(self, freq_table: pd.DataFrame) -> pd.DataFrame:
            result = freq_table.copy()
            result["marker"] = 42
            return result

    calc = ConcreteCalculator()
    df = pd.DataFrame({"a": [1, 2, 3]})

    result_calculate = calc.calculate(df)
    result_call = calc(df)

    pd.testing.assert_frame_equal(result_calculate, result_call)

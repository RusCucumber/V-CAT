
import pytest

from vsf_freq_counter.common.eval import int_safe_literal_list_eval, str_safe_literal_list_eval

# xxxx_safe_literal_list_eval() は、リテラル表現の文字列を、指定された型の Python オブジェクトに変換する関数
# 基本的な仕様は literal_eval() と同様
# ただし、int_safe_literal_list_eval() は、リテラル表現を安全に int を要素とする Collection へ変換
# str_safe_literal_list_eval() は、リテラル表現を安全に str を要素とする Collection へ変換
# どちらも可能な限り、リテラル表現を指定された要素へ変換する
# 例えば、int_safe_literal_list_eval() は、リテラル表現の数値を int に変換する
# 例えば、str_safe_literal_list_eval() は、リテラル表現の数値を str に変換する

# list 以外のリテラル表現への動作はエラーとする

# ======
# 1. fixture
# ======

def int_safe_literal_list_eval_cases():
    return [
        # 正常系
        pytest.param("[1, 2, 3]", [1, 2, 3], id="str of list[int]"),
        pytest.param("['1', '2', '3']", [1, 2, 3], id="str of list[str]"),
        pytest.param("[1.1, 2.2, 3.3]", [1, 2, 3], id="str of list[float]"),
        # 異常系
        pytest.param("['a', 'b', 'c']", pytest.raises(ValueError), id="str of list[str]"),
        pytest.param([1, 2, 3], pytest.raises(ValueError), id="list[int]"),
        pytest.param(["a", "b", "c"], pytest.raises(ValueError), id="list[str]"),
        pytest.param("1, 2, 3", pytest.raises(ValueError), id="str of tuple[int]"),
        pytest.param("123", pytest.raises(ValueError), id="str of int"),
    ]

def str_safe_literal_list_eval_cases():
    return [
        # 正常系
        pytest.param("[1, 2, 3]", ["1", "2", "3"], id="str of list[int]"),
        pytest.param("['a', 'b', 'c']", ["a", "b", "c"], id="str of list[str]"),
        pytest.param("['1', '2', '3']", ["1", "2", "3"], id="str of list[str w/ numeric chars]"),
        pytest.param("[1.1, 2.2, 3.3]", ["1.1", "2.2", "3.3"], id="str of list[float]"),
        # 異常系
        pytest.param("1, 2, 3", pytest.raises(ValueError), id="str of tuple[int]"),
        pytest.param("123", pytest.raises(ValueError), id="str of int"),
        pytest.param([1, 2, 3], pytest.raises(ValueError), id="list[int]"),
        pytest.param(["a", "b", "c"], pytest.raises(ValueError), id="list[str]"),
    ]

# ======
# 2. test
# ======

@pytest.mark.parametrize(("literal_str", "expectation"), int_safe_literal_list_eval_cases())
def test_int_safe_literal_list_eval(literal_str, expectation):
    if isinstance(expectation, list):
        # 正常系
        result = int_safe_literal_list_eval(literal_str)
        assert result == expectation
    else:
        # 異常系
        with expectation as excinfo:
            int_safe_literal_list_eval(literal_str)
            print("invalid")
            print(str(excinfo.value))
            assert "Invalid" in str(excinfo.value)

@pytest.mark.parametrize(("literal_str", "expectation"), str_safe_literal_list_eval_cases())
def test_str_safe_literal_list_eval(literal_str, expectation):
    if isinstance(expectation, list):
        # 正常系
        result = str_safe_literal_list_eval(literal_str)
        assert result == expectation
    else:
        # 異常系
        with expectation as excinfo:
            str_safe_literal_list_eval(literal_str)
            print("invalid")
            print(str(excinfo.value))
            assert "Invalid" in str(excinfo.value)

from contextlib import nullcontext

import numpy as np
import pytest

from vsf_freq_counter.common.type_checker import validate_collection_of_int, validate_collection_of_str


@pytest.mark.parametrize(("value", "expectation"), [
    # 正常系
    pytest.param(["help", "stop", "share"], nullcontext(), id="list[str]"), # list
    pytest.param({"help", "stop", "share"}, nullcontext(), id="set[str]"), # set
    pytest.param(("help", "stop", "share"), nullcontext(), id="tuple[str]"), # tuple
    pytest.param({"help": 0, "stop": 1, "share": 2}, nullcontext(), id="dict[str, Any]"), # dict w/ str keys
    pytest.param(np.array(["help", "stop", "share"]), nullcontext(), id="np.ndarray[str]"), # np.ndarray
    pytest.param([], nullcontext(), id="empty list"),
    # 異常系
    pytest.param(0, pytest.raises(TypeError), id="int"), # non-Iterable object
    pytest.param(None, pytest.raises(TypeError), id="None"),
    pytest.param("help, stop, share", pytest.raises(TypeError), id="str"), # str
    pytest.param({0: "help", 1: "stop", 2: "share"}, pytest.raises(TypeError), id="dict[int, str]"),
    pytest.param(["help", 0, "stop", "share"], pytest.raises(TypeError), id="list[Any]"),
])
def test_validate_iterable_of_str(value, expectation):
    with expectation as excinfo:
        result = validate_collection_of_str(value)

        # 正常系
        if excinfo is None:
            print(result)

            # np.ndarray の場合
            if isinstance(value, np.ndarray):
                assert np.array_equal(result, value) # type: ignore
                return

            # それ以外
            assert result == value
            return

        # 異常系
        # 例外処理の検証
        print("invalid")
        print(str(excinfo.value))
        assert "value must be Collection[str]" in str(excinfo.value)
        return


@pytest.mark.parametrize(("value", "expectation"), [
    # 正常系
    pytest.param([1, 2, 3], nullcontext(), id="list[int]"), # list
    pytest.param({1, 2, 3}, nullcontext(), id="set[int]"), # set
    pytest.param((1, 2, 3), nullcontext(), id="tuple[int]"), # tuple
    pytest.param({1: "help", 2: "stop", 3: "share"}, nullcontext(), id="dict[int, Any]"), # dict w/ int keys
    pytest.param([], nullcontext(), id="empty list"),
    # 異常系
    pytest.param(np.array([1, 2, 3]), pytest.raises(TypeError), id="np.ndarray[int]"), # np.ndarray
    pytest.param(0, pytest.raises(TypeError), id="int"), # non-Iterable object
    pytest.param(None, pytest.raises(TypeError), id="None"),
    pytest.param("1, 2, 3", pytest.raises(TypeError), id="str"), # str
    pytest.param(["1", "2", "3"], pytest.raises(TypeError), id="list[str]"),
    pytest.param({"help": 1, "stop": 2, "share": 3}, pytest.raises(TypeError), id="dict[str, int]"),
    pytest.param(["help", 0, "stop", "share"], pytest.raises(TypeError), id="list[Any]"),
])
def test_validate_iterable_of_int(value, expectation):
    with expectation as excinfo:
        result = validate_collection_of_int(value)

        # 正常系
        if excinfo is None:
            print(result)

            # np.ndarray の場合
            if isinstance(value, np.ndarray):
                assert np.array_equal(result, value) # type: ignore
                return

            # それ以外
            assert result == value
            return

        # 異常系
        # 例外処理の検証
        print("invalid")
        print(str(excinfo.value))
        assert "value must be Collection[int]" in str(excinfo.value)
        return

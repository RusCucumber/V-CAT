from collections.abc import Collection
from numbers import Number
from typing import Any


# not tested
def is_all_equal(value: Collection[Any]) -> bool:
    if len(set(value)) == 1:
        return True
    return False


# TODO: fix
# 現状，入力が "aaa" などの2文字以上の文字列の場合，*args で分解されて，エラーが発生しない
def validate_all_lengths_same(arg1: Collection[Any], arg2: Collection[Any], *args: Collection[Any]) -> None:
    all_collection = (arg1, arg2) + args
    len_set = set()
    for value in all_collection:
        len_set |= {len(value)}

    if len(len_set) == 1:
        return

    raise ValueError(f"Lengths must be same. Including lengths = {len_set}")


def validate_none_synchronized(
    arg1: Collection[Any],
    arg2: Collection[Any],
) -> None:
    """validate two collections are None-synchronized.
    Note: This function does not check the lengths of the input lists.
    Use validate_all_lengths_same to check the lengths before calling this function.
    """
    for i, (s, t) in enumerate(zip(arg1, arg2)):
        if (s is None) != (t is None):
            raise ValueError(
                f"arg1 and arg2 must be None-synchronized. "
                f"Index {i}: arg1 is {'None' if s is None else 'not None'}, "
                f"arg2 is {'None' if t is None else 'not None'}."
            )


def validate_natural_number(value: Number) -> None:
    if not isinstance(value, Number):
        raise TypeError(f"Value must be a number, not {type(value)}")

    if not isinstance(value, int):
        raise TypeError(f"Value must be int, not {type(value)}")

    if value < 1:
        raise ValueError(f"Value must be bigger than 0, but received {value}")

    return

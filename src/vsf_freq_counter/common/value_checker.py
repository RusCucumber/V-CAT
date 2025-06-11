from collections.abc import Collection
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

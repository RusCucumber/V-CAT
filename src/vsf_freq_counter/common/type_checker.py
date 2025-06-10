
from collections.abc import Collection
from typing import Any


def validate_collection_of_str(value: Any) -> Collection[str]:
    if not isinstance(value, Collection):
        raise TypeError(f"value must be Collection[str], not {type(value)}")

    if isinstance(value, str):
        raise TypeError("value must be Collection[str], not str.")

    if not all(isinstance(element, str) for element in value):
        raise TypeError("value must be Collection[str]. Included non-str element(s).")

    return value

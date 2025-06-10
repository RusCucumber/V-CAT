
from collections.abc import Iterable
from typing import Any


def validate_iterable_of_str(value: Any) -> Iterable[str]:
    if not isinstance(value, Iterable):
        raise TypeError(f"value must be an Iterable[str], not {type(value)}")

    if isinstance(value, str):
        raise TypeError("value must be an Iterable[str], not str.")

    if not all(isinstance(element, str) for element in value):
        raise TypeError("value must be an Iterable[str]. Included non-str element(s).")

    return value

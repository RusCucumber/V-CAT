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


def validate_collection_of_int(value: Any) -> Collection[int]:
    """Validate that the input value is a Collection of Python-native int.

    Args:
        value: The value to validate.

    Returns:
        The input value if it is a Collection of int.
    """

    if not isinstance(value, Collection):
        raise TypeError(f"value must be Collection[int], not {type(value)}")

    if isinstance(value, str):
        raise TypeError("value must be Collection[int], not str.")
    if not all(isinstance(element, int) for element in value):
        raise TypeError("value must be Collection[int]. Included non-int element(s).")

    return value

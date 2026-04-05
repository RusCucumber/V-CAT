from ast import literal_eval
from typing import Any

from vsf_freq_counter.common.type_checker import validate_collection_of_int, validate_collection_of_str


def _cast_list_elements_to_int(lst: list[Any]) -> list[int]:
    """Cast elements of a list to int if possible.

    Args:
        lst: A list of elements to cast.
    Returns:
        A list of int if all elements can be cast to int, otherwise raises ValueError.
    """
    casted_list = []
    for element in lst:
        casted_list.append(int(element))
    return casted_list

def _cast_list_elements_to_str(lst: list[Any]) -> list[str]:
    """Cast elements of a list to str if possible.

    Args:
        lst: A list of elements to cast.
    Returns:
        A list of str if all elements can be cast to str, otherwise raises ValueError.
    """
    casted_list = []
    for element in lst:
        casted_list.append(str(element))
    return casted_list

def int_safe_literal_list_eval(literal_str: str) -> list[int]:
    """Safely evaluate a string containing a Python literal expression to a list of int.

    Args:
        literal_str: A string containing a Python literal expression.

    Returns:
        A list of int represented by the input string.

    Raises:
        ValueError: If the input string cannot be safely evaluated to a list of int.
    """

    try:
        result = literal_eval(literal_str)
    except (SyntaxError, ValueError) as e:
        raise ValueError(f"Invalid literal for int_safe_literal_list_eval(): {literal_str}") from e

    if not isinstance(result, list):
        raise ValueError(f"Input string must represent a list, got {type(result)}")

    try:
        result = _cast_list_elements_to_int(result)
        result = list(validate_collection_of_int(result))
    except (TypeError, ValueError) as e:
        raise ValueError(f"Invalid list elements for int_safe_literal_list_eval(): {literal_str}") from e


    return result

def str_safe_literal_list_eval(literal_str: str) -> list[str]:
    """Safely evaluate a string containing a Python literal expression to a list of str.

    Args:
        literal_str: A string containing a Python literal expression.

    Returns:
        A list of str represented by the input string.

    Raises:
        ValueError: If the input string cannot be safely evaluated to a list of str.
    """

    try:
        result = literal_eval(literal_str)
    except (SyntaxError, ValueError) as e:
        raise ValueError(f"Invalid literal for str_safe_literal_list_eval(): {literal_str}") from e

    if not isinstance(result, list):
        raise ValueError(f"Input string must represent a list, got {type(result)}")

    try:
        result = _cast_list_elements_to_str(result)
        result = list(validate_collection_of_str(result))
    except (TypeError, ValueError) as e:
        raise ValueError(f"Invalid list elements for str_safe_literal_list_eval(): {literal_str}") from e

    return result

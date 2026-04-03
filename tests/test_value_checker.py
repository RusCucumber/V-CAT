from contextlib import nullcontext

import pytest

from vsf_freq_counter.common.value_checker import (
    validate_all_lengths_same,
    validate_natural_number,
    validate_vsf_string_and_vsf_token_list_none_sync,
)


@pytest.mark.parametrize(("args"), [
    pytest.param(([0], [0]), id="two_same_length_list"),
    pytest.param(([0], [0], [0]), id="three_same_length_list"),
    pytest.param(("aaa", "bbb", "ccc"), id="three_same_length_str"),
    pytest.param(([], []), id="two_empty_list"),
])
def test_validate_all_lengths_same_valid_case(args):
    print(f"args = {args}")

    assert validate_all_lengths_same(*args) is None


@pytest.mark.parametrize(("args"), [
    pytest.param(([],     [0]   ), id="all_diff[0, 1]"),
    pytest.param(([],     [0, 0]), id="all_diff[0, 2]"),
    pytest.param(([0],    []    ), id="all_diff[1, 0]"),
    pytest.param(([0],    [0, 0]), id="all_diff[1, 2]"),
    pytest.param(([0, 0], []    ), id="all_diff[2, 0]"),
    pytest.param(([0, 0], [0]   ), id="all_diff[2, 1]"),

    pytest.param(([],     [0],    [0, 0]), id="all_diff[0, 1, 2]"),
    pytest.param(([],     [0, 0], [0]   ), id="all_diff[0, 2, 1]"),
    pytest.param(([0],    [],     [0, 0]), id="all_diff[1, 0, 2]"),
    pytest.param(([0],    [0, 0], []    ), id="all_diff[1, 2, 0]"),
    pytest.param(([0, 0], [],     [0]   ), id="all_diff[2, 0, 1]"),
    pytest.param(([0, 0], [0],    []    ), id="all_diff[2, 1, 0]"),

    pytest.param(([],     [],     [0]   ), id="one_diff[0, 0, 1]"),
    pytest.param(([],     [],     [0, 0]), id="one_diff[0, 0, 2]"),
    pytest.param(([],     [0],    []    ), id="one_diff[0, 1, 0]"),
    pytest.param(([],     [0, 0], []    ), id="one_diff[0, 2, 0]"),
    pytest.param(([0],    [],     []    ), id="one_diff[1, 0, 0]"),
    pytest.param(([0, 0], [],     []    ), id="one_diff[2, 0, 0]"),

    pytest.param(([] ,    [0],    [0]   ), id="one_diff[0, 1, 1]"),
    pytest.param(([0],    [],     [0]   ), id="one_diff[1, 0, 1]"),
    pytest.param(([0],    [0],    []    ), id="one_diff[1, 1, 0]"),
    pytest.param(([0, 0], [0],    [0]   ), id="one_diff[2, 1, 1]"),
    pytest.param(([0],    [0, 0], [0]   ), id="one_diff[1, 2, 1]"),
    pytest.param(([0],    [0],    [0, 0]), id="one_diff[1, 1, 2]"),

    pytest.param(([],     [0, 0], [0, 0]), id="one_diff[0, 2, 2]"),
    pytest.param(([0, 0], [],     [0, 0]), id="one_diff[2, 0, 2]"),
    pytest.param(([0, 0], [0, 0], []    ), id="one_diff[2, 2, 0]"),
    pytest.param(([0],    [0, 0], [0, 0]), id="one_diff[1, 2, 2]"),
    pytest.param(([0, 0], [0],    [0, 0]), id="one_diff[2, 1, 2]"),
    pytest.param(([0, 0], [0, 0], [0]   ), id="one_diff[2, 2, 1]")
])
def test_validate_all_lengths_same_value_error_case(args):
    print(f"args={args}")

    with pytest.raises(ValueError) as excinfo:
        validate_all_lengths_same(*args)

        assert "Lengths must be same." in str(excinfo.value)

@pytest.mark.parametrize(("args"), [
    pytest.param((), id="empty_tuple"),
    pytest.param((3.14), id="non_Sized_object"),
    pytest.param(([0]), id="one_list_w_one_element"),
    pytest.param(([0, 0]), id="one_list_w_two_element"),
    pytest.param(("a"), id="one_char_str"),
    pytest.param(("aaa"), id="multiple_char_str"),
])
def test_validate_all_lengths_same_type_error_case(args):
    print(f"args={args}")

    with pytest.raises(TypeError):
        validate_all_lengths_same(*args)

_tok = object()

@pytest.mark.parametrize(("vsf_string", "vsf_token_list"), [
    pytest.param([None, None],          [None, None],          id="all_None"),
    pytest.param(["SVO", "SV"],         [[_tok], [_tok]],      id="all_non_None"),
    pytest.param([None, "SVO"],         [None, [_tok]],        id="mixed_sync"),
    pytest.param([],                    [],                    id="empty"),
])
def test_validate_vsf_string_and_vsf_token_list_none_sync_valid_case(vsf_string, vsf_token_list):
    assert validate_vsf_string_and_vsf_token_list_none_sync(vsf_string, vsf_token_list) is None


@pytest.mark.parametrize(("vsf_string", "vsf_token_list"), [
    pytest.param([None],        [[_tok]],       id="string_None_token_not_None"),
    pytest.param(["SVO"],       [None],         id="string_not_None_token_None"),
    pytest.param(["SVO", None], [[_tok], [_tok]], id="second_index_string_None_token_not_None"),
])
def test_validate_vsf_string_and_vsf_token_list_none_sync_value_error_case(vsf_string, vsf_token_list):
    with pytest.raises(ValueError):
        validate_vsf_string_and_vsf_token_list_none_sync(vsf_string, vsf_token_list)


@pytest.mark.parametrize(("value", "expectation"), [
    pytest.param(100, nullcontext(), id="[valid case] 100"),
    pytest.param(1000, nullcontext(), id="[valid case] 1000"),
    pytest.param(2, nullcontext(), id="[valid case] 2"),
    pytest.param(1, nullcontext(), id="[valid case] 1(boundary value)"),

    pytest.param(-100, pytest.raises(ValueError), id="[invalid case] -100"),
    pytest.param(-1000, pytest.raises(ValueError), id="[invalid case] -1000"),
    pytest.param(-2, pytest.raises(ValueError), id="[invalid case] -2"),
    pytest.param(-1, pytest.raises(ValueError), id="[invalid case] -1"),
    pytest.param(0, pytest.raises(ValueError), id="[invalid case] 0(boundary case)"),

    pytest.param(3.14, pytest.raises(TypeError), id="[invalid case] 3.14"),
    pytest.param(1.0, pytest.raises(TypeError), id="[invalid case] 1.0"),
    pytest.param(0.0, pytest.raises(TypeError), id="[invalid case] 0.0"),
    pytest.param(-1.0, pytest.raises(TypeError), id="[invalid case] -1.0"),
    pytest.param(-100.0, pytest.raises(TypeError), id="[invalid case] -100.0"),

    pytest.param(None, pytest.raises(TypeError), id="[invalid case] None"),
    pytest.param("100", pytest.raises(TypeError), id="[invalid case] str"),
    pytest.param([0, 1, 2], pytest.raises(TypeError), id="[invalid case] list[int]"),
])
def test_validate_natural_number(value, expectation):
    with expectation:
        validate_natural_number(value)

import pytest

from vsf_freq_counter.common.value_checker import validate_all_lengths_same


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

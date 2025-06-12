import pytest

from vsf_freq_counter.pipeline.vsf_frequency_table_generator import VSFFrequencyTableGenerator


@pytest.fixture
def vsf_frequency_table_generator(request):
    min_frequency, normalization_unit = request.param
    print(f"min_frequency = {min_frequency}")
    print(f"normalization_unit = {normalization_unit}")

    vsf_frequency_table_generator = VSFFrequencyTableGenerator(min_frequency, normalization_unit)

    return vsf_frequency_table_generator

@pytest.mark.parametrize(("min_frequency"), [
    pytest.param(1000, id="default"),
    pytest.param(None, id="None"),
    pytest.param(100, id="custom"),
    pytest.param(1, id="boundary"),
])
@pytest.mark.parametrize(("normalization_unit"), [
    pytest.param(1_000_000, id="default"),
    pytest.param(None, id="None"),
    pytest.param(100, id="custom"),
    pytest.param(1, id="boundary"),
])
def test_init_vsf_frequency_table_generator_valid_case(min_frequency, normalization_unit):
    print(f"min_frequency = {min_frequency}")
    print(f"normalization_unit = {normalization_unit}")

    vsf_frequency_table_generator = VSFFrequencyTableGenerator(min_frequency, normalization_unit)

    if min_frequency is None:
        assert vsf_frequency_table_generator.min_frequency is None
    else:
        assert vsf_frequency_table_generator.min_frequency == min_frequency

    if normalization_unit is None:
        assert vsf_frequency_table_generator.normalization_unit is None
    else:
        assert vsf_frequency_table_generator.normalization_unit == normalization_unit

@pytest.mark.parametrize(("min_frequency", "normalization_unit", "expectation"), [
    pytest.param(1000, -1000, pytest.raises(ValueError), id="1000, -1000"),
    pytest.param(1000, 3.14, pytest.raises(TypeError), id="1000, 3.14"),
    pytest.param(1000, -3.14, pytest.raises(TypeError), id="1000, -3.14"),
    pytest.param(1000, 1000.0, pytest.raises(TypeError), id="1000, 1000.0"),
    pytest.param(1000, 0, pytest.raises(ValueError), id="1000, 0"),

    pytest.param(1, -1000, pytest.raises(ValueError), id="1, -1000"),
    pytest.param(1, 3.14, pytest.raises(TypeError), id="1, 3.14"),
    pytest.param(1, -3.14, pytest.raises(TypeError), id="1, -3.14"),
    pytest.param(1, 1000.0, pytest.raises(TypeError), id="1, 1000.0"),
    pytest.param(1, 0, pytest.raises(ValueError), id="1, 0"),

    pytest.param(None, -1000, pytest.raises(ValueError), id="None, -1000"),
    pytest.param(None, 3.14, pytest.raises(TypeError), id="None, 3.14"),
    pytest.param(None, -3.14, pytest.raises(TypeError), id="None, -3.14"),
    pytest.param(None, 1000.0, pytest.raises(TypeError), id="None, 1000.0"),
    pytest.param(None, 0, pytest.raises(ValueError), id="None, 0"),

    pytest.param(-1000, -1000, pytest.raises(ValueError), id="-1000, -1000"),
    pytest.param(-1000, 3.14, pytest.raises(ValueError), id="-1000, 3.14"),
    pytest.param(-1000, -3.14, pytest.raises(ValueError), id="-1000, -3.14"),
    pytest.param(-1000, 1000.0, pytest.raises(ValueError), id="-1000, 1000.0"),
    pytest.param(-1000, 0, pytest.raises(ValueError), id="-1000, 0"),

    pytest.param(3.14, -1000, pytest.raises(TypeError), id="3.14, -1000"),
    pytest.param(3.14, 3.14, pytest.raises(TypeError), id="3.14, 3.14"),
    pytest.param(3.14, -3.14, pytest.raises(TypeError), id="3.14, -3.14"),
    pytest.param(3.14, 1000.0, pytest.raises(TypeError), id="3.14, 1000.0"),
    pytest.param(3.14, 0, pytest.raises(TypeError), id="3.14, 0"),

    pytest.param(-3.14, -1000, pytest.raises(TypeError), id="-3.14, -1000"),
    pytest.param(-3.14, 3.14, pytest.raises(TypeError), id="-3.14, 3.14"),
    pytest.param(-3.14, -3.14, pytest.raises(TypeError), id="-3.14, -3.14"),
    pytest.param(-3.14, 1000, pytest.raises(TypeError), id="-3.14, 1000.0"),
    pytest.param(-3.14, 0, pytest.raises(TypeError), id="-3.14, 0"),

    pytest.param(1000.0, -1000, pytest.raises(TypeError), id="1000.0, -1000"),
    pytest.param(1000.0, 3.14, pytest.raises(TypeError), id="1000.0, 3.14"),
    pytest.param(1000.0, -3.14, pytest.raises(TypeError), id="1000.0, -3.14"),
    pytest.param(1000.0, 1000.0, pytest.raises(TypeError), id="1000.0, 1000.0"),
    pytest.param(1000.0, 0, pytest.raises(TypeError), id="1000.0, 0"),

    pytest.param(0, -1000, pytest.raises(ValueError), id="0, -1000"),
    pytest.param(0, 3.14, pytest.raises(ValueError), id="0, 3.14"),
    pytest.param(0, -3.14, pytest.raises(ValueError), id="0, -3.14"),
    pytest.param(0, 1000.0, pytest.raises(ValueError), id="0, 1000.0"),
    pytest.param(0, 0, pytest.raises(ValueError), id="0, 0"),

    pytest.param(-1000, 1000, pytest.raises(ValueError), id="-1000, 1000"),
    pytest.param(3.14, 1000, pytest.raises(TypeError), id="3.14, 1000"),
    pytest.param(-3.14, 1000, pytest.raises(TypeError), id="-3.14, 1000"),
    pytest.param(1000.0, 1000, pytest.raises(TypeError), id="1000.0, 1000"),
    pytest.param(0, 1000, pytest.raises(ValueError), id="0, 1000"),

    pytest.param(-1000, 1, pytest.raises(ValueError), id="-1000, 1"),
    pytest.param(3.14, 1, pytest.raises(TypeError), id="3.14, 1"),
    pytest.param(-3.14, 1, pytest.raises(TypeError), id="-3.14, 1"),
    pytest.param(1000.0, 1, pytest.raises(TypeError), id="1000.0, 1"),
    pytest.param(0, 1, pytest.raises(ValueError), id="0, 1"),

    pytest.param(-1000, None, pytest.raises(ValueError), id="-1000, None"),
    pytest.param(3.14, None, pytest.raises(TypeError), id="3.14, None"),
    pytest.param(-3.14, None, pytest.raises(TypeError), id="-3.14, None"),
    pytest.param(1000.0, None, pytest.raises(TypeError), id="1000.0, None"),
    pytest.param(0, None, pytest.raises(ValueError), id="0, None"),

    pytest.param(-1000, -1000, pytest.raises(ValueError), id="-1000, -1000"),
    pytest.param(3.14, -1000, pytest.raises(TypeError), id="3.14, -1000"),
    pytest.param(-3.14, -1000, pytest.raises(TypeError), id="-3.14, -1000"),
    pytest.param(1000.0, -1000, pytest.raises(TypeError), id="1000.0, -1000"),
    pytest.param(0, -1000, pytest.raises(ValueError), id="0, -1000"),

    pytest.param(-1000, 3.14, pytest.raises(ValueError), id="-1000, 3.14"),
    pytest.param(3.14, 3.14, pytest.raises(TypeError), id="3.14, 3.14"),
    pytest.param(-3.14, 3.14, pytest.raises(TypeError), id="-3.14, 3.14"),
    pytest.param(1000.0, 3.14, pytest.raises(TypeError), id="1000.0, 3.14"),
    pytest.param(0, 3.14, pytest.raises(ValueError), id="0, 3.14"),

    pytest.param(-1000, -3.14, pytest.raises(ValueError), id="-1000, -3.14"),
    pytest.param(3.14, -3.14, pytest.raises(TypeError), id="3.14, -3.14"),
    pytest.param(-3.14, -3.14, pytest.raises(TypeError), id="-3.14, -3.14"),
    pytest.param(1000.0, -3.14, pytest.raises(TypeError), id="1000.0, -3.14"),
    pytest.param(0, -3.14, pytest.raises(ValueError), id="0, -3.14"),

    pytest.param(-1000, 1000.0, pytest.raises(ValueError), id="-1000, 1000.0"),
    pytest.param(3.14, 1000.0, pytest.raises(TypeError), id="3.14, 1000.0"),
    pytest.param(-3.14, 1000.0, pytest.raises(TypeError), id="-3.14, 1000.0"),
    pytest.param(1000.0, 1000.0, pytest.raises(TypeError), id="1000.0, 1000.0"),
    pytest.param(0, 1000.0, pytest.raises(ValueError), id="0, 1000.0"),

    pytest.param(-1000, 0, pytest.raises(ValueError), id="-1000, 0"),
    pytest.param(3.14, 0, pytest.raises(TypeError), id="3.14, 0"),
    pytest.param(-3.14, 0, pytest.raises(TypeError), id="-3.14, 0"),
    pytest.param(1000.0, 0, pytest.raises(TypeError), id="1000.0, 0"),
    pytest.param(0, 0, pytest.raises(ValueError), id="0, 0"),
])
def test_init_vsf_frequency_table_generator_invalid_case(min_frequency, normalization_unit, expectation):
    print(f"min_frequency = {min_frequency}")
    print(f"normalization_unit = {normalization_unit}")

    with expectation:
        VSFFrequencyTableGenerator(min_frequency, normalization_unit)

import pandas as pd
import pytest
import spacy
from spacy.tokens import Doc

from vsf_freq_counter.pipeline.vsf_frequency_table_maker import BasicVSFFrequencyTableMaker


@pytest.fixture
def vsf_frequency_table_maker(request):
    min_frequency, normalization_unit = request.param
    print(f"min_frequency = {min_frequency}")
    print(f"normalization_unit = {normalization_unit}")

    vsf_frequency_table_maker = BasicVSFFrequencyTableMaker(min_frequency, normalization_unit)

    return vsf_frequency_table_maker


@pytest.fixture(scope="module")
def nlp():
    nlp = spacy.load("en_ud_L1_combined_trf")

    return nlp


@pytest.fixture
def doc(nlp):
    doc = Doc(vocab=nlp.vocab, words=["ate", "had", "made"], spaces=[False, False, False])
    doc[0].lemma_ = "eat"
    doc[1].lemma_ = "have"
    doc[2].lemma_ = "make"

    return doc


@pytest.fixture
def verb_list(doc):
    eat = doc[0]
    have = doc[1]
    make = doc[2]

    verb_list = [eat, have, make, eat, eat, make, eat, make]

    return verb_list


@pytest.fixture
def str_verb_list():
    return ["eat", "have", "make", "eat", "eat", "make", "eat", "make"]


@pytest.fixture
def mixed_verb_list(doc):
    eat = doc[0]
    make = doc[2]

    return [eat, "have", make, eat, eat, make, eat, make]


@pytest.fixture
def vsf_string_list():
    return [
        "nsubj-v-obj",
        "nsubj-v-obj",
        "nsubj-v-obj-xcomp[-ing]",
        "nsubj-v-obj",
        None,
        "nsubj-v-obj-xcomp",
        "nsubj-v-obj-advcl",
        "nsubj-v-obj-xcomp",
    ]


@pytest.fixture
def df_vsf_frequency():
    columns = [
        "verb",
        "construction",
        "verb_construction",
        "verb_frequency",
        "construction_frequency",
        "verb_construction_frequency",
    ]
    data = [
        ["eat", "nsubj-v-obj", "eat_nsubj-v-obj", 3, 3, 2],
        ["make", "nsubj-v-obj-xcomp", "make_nsubj-v-obj-xcomp", 3, 2, 2],
        ["eat", "nsubj-v-obj-advcl", "eat_nsubj-v-obj-advcl", 3, 1, 1],
        ["have", "nsubj-v-obj", "have_nsubj-v-obj", 1, 3, 1],
        ["make", "nsubj-v-obj-xcomp[-ing]", "make_nsubj-v-obj-xcomp[-ing]", 3, 1, 1],
    ]
    df_vsf_frequency = pd.DataFrame(data, columns=columns)
    df_vsf_frequency = df_vsf_frequency.set_index(["verb", "construction", "verb_construction"], drop=True)

    print(df_vsf_frequency)

    return df_vsf_frequency


@pytest.fixture
def df_normalized_vsf_frequency(df_vsf_frequency, request):
    normalization_unit = request.param

    normalized_value = [
        [3 / 7 * normalization_unit, 3 / 7 * normalization_unit, 2 / 7 * normalization_unit],
        [3 / 7 * normalization_unit, 2 / 7 * normalization_unit, 2 / 7 * normalization_unit],
        [3 / 7 * normalization_unit, 1 / 7 * normalization_unit, 1 / 7 * normalization_unit],
        [1 / 7 * normalization_unit, 3 / 7 * normalization_unit, 1 / 7 * normalization_unit],
        [3 / 7 * normalization_unit, 1 / 7 * normalization_unit, 1 / 7 * normalization_unit],
    ]

    df_normalized_vsf_frequency: pd.DataFrame = df_vsf_frequency.copy(deep=True)
    df_normalized_vsf_frequency = df_normalized_vsf_frequency.astype(float)
    df_normalized_vsf_frequency.loc[:, :] = normalized_value

    df_normalized_vsf_frequency.columns = [
        "normalized_verb_frequency",
        "normalized_construction_frequency",
        "normalized_verb_construction_frequency",
    ]

    if normalization_unit == 7:
        df_normalized_vsf_frequency = df_normalized_vsf_frequency.astype(int)

    print(df_normalized_vsf_frequency)

    return df_normalized_vsf_frequency


@pytest.fixture
def df_vsf_frequency_table(df_vsf_frequency, request):
    min_frequency, normalization_unit = request.param

    if min_frequency is None:
        min_frequency = 0
    if normalization_unit is None:
        normalization_unit = 7

    if min_frequency >= 3:
        mask = [False, False, False, False, False]
    elif min_frequency >= 2:
        mask = [True, True, False, False, False]
    else:
        mask = [True, True, True, True, True]

    normalized_value = [
        [3 / 7 * normalization_unit, 3 / 7 * normalization_unit, 2 / 7 * normalization_unit],
        [3 / 7 * normalization_unit, 2 / 7 * normalization_unit, 2 / 7 * normalization_unit],
        [3 / 7 * normalization_unit, 1 / 7 * normalization_unit, 1 / 7 * normalization_unit],
        [1 / 7 * normalization_unit, 3 / 7 * normalization_unit, 1 / 7 * normalization_unit],
        [3 / 7 * normalization_unit, 1 / 7 * normalization_unit, 1 / 7 * normalization_unit],
    ]

    df_normalized_vsf_frequency: pd.DataFrame = df_vsf_frequency.copy(deep=True)
    df_normalized_vsf_frequency = df_normalized_vsf_frequency.astype(float)
    df_normalized_vsf_frequency.loc[:, :] = normalized_value

    df_normalized_vsf_frequency.columns = [
        "normalized_verb_frequency",
        "normalized_construction_frequency",
        "normalized_verb_construction_frequency",
    ]

    if normalization_unit == 7:
        df_normalized_vsf_frequency = df_normalized_vsf_frequency.astype(int)

    df_filtered_vsf_frequency = df_vsf_frequency[mask]
    df_filtered_normalized_vsf_frequency = df_normalized_vsf_frequency[mask]

    df_vsf_frequency_table = pd.concat([df_filtered_vsf_frequency, df_filtered_normalized_vsf_frequency], axis=1)

    print(df_vsf_frequency_table)

    return df_vsf_frequency_table


@pytest.fixture
def df_verb_vsf():
    columns = ["verb", "construction", "verb_construction"]
    data = [
        ["eat", "nsubj-v-obj", "eat_nsubj-v-obj"],
        ["have", "nsubj-v-obj", "have_nsubj-v-obj"],
        ["make", "nsubj-v-obj-xcomp[-ing]", "make_nsubj-v-obj-xcomp[-ing]"],
        ["eat", "nsubj-v-obj", "eat_nsubj-v-obj"],
        ["make", "nsubj-v-obj-xcomp", "make_nsubj-v-obj-xcomp"],
        ["eat", "nsubj-v-obj-advcl", "eat_nsubj-v-obj-advcl"],
        ["make", "nsubj-v-obj-xcomp", "make_nsubj-v-obj-xcomp"],
    ]

    df_verb_vsf = pd.DataFrame(data, columns=columns)
    return df_verb_vsf


@pytest.fixture
def df_verb_vsf_w_non_alphabets():
    columns = ["verb", "construction", "verb_construction"]
    data = [
        ["eat", "nsubj-v-obj", "eat_nsubj-v-obj"],
        ["have", "nsubj-v-obj", "have_nsubj-v-obj"],
        ["make", "nsubj-v-obj-xcomp[-ing]", "make_nsubj-v-obj-xcomp[-ing]"],
        ["eat", "nsubj-v-obj", "eat_nsubj-v-obj"],
        ["make", "nsubj-v-obj-xcomp", "make_nsubj-v-obj-xcomp"],
        ["eat", "nsubj-v-obj-advcl", "eat_nsubj-v-obj-advcl"],
        ["make", "nsubj-v-obj-xcomp", "make_nsubj-v-obj-xcomp"],
        ["#", "v-conj", "#_v-conj"],
        ["&", "v", "&_v"],
        ["--help", "v-obj", "--help_v-obj"],
        ["1eat", "v-advcl-parataxis", "1eat_v-advcl-parataxis"],
        ["@reply", "v-obj", "@reply_v-obj"],
    ]

    df_verb_vsf = pd.DataFrame(data, columns=columns)
    return df_verb_vsf


@pytest.fixture
def df_verb_vsf_w_large_case():
    columns = ["verb", "construction", "verb_construction"]
    data = [
        ["eat", "nsubj-v-obj", "eat_nsubj-v-obj"],
        ["HAVE", "nsubj-v-obj", "HAVE_nsubj-v-obj"],
        ["MAKE", "nsubj-v-obj-xcomp[-ing]", "MAKE_nsubj-v-obj-xcomp[-ing]"],
        ["eat", "nsubj-v-obj", "eat_nsubj-v-obj"],
        ["make", "nsubj-v-obj-xcomp", "make_nsubj-v-obj-xcomp"],
        ["EAT", "nsubj-v-obj-advcl", "EAT_nsubj-v-obj-advcl"],
        ["Make", "nsubj-v-obj-xcomp", "Make_nsubj-v-obj-xcomp"],
        ["#", "v-conj", "#_v-conj"],
        ["&", "v", "&_v"],
        ["--help", "v-obj", "--help_v-obj"],
        ["1eat", "v-advcl-parataxis", "1eat_v-advcl-parataxis"],
        ["@reply", "v-obj", "@reply_v-obj"],
    ]

    df_verb_vsf = pd.DataFrame(data, columns=columns)
    return df_verb_vsf


@pytest.fixture
def df_verb_vsf_w_non_alphabet_large_case():
    columns = ["verb", "construction", "verb_construction"]
    data = [
        ["eat", "nsubj-v-obj", "eat_nsubj-v-obj"],
        ["HAVE", "nsubj-v-obj", "HAVE_nsubj-v-obj"],
        ["MAKE", "nsubj-v-obj-xcomp[-ing]", "MAKE_nsubj-v-obj-xcomp[-ing]"],
        ["eat", "nsubj-v-obj", "eat_nsubj-v-obj"],
        ["make", "nsubj-v-obj-xcomp", "make_nsubj-v-obj-xcomp"],
        ["EAT", "nsubj-v-obj-advcl", "EAT_nsubj-v-obj-advcl"],
        ["Make", "nsubj-v-obj-xcomp", "Make_nsubj-v-obj-xcomp"],
    ]

    df_verb_vsf = pd.DataFrame(data, columns=columns)
    return df_verb_vsf


@pytest.mark.parametrize(
    ("min_frequency"),
    [
        pytest.param(1000, id="default"),
        pytest.param(None, id="None"),
        pytest.param(100, id="custom"),
        pytest.param(1, id="boundary"),
    ],
)
@pytest.mark.parametrize(
    ("normalization_unit"),
    [
        pytest.param(1_000_000, id="default"),
        pytest.param(None, id="None"),
        pytest.param(100, id="custom"),
        pytest.param(1, id="boundary"),
    ],
)
def test_init_vsf_frequency_table_maker_valid_case(min_frequency, normalization_unit):
    print(f"min_frequency = {min_frequency}")
    print(f"normalization_unit = {normalization_unit}")

    vsf_frequency_table_maker = BasicVSFFrequencyTableMaker(min_frequency, normalization_unit)

    if min_frequency is None:
        assert vsf_frequency_table_maker.min_frequency is None
    else:
        assert vsf_frequency_table_maker.min_frequency == min_frequency

    if normalization_unit is None:
        assert vsf_frequency_table_maker.normalization_unit is None
    else:
        assert vsf_frequency_table_maker.normalization_unit == normalization_unit


@pytest.mark.parametrize(
    ("min_frequency", "normalization_unit", "expectation"),
    [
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
    ],
)
def test_init_vsf_frequency_table_maker_invalid_case(min_frequency, normalization_unit, expectation):
    print(f"min_frequency = {min_frequency}")
    print(f"normalization_unit = {normalization_unit}")

    with expectation:
        BasicVSFFrequencyTableMaker(min_frequency, normalization_unit)


@pytest.mark.parametrize("vsf_frequency_table_maker", [((1, 10))], indirect=["vsf_frequency_table_maker"])
def test_count_vsf_frequency(vsf_frequency_table_maker, verb_list, str_verb_list, vsf_string_list, df_vsf_frequency):
    output = vsf_frequency_table_maker.count_vsf_frequency(verb_list, vsf_string_list)

    print(output)

    ### valid case ###
    # 1. test columns name & order
    result_1 = (df_vsf_frequency.columns == output.columns).all()
    assert result_1

    # 2. test index name & order
    result_2 = (df_vsf_frequency.index == output.index).all()
    assert result_2

    # 3. test values
    result_3 = (df_vsf_frequency == output).all().all()
    assert result_3

    ### invalid case ###
    # 4. the lengths of verb_list & vsf_string_list are different
    short_verb_list = verb_list[:3]
    short_vsf_string_list = vsf_string_list[:3]

    with pytest.raises(ValueError):
        vsf_frequency_table_maker.count_vsf_frequency(short_verb_list, vsf_string_list)
        vsf_frequency_table_maker.count_vsf_frequency(verb_list, short_vsf_string_list)

    # 5. verb_list is list[str] - should work (str is treated as lemma directly)
    output_str = vsf_frequency_table_maker.count_vsf_frequency(str_verb_list, vsf_string_list)
    assert (df_vsf_frequency.columns == output_str.columns).all()
    assert (df_vsf_frequency.index == output_str.index).all()
    assert (df_vsf_frequency == output_str).all().all()


@pytest.mark.parametrize("vsf_frequency_table_maker", [((1, 10))], indirect=["vsf_frequency_table_maker"])
def test_count_vsf_frequency_with_empty_input(vsf_frequency_table_maker):
    output = vsf_frequency_table_maker.count_vsf_frequency([], [])

    assert isinstance(output, pd.DataFrame)
    assert output.empty
    assert list(output.columns) == ["verb_frequency", "construction_frequency", "verb_construction_frequency"]
    assert output.index.names == ["verb", "construction", "verb_construction"]


@pytest.mark.parametrize(
    ("vsf_frequency_table_maker", "min_freq", "expected_length"),
    [
        pytest.param((1, 10), 1, 5, id="min_freq=1"),
        pytest.param((2, 10), 2, 2, id="min_freq=2"),
        pytest.param((10, 10), 10, 0, id="min_freq=10"),
        pytest.param((None, 10), 0, 5, id="min_freq=None"),
    ],
    indirect=["vsf_frequency_table_maker"],
)
def test_filter_by_min_frequency(vsf_frequency_table_maker, min_freq, expected_length, df_vsf_frequency):
    result = vsf_frequency_table_maker.filter_by_min_frequency(df_vsf_frequency)

    print(result)

    assert len(result) == expected_length
    assert (result["verb_construction_frequency"] >= min_freq).all()


@pytest.mark.parametrize(
    ("vsf_frequency_table_maker", "df_normalized_vsf_frequency"),
    [
        pytest.param((10, 10), 10, id="norm_unit=10"),
        pytest.param((10, 1), 1, id="norm_unit=1"),
        pytest.param((10, None), 7, id="norm_unit=None"),
    ],
    indirect=["vsf_frequency_table_maker", "df_normalized_vsf_frequency"],
)
def test_normalize_vsf_frequency(vsf_frequency_table_maker, df_normalized_vsf_frequency, df_vsf_frequency):
    result = vsf_frequency_table_maker.normalize_vsf_frequency(df_vsf_frequency)

    print(result)

    assert (result == df_normalized_vsf_frequency).all().all()


@pytest.mark.parametrize(
    ("vsf_frequency_table_maker", "df_vsf_frequency_table"),
    [
        pytest.param((10, 10), (10, 10), id="min_freq=10, norm_unit=10"),
        pytest.param((10, 1), (10, 1), id="min_freq=10, norm_unit=1"),
        pytest.param((10, None), (10, None), id="min_freq=10, norm_unit=None"),
        pytest.param((1, 10), (1, 10), id="min_freq=1, norm_unit=10"),
        pytest.param((1, 1), (1, 1), id="min_freq=1, norm_unit=1"),
        pytest.param((1, None), (1, None), id="min_freq=1, norm_unit=None"),
        pytest.param((2, 10), (2, 10), id="min_freq=2, norm_unit=10"),
        pytest.param((2, 1), (2, 1), id="min_freq=2, norm_unit=1"),
        pytest.param((2, None), (2, None), id="min_freq=2, norm_unit=None"),
        pytest.param((None, 10), (None, 10), id="min_freq=None, norm_unit=10"),
        pytest.param((None, 1), (None, 1), id="min_freq=None, norm_unit=1"),
        pytest.param((None, None), (None, None), id="min_freq=None, norm_unit=None"),
    ],
    indirect=["vsf_frequency_table_maker", "df_vsf_frequency_table"],
)
def test_make_vsf_frequency_table(vsf_frequency_table_maker, df_vsf_frequency_table, verb_list, vsf_string_list):
    result = vsf_frequency_table_maker.make_vsf_frequency_table(verb_list, vsf_string_list)

    print(result)

    # column の検証
    assert (result.columns == df_vsf_frequency_table.columns).all()

    # index の検証
    assert (result.index == df_vsf_frequency_table.index).all()

    # 値の検証
    assert (result == df_vsf_frequency_table).all().all()


@pytest.mark.parametrize("vsf_frequency_table_maker", [((1000, 1_000_000))], indirect=["vsf_frequency_table_maker"])
def test_preprocess_df_verb_vsf_non_alphabets(vsf_frequency_table_maker, df_verb_vsf, df_verb_vsf_w_non_alphabets):
    result = vsf_frequency_table_maker.preprocess_df_verb_vsf(df_verb_vsf_w_non_alphabets)

    print(result)

    pd.testing.assert_frame_equal(result, df_verb_vsf)


@pytest.mark.parametrize("vsf_frequency_table_maker", [((1000, 1_000_000))], indirect=["vsf_frequency_table_maker"])
def test_preprocess_df_verb_vsf_large_case(vsf_frequency_table_maker, df_verb_vsf, df_verb_vsf_w_large_case):
    result = vsf_frequency_table_maker.preprocess_df_verb_vsf(df_verb_vsf_w_large_case)

    print(result)

    pd.testing.assert_frame_equal(result, df_verb_vsf)


@pytest.mark.parametrize("vsf_frequency_table_maker", [((1000, 1_000_000))], indirect=["vsf_frequency_table_maker"])
def test_preprocess_df_verb_vsf_non_alphabet_large_case(
    vsf_frequency_table_maker, df_verb_vsf, df_verb_vsf_w_non_alphabet_large_case
):
    result = vsf_frequency_table_maker.preprocess_df_verb_vsf(df_verb_vsf_w_non_alphabet_large_case)

    print(result)

    pd.testing.assert_frame_equal(result, df_verb_vsf)


@pytest.mark.parametrize("vsf_frequency_table_maker", [((1, 10))], indirect=["vsf_frequency_table_maker"])
def test_count_vsf_frequency_with_mixed_verb_list(
    vsf_frequency_table_maker, mixed_verb_list, vsf_string_list, df_vsf_frequency
):
    output = vsf_frequency_table_maker.count_vsf_frequency(mixed_verb_list, vsf_string_list)

    print(output)

    assert (df_vsf_frequency.columns == output.columns).all()
    assert (df_vsf_frequency.index == output.index).all()
    assert (df_vsf_frequency == output).all().all()


@pytest.mark.parametrize(
    ("vsf_frequency_table_maker", "df_vsf_frequency_table"),
    [
        pytest.param((1, 10), (1, 10), id="min_freq=1, norm_unit=10"),
        pytest.param((2, 10), (2, 10), id="min_freq=2, norm_unit=10"),
        pytest.param((None, 10), (None, 10), id="min_freq=None, norm_unit=10"),
    ],
    indirect=["vsf_frequency_table_maker", "df_vsf_frequency_table"],
)
def test_make_vsf_frequency_table_with_str_verb_list(
    vsf_frequency_table_maker, df_vsf_frequency_table, str_verb_list, vsf_string_list
):
    result = vsf_frequency_table_maker.make_vsf_frequency_table(str_verb_list, vsf_string_list)

    print(result)

    assert (result.columns == df_vsf_frequency_table.columns).all()
    assert (result.index == df_vsf_frequency_table.index).all()
    assert (result == df_vsf_frequency_table).all().all()


@pytest.mark.parametrize(
    ("vsf_frequency_table_maker", "df_vsf_frequency_table"),
    [
        pytest.param((1, 10), (1, 10), id="min_freq=1, norm_unit=10"),
        pytest.param((2, 10), (2, 10), id="min_freq=2, norm_unit=10"),
        pytest.param((None, 10), (None, 10), id="min_freq=None, norm_unit=10"),
    ],
    indirect=["vsf_frequency_table_maker", "df_vsf_frequency_table"],
)
def test_make_vsf_frequency_table_with_mixed_verb_list(
    vsf_frequency_table_maker, df_vsf_frequency_table, mixed_verb_list, vsf_string_list
):
    result = vsf_frequency_table_maker.make_vsf_frequency_table(mixed_verb_list, vsf_string_list)

    print(result)

    assert (result.columns == df_vsf_frequency_table.columns).all()
    assert (result.index == df_vsf_frequency_table.index).all()
    assert (result == df_vsf_frequency_table).all().all()

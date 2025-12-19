import pandas as pd
import pytest

from vsf_freq_counter.pipeline.vsf_frequency_table_summarizer import BasicVSFFrequencyTableSummarizer


@pytest.fixture
def sample_vsf_frequency_table_1() -> pd.DataFrame:
    data = {
        "verb": ["have", "have", "make"],
        "construction": ["v", "v-obj", "v-obj"],
        "verb_construction": ["have_v", "have_v-obj", "make_v-obj"],
        "verb_frequency": [80.0, 80.0, 20.0],
        "construction_frequency": [50.0, 20.0, 20.0],
        "verb_construction_frequency": [50.0, 30.0, 20.0],
        "normalized_verb_frequency": [625000.0, 375000.0, 1000000.0],
        "normalized_construction_frequency": [833333.0, 500000.0, 1000000.0],
        "normalized_verb_construction_frequency": [625000.0, 375000.0, 1000000.0],
    }

    return pd.DataFrame(data)

@pytest.fixture
def sample_vsf_frequency_table_2() -> pd.DataFrame:
    data = {
        "verb": ["have", "make", "find"],
        "construction": ["v", "v-obj", "v-obj"],
        "verb_construction": ["have_v", "make_v-obj", "find_v-obj"],
        "verb_frequency": [60.0, 40.0, 20.0],
        "construction_frequency": [20.0, 40.0, 40.0],
        "verb_construction_frequency": [40.0, 20.0, 10.0],
        "normalized_verb_frequency": [750000.0, 1000000.0, 500000.0],
        "normalized_construction_frequency": [1000000.0, 1000000.0, 1000000.0],
        "normalized_verb_construction_frequency": [1000000.0, 500000.0, 500000.0],
    }

    return pd.DataFrame(data)

@pytest.fixture
def expected_vsf_frequency_table() -> pd.DataFrame:
    data = {
        "verb": ["have", "have", "make", "find"],
        "construction": ["v", "v-obj", "v-obj", "v-obj"],
        "verb_construction": ["have_v", "have_v-obj", "make_v-obj", "find_v-obj"],
        "verb_frequency": [140.0, 140.0, 60.0, 20.0],
        "construction_frequency": [70.0, 60.0, 60.0, 60.0],
        "verb_construction_frequency": [90.0, 30.0, 40.0, 10.0],
        "normalized_verb_frequency": [
            (625000.0 + 750000.0) / 170.0 * 1_000_000,
            (375000.0) / 170.0 * 1_000_000,
            (1000000.0 + 1000000.0) / 170.0 * 1_000_000,
            (500000.0) / 170.0 * 1_000_000,
        ],
        "normalized_construction_frequency": [
            (833333.0 + 1000000.0) / 170.0 * 1_000_000,
            (500000.0) / 170.0 * 1_000_000,
            (1000000.0 + 1000000.0) / 170.0 * 1_000_000,
            (500000.0) / 170.0 * 1_000_000,
        ],
        "normalized_verb_construction_frequency": [
            (625000.0 + 1000000.0) / 170.0 * 1_000_000,
            (375000.0) / 170.0 * 1_000_000,
            (1000000.0 + 500000.0) / 170.0 * 1_000_000,
            (250000.0) / 170.0 * 1_000_000,
        ],
    }

    df_expected = pd.DataFrame(data)
    df_expected = df_expected.set_index(["verb", "construction", "verb_construction"])
    df_expected = df_expected.sort_index()

    return df_expected

@pytest.fixture
def vsf_frequency_table_summarizer() -> BasicVSFFrequencyTableSummarizer:
    return BasicVSFFrequencyTableSummarizer()

def test_add_frequency_columns(
    vsf_frequency_table_summarizer: BasicVSFFrequencyTableSummarizer,
    sample_vsf_frequency_table_1: pd.DataFrame,
    sample_vsf_frequency_table_2: pd.DataFrame,
    expected_vsf_frequency_table: pd.DataFrame
) -> None:
    frequency_added_table = vsf_frequency_table_summarizer.add_vsf_frequency([
        sample_vsf_frequency_table_1,
        sample_vsf_frequency_table_2
    ])

    ignore_columns = [
        "normalized_verb_frequency",
        "normalized_construction_frequency",
        "normalized_verb_construction_frequency"
    ]

    frequency_added_table = frequency_added_table.drop(columns=ignore_columns)
    expected_vsf_frequency_table = expected_vsf_frequency_table.drop(columns=ignore_columns)

    pd.testing.assert_frame_equal(
        frequency_added_table.reset_index(drop=True), expected_vsf_frequency_table.reset_index(drop=True)
    )

def test_re_normalize_frequencies(
    vsf_frequency_table_summarizer: BasicVSFFrequencyTableSummarizer,
    expected_vsf_frequency_table: pd.DataFrame
) -> None:
    frequency_added_table = expected_vsf_frequency_table.copy()

    # MEMO: 今回は normalization_unit が None (i.e., 1_000_000) の場合のテスト
    # TODO: 他の normalization_unit でもテストを書く
    re_normalized_table = vsf_frequency_table_summarizer.re_normalize_vsf_frequency(frequency_added_table)

    pd.testing.assert_frame_equal(
        re_normalized_table.reset_index(drop=True), expected_vsf_frequency_table.reset_index(drop=True)
    )

def test_summarize_vsf_frequency_table(
    vsf_frequency_table_summarizer: BasicVSFFrequencyTableSummarizer,
    sample_vsf_frequency_table_1: pd.DataFrame,
    sample_vsf_frequency_table_2: pd.DataFrame,
    expected_vsf_frequency_table: pd.DataFrame
) -> None:
    summarized_table = vsf_frequency_table_summarizer.summarize_vsf_frequency_table(
        [sample_vsf_frequency_table_1, sample_vsf_frequency_table_2]
    )

    pd.testing.assert_frame_equal(
        summarized_table.reset_index(drop=True), expected_vsf_frequency_table.reset_index(drop=True)
    )

import pandas as pd
import pytest

from vsf_freq_counter.pipeline.vsf_frequency_table_summarizer import BasicVSFFrequencyTableSummarizer


@pytest.fixture
def sample_vsf_frequency_table_1() -> pd.DataFrame:
    data = {
        "verb": ["have", "have", "make"],
        "construction": ["v", "v-obj", "v-obj"],
        "verb_construction": ["have_v", "have_v-obj", "make_v-obj"],
        "verb_frequency": [8000, 8000, 2000],
        "construction_frequency": [5000, 3000, 3000],
        "verb_construction_frequency": [5000, 3000, 2000],
        "normalized_verb_frequency": [625000, 375000, 1000000],
        "normalized_construction_frequency": [833333, 500000, 1000000],
        "normalized_verb_construction_frequency": [625000, 375000, 1000000],
    }

    return pd.DataFrame(data)

@pytest.fixture
def sample_vsf_frequency_table_2() -> pd.DataFrame:
    data = {
        "verb": ["have", "make", "make", "find"],
        "construction": ["v", "v-obj", "v-obj", "v-obj"],
        "verb_construction": ["have_v", "make_v-obj", "make_v-obj", "find_v-obj"],
        "verb_frequency": [6000, 4000, 4000, 2000],
        "construction_frequency": [4000, 4000, 4000, 2000],
        "verb_construction_frequency": [4000, 2000, 2000, 1000],
        "normalized_verb_frequency": [750000, 1000000, 1000000, 500000],
        "normalized_construction_frequency": [1000000, 1000000, 1000000, 500000],
        "normalized_verb_construction_frequency": [1000000, 500000, 500000, 250000],
    }

    return pd.DataFrame(data)

@pytest.fixture
def vsf_frequency_table_summarizer() -> BasicVSFFrequencyTableSummarizer:
    return BasicVSFFrequencyTableSummarizer()

def test_add_frequency_columns(
    vsf_frequency_table_summarizer: BasicVSFFrequencyTableSummarizer,
    sample_vsf_frequency_table_1: pd.DataFrame,
    sample_vsf_frequency_table_2: pd.DataFrame
) -> None:
    frequency_added_table = vsf_frequency_table_summarizer.summarize_vsf_frequency(
        sample_vsf_frequency_table_1,
        sample_vsf_frequency_table_2
    )

    expected_data = {
        "verb": ["have", "have", "make", "find"],
        "construction": ["v", "v-obj", "v-obj", "v-obj"],
        "verb_construction": ["have_v", "have_v-obj", "make_v-obj", "find_v-obj"],
        "verb_frequency": [14000, 8000, 6000, 2000],
        "construction_frequency": [9000, 7000, 7000, 2000],
        "verb_construction_frequency": [9000, 3000, 4000, 1000],
        "normalized_verb_frequency": [625000 + 750000, 375000, 1000000 + 1000000, 500000],
        "normalized_construction_frequency": [833333 + 1000000, 500000, 1000000 + 1000000, 500000],
        "normalized_verb_construction_frequency": [625000 + 1000000, 375000, 1000000 + 500000, 250000],
    }
    expected_frequency_added_table = pd.DataFrame(expected_data)

    pd.testing.assert_frame_equal(
        frequency_added_table.reset_index(drop=True), expected_frequency_added_table.reset_index(drop=True)
    )

def test_re_normalize_frequencies(
    vsf_frequency_table_summarizer: BasicVSFFrequencyTableSummarizer
) -> None:
    frequency_added_table = pd.DataFrame({
        "verb": ["have", "have", "make", "find"],
        "construction": ["v", "v-obj", "v-obj", "v-obj"],
        "verb_construction": ["have_v", "have_v-obj", "make_v-obj", "find_v-obj"],
        "verb_frequency": [14000, 8000, 6000, 2000],
        "construction_frequency": [9000, 7000, 7000, 2000],
        "verb_construction_frequency": [9000, 3000, 4000, 1000],
        "normalized_verb_frequency": [625000 + 750000, 375000, 1000000 + 1000000, 500000],
        "normalized_construction_frequency": [833333 + 1000000, 500000, 1000000 + 1000000, 500000],
        "normalized_verb_construction_frequency": [625000 + 1000000, 375000, 1000000 + 500000, 250000],
    })

    # MEMO: 今回は normalization_unit が None (i.e., 1_000_000) の場合のテスト
    # TODO: 他の normalization_unit でもテストを書く
    re_normalized_table = vsf_frequency_table_summarizer.re_normalize_vsf__frequency(frequency_added_table)

    expected_n_construction = 9000 + 3000 + 4000 + 1000
    expected_data = {
        "verb": ["have", "have", "make", "find"],
        "construction": ["v", "v-obj", "v-obj", "v-obj"],
        "verb_construction": ["have_v", "have_v-obj", "make_v-obj", "find_v-obj"],
        "verb_frequency": [14000, 8000, 6000, 2000],
        "construction_frequency": [9000, 7000, 7000, 2000],
        "verb_construction_frequency": [9000, 3000, 4000, 1000],
        "normalized_verb_frequency": [14000 / expected_n_construction * 1_000_000,
                                     8000 / expected_n_construction * 1_000_000,
                                     6000 / expected_n_construction * 1_000_000,
                                     2000 / expected_n_construction * 1_000_000],
        "normalized_construction_frequency": [9000 / expected_n_construction * 1_000_000,
                                            7000 / expected_n_construction * 1_000_000,
                                            7000 / expected_n_construction * 1_000_000,
                                            2000 / expected_n_construction * 1_000_000],
        "normalized_verb_construction_frequency": [9000 / expected_n_construction * 1_000_000,
                                                 3000 / expected_n_construction * 1_000_000,
                                                 4000 / expected_n_construction * 1_000_000,
                                                 1000 / expected_n_construction * 1_000_000],
    }
    expected_re_normalized_table = pd.DataFrame(expected_data)

    pd.testing.assert_frame_equal(
        re_normalized_table.reset_index(drop=True), expected_re_normalized_table.reset_index(drop=True)
    )

def test_summarize_vsf_frequency_table(
    vsf_frequency_table_summarizer: BasicVSFFrequencyTableSummarizer,
    sample_vsf_frequency_table_1: pd.DataFrame,
    sample_vsf_frequency_table_2: pd.DataFrame
) -> None:
    summarized_table = vsf_frequency_table_summarizer.summarize_vsf_frequency_table(
        [sample_vsf_frequency_table_1, sample_vsf_frequency_table_2]
    )

    expected_n_construction = 9000 + 3000 + 4000 + 1000
    expected_data = {
        "verb": ["have", "have", "make", "find"],
        "construction": ["v", "v-obj", "v-obj", "v-obj"],
        "verb_construction": ["have_v", "have_v-obj", "make_v-obj", "find_v-obj"],
        "verb_frequency": [14000, 8000, 6000, 2000],
        "construction_frequency": [9000, 7000, 7000, 2000],
        "verb_construction_frequency": [9000, 3000, 4000, 1000],
        "normalized_verb_frequency": [14000 / expected_n_construction * 1_000_000,
                                     8000 / expected_n_construction * 1_000_000,
                                     6000 / expected_n_construction * 1_000_000,
                                     2000 / expected_n_construction * 1_000_000],
        "normalized_construction_frequency": [9000 / expected_n_construction * 1_000_000,
                                            7000 / expected_n_construction * 1_000_000,
                                            7000 / expected_n_construction * 1_000_000,
                                            2000 / expected_n_construction * 1_000_000],
        "normalized_verb_construction_frequency": [9000 / expected_n_construction * 1_000_000,
                                                 3000 / expected_n_construction * 1_000_000,
                                                 4000 / expected_n_construction * 1_000_000,
                                                 1000 / expected_n_construction * 1_000_000],
    }
    expected_summarized_table = pd.DataFrame(expected_data)

    pd.testing.assert_frame_equal(
        summarized_table.reset_index(drop=True), expected_summarized_table.reset_index(drop=True)
    )

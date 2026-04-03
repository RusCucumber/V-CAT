import pandas as pd
import pytest

from vsf_freq_counter.vsf_frequency_corpus_builder import (
    RefinedTAASSCVACFrequencyCorpusBuilder,
    VerbTypeTaggedVSFFrequencyCorpusBuilder,
)


@pytest.fixture(scope="module")
def sample_document():

    doc = "I ate sushi. I eat rice everyday. I have to eat rice."

    print(f"sample document: {doc}")
    return doc

# TODO: fix expectation (have to eat の eat は mark-v-obj になる)
@pytest.fixture(scope="module")
def expectation():
    columns = [
        "verb", "construction", "verb_construction",
        "verb_frequency", "construction_frequency", "verb_construction_frequency",
        "normalized_verb_frequency", "normalized_construction_frequency", "normalized_verb_construction_frequency",
    ]

    data = [
        ["eat", "mark-v-obj", "eat_mark-v-obj", 3, 1, 1, 3 / 4 * 10, 1 / 4 * 10, 1 / 4 * 10],
        ["eat", "nsubj-v-obj", "eat_nsubj-v-obj", 3, 1, 1, 3 / 4 * 10, 1 / 4 * 10, 1 / 4 * 10],
        ["eat", "nsubj-v-obj-obl:tmod", "eat_nsubj-v-obj-obl:tmod", 3, 1, 1, 3 / 4 * 10, 1 / 4 * 10, 1 / 4 * 10],
        ["have", "nsubj-v-xcomp[to-inf]", "have_nsubj-v-xcomp[to-inf]", 1, 1, 1, 1 / 4 * 10, 1 / 4 * 10, 1 / 4 * 10],
    ]

    df = pd.DataFrame(data, columns=columns)
    df = df.set_index(["verb", "construction", "verb_construction"], drop=True)

    print(df)

    return df

@pytest.fixture(scope="module")
def vsf_frequency_corpus_creater():
    vsf_frequency_corpus_creater = RefinedTAASSCVACFrequencyCorpusBuilder(
        min_frequency=None,
        normalization_unit=10
    )

    return vsf_frequency_corpus_creater

def test_refined_corpus_builder_extracts_vsf_string_from_tuple(mocker):
    """construct() の新返り値（tuple リスト）から str を抽出して make_vsf_frequency_table に渡すことを検証する"""
    builder = RefinedTAASSCVACFrequencyCorpusBuilder(min_frequency=None, normalization_unit=10)

    mock_verb_list = []
    mock_vsf_result_list = [("nsubj-v-obj", []), (None, None), ("v-obj", [])]
    mocker.patch.object(
        builder._vsf_constructor,
        "construct",
        return_value=(mock_verb_list, mock_vsf_result_list)
    )

    captured_args = {}

    def capture_make(verb_list, vsf_string_list):
        captured_args["vsf_string_list"] = vsf_string_list
        return pd.DataFrame()

    mocker.patch.object(builder._vsf_frequency_table_maker, "make_vsf_frequency_table", side_effect=capture_make)

    builder.create_vsf_frequency_corpus("dummy")

    assert "vsf_string_list" in captured_args
    assert captured_args["vsf_string_list"] == ["nsubj-v-obj", None, "v-obj"]


def test_verb_tagged_corpus_builder_extracts_vsf_string_from_tuple(mocker):
    """VerbTypeTagged 版も同様に str を抽出して make_vsf_frequency_table に渡すことを検証する"""
    builder = VerbTypeTaggedVSFFrequencyCorpusBuilder(min_frequency=None, normalization_unit=10)

    mock_verb_list = []
    mock_vsf_result_list = [("v-nsubj", []), (None, None)]
    mocker.patch.object(
        builder._vsf_constructor,
        "construct",
        return_value=(mock_verb_list, mock_vsf_result_list)
    )

    captured_args = {}

    def capture_make(verb_list, vsf_string_list):
        captured_args["vsf_string_list"] = vsf_string_list
        return pd.DataFrame()

    mocker.patch.object(builder._vsf_frequency_table_maker, "make_vsf_frequency_table", side_effect=capture_make)

    builder.create_vsf_frequency_corpus("dummy")

    assert "vsf_string_list" in captured_args
    assert captured_args["vsf_string_list"] == ["v-nsubj", None]


def test_create_vsf_frequency_corpus(vsf_frequency_corpus_creater, sample_document, expectation):
    result = vsf_frequency_corpus_creater.create_vsf_frequency_corpus(sample_document)

    print(result)

    assert (result == expectation).all().all()

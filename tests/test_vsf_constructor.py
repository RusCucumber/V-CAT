import pytest
import spacy
from spacy.tokens import Doc

from vsf_freq_counter.pipeline.vsf_constructor import RefinedTAASSCVSFConstructor


@pytest.fixture(scope="module")
def vsf_constructor():
    vsf_constructor = RefinedTAASSCVSFConstructor()

    return vsf_constructor

@pytest.fixture(scope="module")
def sample_document():

    doc = "I ate sushi. I eat rice everyday. I have to eat rice."

    print(f"sample document: {doc}")
    return doc

@pytest.fixture(scope="module")
def expectations():
    nlp = spacy.load("en_ud_L1_combined_trf")
    doc_tmp = Doc(vocab=nlp.vocab, words=["ate", "eat", "have", "eat"], spaces=[True, True, True, False])

    verb_1 = doc_tmp[0]
    verb_2 = doc_tmp[1]
    verb_3 = doc_tmp[2]
    verb_4 = doc_tmp[3]

    verb_1.lemma_ = "eat"
    verb_2.lemma_ = "eat"
    verb_3.lemma_ = "have"
    verb_4.lemma_ = "eat"

    verb_list = [verb_1, verb_2, verb_3, verb_4]

    vsf_string_list = [
        "nsubj-v-obj",
        "nsubj-v-obj-obl:tmod",
        "nsubj-v-xcomp[to-inf]",
        "mark-v-obj"
    ]

    return verb_list, vsf_string_list


def test_vsf_constructor(vsf_constructor, sample_document, expectations):
    verb_list_expect, vsf_string_list_expect = expectations
    verb_list_result, vsf_string_list_result = vsf_constructor.construct(sample_document)

    print(f"verb_list_expect: {verb_list_expect}")
    print(f"verb_list_result: {verb_list_result}")

    print(f"vsf_string_list_expect: {vsf_string_list_expect}")
    print(f"vsf_string_list_result: {vsf_string_list_result}")

    # 1. 長さが同じか？
    assert len(verb_list_expect) == len(verb_list_result)
    assert len(vsf_string_list_expect) == len(vsf_string_list_result)

    # TODO: en_ud_L1_combined_trf に lemmatizer が実装されていない...
    # 2. 値が同じか？
    for verb_expect, verb_result in zip(verb_list_expect, verb_list_result):
        assert verb_expect.lemma_ == verb_result.lemma_

    assert vsf_string_list_expect ==vsf_string_list_result

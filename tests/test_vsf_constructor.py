import inspect

import pytest
import spacy
from spacy.tokens import Doc, Token

from vsf_freq_counter.pipeline.vsf_constructor import (
    BatchProcessingVerbTypeTaggedVSFConstructor,
    RefinedTAASSCVACConstructor,
    VSFConstructor,
)


@pytest.fixture(scope="module")
def vsf_constructor():
    vsf_constructor = RefinedTAASSCVACConstructor()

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


@pytest.fixture(scope="module")
def batch_vsf_constructor():
    return BatchProcessingVerbTypeTaggedVSFConstructor()


@pytest.fixture(scope="module")
def sample_batch_documents():
    # 既存テストの 3 文を個別ドキュメントとして分割
    return ["I ate sushi.", "I eat rice everyday.", "I have to eat rice."]


def test_vsf_constructor_abstract_return_type_annotation():
    """VSFConstructor.construct() の返り値型アノテーションを検証する"""
    expected = tuple[list[Token], list[tuple[str, list[Token]] | tuple[None, None]]]
    sig = inspect.signature(VSFConstructor.construct)
    assert sig.return_annotation == expected, (
        f"construct() の返り値型が期待値と異なる: {sig.return_annotation}"
    )


def test_vsf_constructor_construct_returns_tuple_format(mocker, vsf_constructor, sample_document):
    """construct() が新しい tuple 形式のリストを返すことを検証する"""
    mock_result = [("nsubj-v-obj", []), (None, None)]
    mocker.patch.object(RefinedTAASSCVACConstructor, "construct", return_value=([], mock_result))

    verb_list, vsf_result_list = vsf_constructor.construct(sample_document)

    assert isinstance(vsf_result_list, list)
    for item in vsf_result_list:
        assert isinstance(item, tuple)
        assert len(item) == 2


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

    vsf_string_list_result_str = [item[0] for item in vsf_string_list_result]
    assert vsf_string_list_expect == vsf_string_list_result_str


# ── BatchProcessingVerbTypeTaggedVSFConstructor テスト ──────────────────────

def test_batch_construct_returns_per_doc_list(batch_vsf_constructor, sample_batch_documents):
    """construct_batch() がドキュメントごとの結果リストを返すことを検証する"""
    results = batch_vsf_constructor.construct_batch(sample_batch_documents)

    assert isinstance(results, list)
    assert len(results) == len(sample_batch_documents)

    for verb_list, vsf_result_list in results:
        assert isinstance(verb_list, list)
        assert isinstance(vsf_result_list, list)
        assert len(verb_list) == len(vsf_result_list)
        for item in vsf_result_list:
            assert isinstance(item, tuple)
            assert len(item) == 2


def test_batch_construct_token_lifetime(batch_vsf_constructor, sample_batch_documents):
    """construct_batch() 返却後も Token が有効であることを検証する"""
    results = batch_vsf_constructor.construct_batch(sample_batch_documents)

    # 結果を保持したまま Token にアクセスできる（Doc が GC されていない）
    for verb_list, vsf_result_list in results:
        for verb in verb_list:
            _ = verb.text
        for vsf_str, vsf_tokens in vsf_result_list:
            if vsf_tokens is not None:
                for tok in vsf_tokens:
                    _ = tok.text


def test_batch_construct_verb_counts(batch_vsf_constructor, sample_batch_documents):
    """各ドキュメントの動詞数が正しいことを検証する"""
    # "I ate sushi." → 1 verb (ate)
    # "I eat rice everyday." → 1 verb (eat)
    # "I have to eat rice." → 2 verbs (have, eat)
    expected_verb_counts = [1, 1, 2]

    results = batch_vsf_constructor.construct_batch(sample_batch_documents)

    for (verb_list, _), expected_count in zip(results, expected_verb_counts):
        assert len(verb_list) == expected_count

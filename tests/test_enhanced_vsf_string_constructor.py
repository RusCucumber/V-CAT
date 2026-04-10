import pytest
import spacy
from spacy.tokens import Doc

from vsf_freq_counter.pipeline.vsf_constructor_modules.vsf_string_constructor import VerbTypeTaggedVSFStringConstuctor


@pytest.fixture(scope="module")
def nlp():
    nlp = spacy.load("en_ud_L1_combined_trf")
    return nlp


@pytest.fixture(scope="module")
def vsf_string_constructor():
    return VerbTypeTaggedVSFStringConstuctor()


def test_is_dep_conj(nlp, vsf_string_constructor):
    doc = Doc(vocab=nlp.vocab, words=["TEST", "TEST"], spaces=[True, False])

    conj_token = doc[0]
    conj_token.dep_ = "conj"

    non_conj_token = doc[1]
    non_conj_token.dep_ = "ROOT"

    assert vsf_string_constructor.is_dep_conj(conj_token)
    assert not vsf_string_constructor.is_dep_conj(non_conj_token)


def test_is_dep_compound_prt(nlp, vsf_string_constructor):
    doc = Doc(vocab=nlp.vocab, words=["TEST", "TEST"], spaces=[True, False])

    compound_prt_token = doc[0]
    compound_prt_token.dep_ = "compound:prt"

    non_compound_prt_token = doc[1]
    non_compound_prt_token.dep_ = "ROOT"

    assert vsf_string_constructor.is_dep_compound_prt(compound_prt_token)
    assert not vsf_string_constructor.is_dep_compound_prt(non_compound_prt_token)


def test_is_adverbial(nlp, vsf_string_constructor):
    doc = Doc(vocab=nlp.vocab, words=["TEST", "TEST"], spaces=[True, False])

    adv_token = doc[0]

    adv_deps = ["advcl", "advcl:relcl", "advmod", "obl", "obl:agent", "obl:tmod"]
    for dep in adv_deps:
        adv_token.dep_ = dep
        assert vsf_string_constructor.is_adverbial(adv_token)

    non_adv_token = doc[1]
    non_adv_token.dep_ = "ROOT"
    assert not vsf_string_constructor.is_adverbial(non_adv_token)

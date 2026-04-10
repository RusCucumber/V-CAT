import pytest
import spacy
from spacy.tokens import Doc

from vsf_freq_counter.pipeline.vsf_constructor_modules.vsf_string_constructor import (
    VerbTypeTaggedVSFStringConstuctor,  # noqa: F401
)


@pytest.fixture(scope="module")
def nlp():
    nlp = spacy.load("en_ud_L1_combined_trf")
    return nlp


@pytest.fixture(scope="module")
def vsf_string_constructor():
    return VerbTypeTaggedVSFStringConstuctor()


def test_is_conj(nlp, vsf_string_constructor):
    doc = Doc(vocab=nlp.vocab, words=["TEST", "TEST"], spaces=[True, False])

    conj_token = doc[0]
    conj_token.dep_ = "conj"

    non_conj_token = doc[1]
    non_conj_token.dep_ = "ROOT"

    assert vsf_string_constructor.is_dep_conj(conj_token) == True
    assert vsf_string_constructor.is_dep_conj(non_conj_token) == False

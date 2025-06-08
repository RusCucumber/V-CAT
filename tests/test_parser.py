import pytest
import spacy
from spacy.tokens import Doc

from vsf_freq_counter.pipeline.vsf_constructor_modules.parser import Parser, map_spacy_trf_depparse_2_udv2


@pytest.fixture
def udv2_dep_list():
    dep_list = [
        "ROOT", "acl", "xcomp", "advcl", "advmod",
        "oblagent", "amod", "appos", "cop", "aux",
        "auxpass", "case", "cc", "ccomp", "compound",
        "conj", "csubj", "csubjpass", "iobj", "dep",
        "det", "obj", "expl", "discourse", "mark",
        "discourse", "advmod", "nmod", "nmodtmod", "nsubj",
        "nsubjpass", "nummod", "obj", "parataxis", "pcomp",
        "nmod", "nmodposs", "ccpreconj", "det", "case",
        "compoundprt", "punct", "advmod", "aclrelcl", "xcomp"
    ]
    return dep_list

@pytest.fixture(scope="module")
def parser():
    return Parser()

@pytest.fixture
def doc_(parser, request):
    doc = Doc(vocab=parser.nlp.vocab, words=["MOCK_TOKEN"], spaces=[False])
    doc[0].dep_ = request.param
    return doc

@pytest.fixture
def token(parser, request):
    doc = Doc(vocab=parser.nlp.vocab, words=["MOCK_TOKEN"], spaces=[False])
    token = doc[0]
    token.dep_ = request.param
    return doc[0]

@pytest.mark.parametrize(("token", "expectation"), [
    ("ROOT", "ROOT"),
    ("acl", "acl"),
    ("acomp", "xcomp"),
    ("advcl", "advcl"),
    ("advmod", "advmod"),
    ("agent", "oblagent"),
    ("amod", "amod"),
    ("appos", "appos"),
    ("attr", "cop"),
    ("aux", "aux"),
    ("auxpass", "auxpass"),
    ("case", "case"),
    ("cc", "cc"),
    ("ccomp", "ccomp"),
    ("compound", "compound"),
    ("conj", "conj"),
    ("csubj", "csubj"),
    ("csubjpass", "csubjpass"),
    ("dative", "iobj"),
    ("dep", "dep"),
    ("det", "det"),
    ("dobj", "obj"),
    ("expl", "expl"),
    ("intj", "discourse"),
    ("mark", "mark"),
    ("meta", "discourse"),
    ("neg", "advmod"),
    ("nmod", "nmod"),
    ("npadvmod", "nmodtmod"),
    ("nsubj", "nsubj"),
    ("nsubjpass", "nsubjpass"),
    ("nummod", "nummod"),
    ("oprd", "obj"),
    ("parataxis", "parataxis"),
    ("pcomp", "pcomp"),
    ("pobj", "nmod"),
    ("poss", "nmodposs"),
    ("preconj", "ccpreconj"),
    ("predet", "det"),
    ("prep", "case"),
    ("prt", "compoundprt"),
    ("punct", "punct"),
    ("quantmod", "advmod"),
    ("relcl", "aclrelcl"),
    ("xcomp", "xcomp")
], indirect=["token"])
def test_map_spacy_trf_depparse_2_udv2(token, expectation):
    result = map_spacy_trf_depparse_2_udv2(token)

    print(f"\nspacy-trf:{token.dep_}")
    print(f"UD v2:    {result}")

    assert result == expectation

@pytest.mark.parametrize(("doc_", "expectation"), [
    ("ROOT", "ROOT"),
    ("acl", "acl"),
    ("acomp", "xcomp"),
    ("advcl", "advcl"),
    ("advmod", "advmod"),
    ("agent", "oblagent"),
    ("amod", "amod"),
    ("appos", "appos"),
    ("attr", "cop"),
    ("aux", "aux"),
    ("auxpass", "auxpass"),
    ("case", "case"),
    ("cc", "cc"),
    ("ccomp", "ccomp"),
    ("compound", "compound"),
    ("conj", "conj"),
    ("csubj", "csubj"),
    ("csubjpass", "csubjpass"),
    ("dative", "iobj"),
    ("dep", "dep"),
    ("det", "det"),
    ("dobj", "obj"),
    ("expl", "expl"),
    ("intj", "discourse"),
    ("mark", "mark"),
    ("meta", "discourse"),
    ("neg", "advmod"),
    ("nmod", "nmod"),
    ("npadvmod", "nmodtmod"),
    ("nsubj", "nsubj"),
    ("nsubjpass", "nsubjpass"),
    ("nummod", "nummod"),
    ("oprd", "obj"),
    ("parataxis", "parataxis"),
    ("pcomp", "pcomp"),
    ("pobj", "nmod"),
    ("poss", "nmodposs"),
    ("preconj", "ccpreconj"),
    ("predet", "det"),
    ("prep", "case"),
    ("prt", "compoundprt"),
    ("punct", "punct"),
    ("quantmod", "advmod"),
    ("relcl", "aclrelcl"),
    ("xcomp", "xcomp")
], indirect=["doc_"])
def test_token_set_extension(mocker, parser, doc_, expectation):
    mocker.patch.object(spacy.language.Language, "__call__", return_value=doc_)

    print(doc_)

    result = parser("MOCK_INPUT")

    for token in result:
        assert token._.dep_udv2_ == expectation

@pytest.mark.parametrize(("doc_str", "expected"),[
    (
        "He helps me solve this problem. He helps me solve this problem! He helps me solve this problem? ",
        [
            "He helps me solve this problem.",
            "He helps me solve this problem!",
            "He helps me solve this problem?"
        ]
    ),
    (
        "I enjoy reading books. You stopped to drink coffee. They ask me to share documents. I live in Tokyo. ",
        [
            "I enjoy reading books.",
            "You stopped to drink coffee.",
            "They ask me to share documents.",
            "I live in Tokyo."
        ]
    ),
    (
        "He is a professor. I had to study math. We should sleep now. ",
        [
            "He is a professor.",
            "I had to study math.",
            "We should sleep now."
        ]
    )
])
def test_eos_detection_performance(parser, doc_str, expected):
    doc = parser(doc_str)
    sentences = list(doc.sents)

    assert len(sentences) == len(expected) # 文の数が同じか？

    for sentence_pred, sentence_true in zip(sentences, expected):
        assert sentence_pred.text == sentence_true

@pytest.mark.parametrize(("doc_str"),[
    ("He helps me solve this problem. He helps me solve this problem! He helps me solve this problem? "),
    ("I enjoy reading books. You stopped to drink coffee. They ask me to share documents. I live in Tokyo. "),
    ("He is a professor. I had to study math. We should sleep now. ")
])
def test_integrated_depparse_maping(parser, udv2_dep_list, doc_str):
    doc = parser(doc_str)

    for token in doc:
        assert token._.dep_udv2_ in udv2_dep_list

#TODO: pos-tagging と parsing のテストもいつか実施したい

import pytest
import spacy
from spacy.tokens import Doc

from vsf_freq_counter.pipeline.vsf_constructor_modules.parser import (
    Parser,
    map_spacy_en_ud_L1_combined_trf_depparse_2_udv2,
)


@pytest.fixture
def udv2_dep_list():
    dep_list = [
        "ROOT", "acl", "acl:relcl", "advcl", "advcl:relcl", "advmod", "amod", "appos", "aux", "aux:pass",
        "case", "cc", "cc:preconj", "ccomp", "compound", "compound:prt", "conj", "cop", "csubj", "dep",
        "det", "det:predet", "discourse", "dislocated", "expl", "fixed", "flat", "goeswith", "iobj", "list",
        "mark", "nmod", "nmod:npmod", "nmod:poss", "nmod:tmod", "nsubj", "nsubj:outer", "nsubj:pass", "nummod", "obj",
        "obl", "obl:agent", "obl:npmod", "obl:tmod", "orphan", "parataxis", "punct", "reparandum", "vocative", "xcomp"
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
    ("ROOT", "ROOT"), ("acl", "acl"), ("acl:relcl", "acl:relcl"), ("advcl", "advcl"),
    ("advcl:relcl", "advcl:relcl"), ("advmod", "advmod"), ("amod", "amod"), ("appos", "appos"),
    ("aux", "aux"), ("aux:pass", "aux:pass"), ("case", "case"), ("cc", "cc"),
    ("cc:preconj", "cc:preconj"), ("ccomp", "ccomp"), ("compound", "compound"), ("compound:prt", "compound:prt"),
    ("conj", "conj"), ("cop", "cop"), ("csubj", "csubj"), ("dep", "dep"),
    ("det", "det"), ("det:predet", "det:predet"), ("discourse", "discourse"), ("dislocated", "dislocated"),
    ("expl", "expl"), ("fixed", "fixed"), ("flat", "flat"), ("goeswith", "goeswith"),
    ("iobj", "iobj"), ("list", "list"), ("mark", "mark"), ("nmod", "nmod"),
    ("nmod:npmod", "nmod:npmod"), ("nmod:poss", "nmod:poss"), ("nmod:tmod", "nmod:tmod"), ("nsubj", "nsubj"),
    ("nsubj:outer", "nsubj:outer"), ("nsubj:pass", "nsubj:pass"), ("nummod", "nummod"), ("obj", "obj"),
    ("obl", "obl"), ("obl:agent", "obl:agent"), ("obl:npmod", "obl:npmod"), ("obl:tmod", "obl:tmod"),
    ("orphan", "orphan"), ("parataxis", "parataxis"), ("punct", "punct"), ("reparandum", "reparandum"),
    ("vocative", "vocative"), ("xcomp", "xcomp")
], indirect=["token"])
def test_map_spacy_en_ud_L1_combined_trf_depparse_2_udv2(token, expectation):
    result = map_spacy_en_ud_L1_combined_trf_depparse_2_udv2(token)

    print(f"\nspacy-trf:{token.dep_}")
    print(f"UD v2:    {result}")

    assert result == expectation

@pytest.mark.parametrize(("doc_", "expectation"), [
    ("ROOT", "ROOT"), ("acl", "acl"), ("acl:relcl", "acl:relcl"), ("advcl", "advcl"),
    ("advcl:relcl", "advcl:relcl"), ("advmod", "advmod"), ("amod", "amod"), ("appos", "appos"),
    ("aux", "aux"), ("aux:pass", "aux:pass"), ("case", "case"), ("cc", "cc"),
    ("cc:preconj", "cc:preconj"), ("ccomp", "ccomp"), ("compound", "compound"), ("compound:prt", "compound:prt"),
    ("conj", "conj"), ("cop", "cop"), ("csubj", "csubj"), ("dep", "dep"),
    ("det", "det"), ("det:predet", "det:predet"), ("discourse", "discourse"), ("dislocated", "dislocated"),
    ("expl", "expl"), ("fixed", "fixed"), ("flat", "flat"), ("goeswith", "goeswith"),
    ("iobj", "iobj"), ("list", "list"), ("mark", "mark"), ("nmod", "nmod"),
    ("nmod:npmod", "nmod:npmod"), ("nmod:poss", "nmod:poss"), ("nmod:tmod", "nmod:tmod"), ("nsubj", "nsubj"),
    ("nsubj:outer", "nsubj:outer"), ("nsubj:pass", "nsubj:pass"), ("nummod", "nummod"), ("obj", "obj"),
    ("obl", "obl"), ("obl:agent", "obl:agent"), ("obl:npmod", "obl:npmod"), ("obl:tmod", "obl:tmod"),
    ("orphan", "orphan"), ("parataxis", "parataxis"), ("punct", "punct"), ("reparandum", "reparandum"),
    ("vocative", "vocative"), ("xcomp", "xcomp")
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

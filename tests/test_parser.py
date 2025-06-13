import pytest

from vsf_freq_counter.pipeline.vsf_constructor_modules.parser import EnUdL1CombinedTrfParser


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
    return EnUdL1CombinedTrfParser()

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
def test_is_dep_udv2(parser, udv2_dep_list, doc_str):
    doc = parser(doc_str)

    for token in doc:
        assert token.dep_ in udv2_dep_list

#TODO: pos-tagging と parsing のテストもいつか実施したい

import pytest

from vsf_freq_counter.pipeline.vsf_constructor_modules.parser import Parser


@pytest.fixture(scope="module")
def parser():
    return Parser()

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

#TODO: pos-tagging と parsing のテストもいつか実施したい

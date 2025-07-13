from contextlib import nullcontext

import pytest
import spacy
from spacy.tokens import Doc

from vsf_freq_counter.pipeline.vsf_constructor_modules.verb_dependent_token_identifier import (
    RightwardVerbDependentTokenIdentifier,
    TAASSCLikeVerbDependentTokenIdentifier,
)


@pytest.fixture(scope="module")
def nlp():
    return spacy.load("en_ud_L1_combined_trf")

@pytest.fixture
def doc(nlp):
    doc = Doc(
        nlp.vocab,
        words=["I", "had", "to", "study", "math", "and", "have", "dinner", "."],
        spaces=[True, True, True, True, True, True, True, False, False]
    )

    xpos = ["NN", "VB", "TO", "VB", "NN", "CC", "VB", "NN", "."]
    dep = ["nsubj", "aux", "mark", "ROOT", "obj", "conj", "ROOT", "obj", "punct"]
    lemma = ["I", "have", "to", "study", "math", "and", "have", "dinner", "."]
    head = [3, 3, 1, 3, 3, 3, 5, 6, 6]
    for idx, token in enumerate(doc):
        token.tag_ = xpos[idx]
        token.dep_ = dep[idx]
        token.lemma_ = lemma[idx]
        token.head = doc[head[idx]]

    return doc

@pytest.fixture
def token(nlp):
    doc = Doc(
        nlp.vocab,
        words=["MOCK_TOKEN"],
        spaces=[False]
    )

    return doc[0]

@pytest.mark.parametrize(("punct_dep_list", "expectation"), [
    pytest.param("default", nullcontext(), id="default"),
    pytest.param(["TEST"], nullcontext(), id="custom"),
    pytest.param(None, pytest.raises(TypeError), id="invalid"),
])
def test_init_verb_dependent_token_identifier(punct_dep_list, expectation):
    with expectation as excinfo:
        if punct_dep_list == "default":
            verb_dependent_token_identifier = TAASSCLikeVerbDependentTokenIdentifier()
            assert verb_dependent_token_identifier.punct_dep_list == ['punct', 'discourse']
            return

        verb_dependent_token_identifier = TAASSCLikeVerbDependentTokenIdentifier(punct_dep_list)

        if excinfo is None:
            assert verb_dependent_token_identifier.punct_dep_list == punct_dep_list
            return

        assert "value must be Collection[str]" in str(excinfo.value)


@pytest.fixture
def verb_dependent_token_identifier():
    return TAASSCLikeVerbDependentTokenIdentifier()

@pytest.fixture
def rightward_verb_dependent_token_identifier():
    return RightwardVerbDependentTokenIdentifier()

def test_is_punctuation(verb_dependent_token_identifier, doc):
    expectations = [False, False, False, False, False, False, False, False, True]

    for expectation, token in zip(expectations, doc):
        result = verb_dependent_token_identifier.is_punctuation(token)

        assert result == expectation

@pytest.mark.parametrize(("is_punctuation_res", "direction", "expectations"), [
    pytest.param(
        True,
        "lefts",
        [[], [], [], [], [], [], [], [], []],
        id="is_punctuation=True, token.lefts"
    ),
    pytest.param(
        True,
        "rights",
        [[], [], [], [], [], [], [], [], []],
        id="is_punctuation=True, token.rights"
    ),
    pytest.param(
        False,
        "lefts",
        [[], [], [], [0, 1], [], [], [], [], []],
        id="is_punctuation=False, token.lefts"
    ),
    pytest.param(
        False,
        "rights",
        [[], [2], [], [4, 5], [], [6], [7, 8], [], []],
        id="is_punctuation=False, token.rights"
    ),
])
def test_identify_eligible_adjacent_tokens(
    verb_dependent_token_identifier,
    doc,
    is_punctuation_res,
    direction,
    expectations,
    mocker
):
    mocker.patch.object(TAASSCLikeVerbDependentTokenIdentifier, "is_punctuation", return_value=is_punctuation_res)
    def get_expectation(expectation_indices, doc):
        expectation = []
        for expectation_idx in expectation_indices:
            expectation.append(doc[expectation_idx])

        return expectation

    for expectation_indices, token in zip(expectations, doc):
        expectation = get_expectation(expectation_indices, doc)

        if direction == "lefts":
            result = verb_dependent_token_identifier.identify_eligible_adjacent_tokens(token.lefts)
            print(result)
            assert result == expectation

        if direction == "rights":
            result = verb_dependent_token_identifier.identify_eligible_adjacent_tokens(token.rights)
            print(result)
            assert result == expectation

def test_identify_verb_dependent_tokens(verb_dependent_token_identifier, doc, token, mocker):
    mocker.patch.object(
        TAASSCLikeVerbDependentTokenIdentifier,
        "identify_eligible_adjacent_tokens",
        return_value=[token]
    )

    for verb in doc:
        expectation = [token, verb, token]

        result = verb_dependent_token_identifier.identify_verb_dependent_tokens(verb)

        print(result)
        assert result == expectation

def test_unit_identify_dependent_tokens_from_list(verb_dependent_token_identifier, doc, token, mocker):
    mocker.patch.object(TAASSCLikeVerbDependentTokenIdentifier, "identify_verb_dependent_tokens", return_value=[token])

    verb_list = []
    expectation = []
    for verb in doc:
        verb_list.append(verb)
        expectation.append([token])

    result = verb_dependent_token_identifier(verb_list)
    print(result)
    assert result == expectation

def test_integrated_identify_dependent_tokens_from_list(verb_dependent_token_identifier, doc):
    expectation_indices = [
        [0],
        [1, 2],
        [2],
        [0, 1, 3, 4, 5],
        [4],
        [5, 6],
        [6, 7],
        [7],
        [8]
    ]

    verb_list = []
    expectation = []
    for indices, verb in zip(expectation_indices, doc):
        verb_list.append(verb)

        verb_dependent_token = []
        for idx in indices:
            verb_dependent_token.append(doc[idx])
        expectation.append(verb_dependent_token)

    result = verb_dependent_token_identifier(verb_list)
    print(result)
    assert result == expectation


def test_integrated_identify_rightward_dependent_tokens_from_list(rightward_verb_dependent_token_identifier, doc):
    expectation_indices = [
        [0],
        [1, 2],
        [2],
        [3, 4, 5],
        [4],
        [5, 6],
        [6, 7],
        [7],
        [8]
    ]

    verb_list = []
    expectation = []
    for indices, verb in zip(expectation_indices, doc):
        verb_list.append(verb)

        verb_dependent_token = []
        for idx in indices:
            verb_dependent_token.append(doc[idx])
        expectation.append(verb_dependent_token)

    result = rightward_verb_dependent_token_identifier(verb_list)
    print(result)
    assert result == expectation

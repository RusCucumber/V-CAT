import numpy as np
import pytest
import spacy
from spacy.tokens import Doc, Token

from v_cat.pipeline.vsf_constructor_modules.verb_detector import TargetVerbDetector

Token.set_extension("dep_udv2_", default="", force=True)

default_verb_xpos_list = ["VB", "VBD", "VBG", "VBN", "VBP", "VBZ"]
default_ineligible_dependency_list = ["aux", "aux:pass", "nsubj", "nsubj:pass", "iobj", "amod"]
default_target_verb_list = None


@pytest.mark.parametrize(
    "verb_xpos_list",
    [
        pytest.param(default_verb_xpos_list, id="verb_xpos_list=default"),
        pytest.param(["TEST"], id="verb_xpos_list=list[str]"),
        pytest.param({"TEST"}, id="verb_xpos_list=set[str]"),
        pytest.param(("TEST", "TEST"), id="verb_xpos_list=tuple[str]"),
        pytest.param({"TEST": 0}, id="verb_xpos_list=dict[str, int]"),
        pytest.param(np.array(["TEST"]), id="verb_xpos_list=np.ndarray[str]"),
    ],
)
@pytest.mark.parametrize(
    "ineligible_dependency_list",
    [
        pytest.param(default_ineligible_dependency_list, id="ineligible_dependency_list=default"),
        pytest.param(["TEST"], id="ineligible_dependency_list=list[str]"),
        pytest.param({"TEST"}, id="ineligible_dependency_list=set[str]"),
        pytest.param(("TEST", "TEST"), id="ineligible_dependency_list=tuple[str]"),
        pytest.param({"TEST": 0}, id="ineligible_dependency_list=dict[str, int]"),
        pytest.param(np.array(["TEST"]), id="ineligible_dependency_list=np.ndarray[str]"),
    ],
)
@pytest.mark.parametrize(
    "target_verb_list",
    [
        pytest.param(default_target_verb_list, id="target_verb_list=default"),
        pytest.param(["TEST"], id="target_verb_list=list[str]"),
        pytest.param({"TEST"}, id="target_verb_list=set[str]"),
        pytest.param(("TEST", "TEST"), id="target_verb_list=tuple[str]"),
        pytest.param({"TEST": 0}, id="target_verb_list=dict[str, int]"),
        pytest.param(np.array(["TEST"]), id="target_verb_list=np.ndarray[str]"),
    ],
)
def test_init_target_verb_detector_valid_case(verb_xpos_list, ineligible_dependency_list, target_verb_list):
    print(f"verb_xpos_list = {verb_xpos_list}")
    print(f"ineligible_dependency_list = {ineligible_dependency_list}")
    print(f"target_verb_list = {target_verb_list}")

    target_verb_detector = TargetVerbDetector(verb_xpos_list, ineligible_dependency_list, target_verb_list)

    assert all(a == b for a, b in zip(verb_xpos_list, target_verb_detector.verb_xpos_list))
    assert all(a == b for a, b in zip(ineligible_dependency_list, target_verb_detector.ineligible_dependency_list))

    if target_verb_list is None:
        assert target_verb_detector.target_verb_list is None
        return

    assert all(a == b for a, b in zip(target_verb_list, target_verb_detector.target_verb_list))  # type: ignore


@pytest.mark.parametrize(
    ("verb_xpos_list"),
    [
        pytest.param(0, id="verb_xpos_list=int"),
        pytest.param("TEST", id="verb_xpos_list=str"),
        pytest.param(None, id="verb_xpos_list=None"),
        pytest.param([0, 1], id="verb_xpos_list=Collection[int]"),
        pytest.param(["TEST", 0], id="verb_xpos_list=Collection[Any]"),
    ],
)
@pytest.mark.parametrize(
    ("ineligible_dependency_list"),
    [
        pytest.param(0, id="ineligible_dependency_list=int"),
        pytest.param("TEST", id="ineligible_dependency_list=str"),
        pytest.param(None, id="ineligible_dependency_list=None"),
        pytest.param([0, 1], id="ineligible_dependency_list=Collection[int]"),
        pytest.param(["TEST", 0], id="ineligible_dependency_list=Collection[Any]"),
    ],
)
@pytest.mark.parametrize(
    ("target_verb_list"),
    [
        pytest.param(0, id="target_verb_list=int"),
        pytest.param("TEST", id="target_verb_list=str"),
        pytest.param([0, 1], id="target_verb_list=Collection[int]"),
        pytest.param(["TEST", 0], id="target_verb_list=Collection[Any]"),
    ],
)
def test_init_target_verb_detector_invalid_case(verb_xpos_list, ineligible_dependency_list, target_verb_list):
    print(f"verb_xpos_list = {verb_xpos_list}")
    print(f"ineligible_dependency_list = {ineligible_dependency_list}")
    print(f"target_verb_list = {target_verb_list}")

    with pytest.raises(TypeError) as excinfo:
        TargetVerbDetector(verb_xpos_list, ineligible_dependency_list, target_verb_list)
        assert "value must be Collection[str]" in str(excinfo.value)


@pytest.fixture(scope="module")
def nlp():
    return spacy.load("en_ud_trf_l1")


@pytest.fixture
def token_w_xpos(nlp, request):
    doc = Doc(nlp.vocab, words=["TOKEN"], spaces=[False])
    token = doc[0]
    token.tag_ = request.param

    return token


@pytest.mark.parametrize(
    ("token_w_xpos", "expectation"),
    [
        # 動詞
        pytest.param("VB", True, id="true_case(VB)"),
        pytest.param("VBD", True, id="true_case(VBD)"),
        pytest.param("VBG", True, id="true_case(VBG)"),
        pytest.param("VBP", True, id="true_case(VBP)"),
        pytest.param("VBZ", True, id="true_case(VBZ)"),
        # 動詞以外
        pytest.param("NN", False, id="false_case(NN)"),
    ],
    indirect=["token_w_xpos"],
)
def test_is_verb(token_w_xpos, expectation):
    target_verb_detector = TargetVerbDetector()

    assert target_verb_detector.is_verb(token_w_xpos) == expectation


@pytest.fixture
def token_w_dep(nlp, request):
    doc = Doc(nlp.vocab, words=["TOKEN"], spaces=[False])
    token = doc[0]
    token.dep_ = request.param

    return token


@pytest.mark.parametrize(
    ("token_w_dep", "expectation"),
    [
        # 対象外の動詞
        pytest.param("aux", False, id="false_case(aux)"),
        pytest.param("aux:pass", False, id="false_case(aux:pass)"),
        pytest.param("nsubj", False, id="false_case(nsubj)"),
        pytest.param("nsubj:pass", False, id="false_case(nsubj:pass)"),
        pytest.param("iobj", False, id="false_case(iobj)"),
        pytest.param("iobj", False, id="false_case(iobj)"),
        # 対象の動詞
        pytest.param("ROOT", True, id="true_case(ROOT)"),
    ],
    indirect=["token_w_dep"],
)
def test_is_eligible(token_w_dep, expectation):
    target_verb_detector = TargetVerbDetector()

    assert target_verb_detector.is_eligible_verb(token_w_dep) == expectation


@pytest.fixture
def token_w_word(nlp, request):
    doc = Doc(nlp.vocab, words=[request.param], spaces=[False])
    token = doc[0]
    token.lemma_ = request.param

    print(token.text)

    return token


@pytest.mark.parametrize(
    ("token_w_word", "expectation"),
    [
        # 対象外の動詞
        pytest.param("TARGET", True, id="true_case"),
        # 対象の動詞
        pytest.param("NA", False, id="false_case"),
    ],
    indirect=["token_w_word"],
)
def test_is_target_verb(token_w_word, expectation):
    target_verb_detector_wo_list = TargetVerbDetector()
    target_verb_detector_w_list = TargetVerbDetector(target_verb_list=["TARGET"])

    assert target_verb_detector_wo_list.is_target_verb(token_w_word)
    assert target_verb_detector_w_list.is_target_verb(token_w_word) == expectation


@pytest.fixture
def doc(nlp):
    doc = Doc(
        nlp.vocab,
        words=["I", "had", "to", "study", "math", "and", "have", "dinner", "."],
        spaces=[True, True, True, True, True, True, True, False, False],
    )

    xpos = ["NN", "VB", "TO", "VB", "NN", "CC", "VB", "NN", "."]
    dep = ["nsubj", "aux", "mark", "ROOT", "obj", "conj", "ROOT", "obj", "punct"]
    lemma = ["I", "have", "to", "study", "math", "and", "have", "dinner", "."]
    for idx, token in enumerate(doc):
        token.tag_ = xpos[idx]
        token.dep_ = dep[idx]
        token.lemma_ = lemma[idx]

    return doc


@pytest.mark.parametrize(
    ("is_verb_res", "is_eligible_res", "is_target_res", "expectation"),
    [
        pytest.param(True, True, True, [0, 1, 2, 3, 4, 5, 6, 7, 8], id="[mock] True|True|True"),
        pytest.param(True, True, False, [], id="[mock] True|True|False"),
        pytest.param(True, False, True, [], id="[mock] True|False|True"),
        pytest.param(True, False, False, [], id="[mock] True|False|False"),
        pytest.param(False, True, True, [], id="[mock] False|True|True"),
        pytest.param(False, True, False, [], id="[mock] False|True|False"),
        pytest.param(False, False, True, [], id="[mock] False|False|True"),
        pytest.param(False, False, False, [], id="[mock] False|False|False"),
    ],
)
def test_unit_detect_verbs(doc, mocker, is_verb_res, is_eligible_res, is_target_res, expectation):
    mocker.patch.object(TargetVerbDetector, "is_verb", return_value=is_verb_res)
    mocker.patch.object(TargetVerbDetector, "is_eligible_verb", return_value=is_eligible_res)
    mocker.patch.object(TargetVerbDetector, "is_target_verb", return_value=is_target_res)

    verb_list_true = []
    for idx in expectation:
        verb_list_true.append(doc[idx])

    target_verb_detector_wo_list = TargetVerbDetector()
    verb_list_result = target_verb_detector_wo_list(doc)
    assert verb_list_result == verb_list_true

    target_verb_detector_w_list = TargetVerbDetector(target_verb_list=["study"])
    verb_list_result = target_verb_detector_w_list(doc)
    assert verb_list_result == verb_list_true


# detect_verb メソッドの統合テスト
@pytest.mark.parametrize(
    ("target_verb_list", "expectation"),
    [
        pytest.param(None, [3, 6], id="w/o target_verb_list"),
        pytest.param(["study"], [3], id="w target_verb_list"),
    ],
)
def test_integrated_detect_verbs(doc, target_verb_list, expectation):
    verb_list_true = []
    for idx in expectation:
        verb_list_true.append(doc[idx])

    target_verb_detector = TargetVerbDetector(target_verb_list=target_verb_list)
    assert target_verb_detector(doc) == verb_list_true

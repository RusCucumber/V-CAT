import inspect

import pytest
import spacy
from spacy.tokens import Doc, Token

from vsf_freq_counter.pipeline.vsf_constructor_modules.vsf_string_constructor import (
    VerbTypeTaggedVSFStringConstuctor,
    VSFStringConstructor,
)


def test_vsf_string_constructor_abstract_return_type_annotations():
    """VSFStringConstructor 抽象クラスのメソッド返り値型アノテーションを検証する"""
    expected_single = tuple[str, list[Token]] | tuple[None, None]
    expected_list = list[tuple[str, list[Token]] | tuple[None, None]]

    sig_construct = inspect.signature(VSFStringConstructor.construct_vsf_string)
    assert sig_construct.return_annotation == expected_single, (
        f"construct_vsf_string の返り値型が期待値と異なる: {sig_construct.return_annotation}"
    )

    sig_from_list = inspect.signature(VSFStringConstructor.construct_vsf_string_from_list)
    assert sig_from_list.return_annotation == expected_list, (
        f"construct_vsf_string_from_list の返り値型が期待値と異なる: {sig_from_list.return_annotation}"
    )

    sig_call = inspect.signature(VSFStringConstructor.__call__)
    assert sig_call.return_annotation == expected_list, (
        f"__call__ の返り値型が期待値と異なる: {sig_call.return_annotation}"
    )


@pytest.fixture(scope="module")
def nlp():
    nlp = spacy.load("en_ud_L1_combined_trf")
    return nlp


@pytest.fixture(scope="module")
def vsf_string_constructor():
    return VerbTypeTaggedVSFStringConstuctor()


def test_validate_verb_and_verb_dependent_token_list_pair(nlp, vsf_string_constructor):
    doc = Doc(vocab=nlp.vocab, words=["TEST", "TEST"], spaces=[True, False])
    verb = doc[0]
    token = doc[1]

    ### Valid Case ###
    # 1. verb_dependent_token_list=[verb]
    verb_dependent_token_list = [verb]
    result_1 = vsf_string_constructor.validate_verb_and_verb_dependent_token_list_pair(verb, verb_dependent_token_list)
    assert result_1 is None

    # 2. verb_dependent_token_list=[verb, token]
    verb_dependent_token_list = [verb, token]
    result_2 = vsf_string_constructor.validate_verb_and_verb_dependent_token_list_pair(verb, verb_dependent_token_list)
    assert result_2 is None

    # 3. verb_dependent_token_list=[token, verb]
    verb_dependent_token_list = [token, verb]
    result_3 = vsf_string_constructor.validate_verb_and_verb_dependent_token_list_pair(verb, verb_dependent_token_list)
    assert result_3 is None

    ### Invalid Case ###
    # 4. verb_dependent_tokne_list=[]
    verb_dependent_token_list = []
    with pytest.raises(ValueError):
        vsf_string_constructor.validate_verb_and_verb_dependent_token_list_pair(verb, verb_dependent_token_list)

    # 5. verb_dependent_tokne_list=[token]
    verb_dependent_token_list = [token]
    with pytest.raises(ValueError):
        vsf_string_constructor.validate_verb_and_verb_dependent_token_list_pair(verb, verb_dependent_token_list)

    # 6. verb_dependent_tokne_list=[verb, verb]
    verb_dependent_token_list = [verb, verb]
    with pytest.raises(ValueError):
        vsf_string_constructor.validate_verb_and_verb_dependent_token_list_pair(verb, verb_dependent_token_list)


def test_is_eligible_for_vsf_construction(nlp, vsf_string_constructor):
    doc = Doc(vocab=nlp.vocab, words=["TEST", "TEST", "TEST"], spaces=[True, True, False])
    verb = doc[0]

    ### True を返す場合 ###
    # 1. verb_dependent_token_list が2語以上
    ## 1a. len(verb_dependent_token_list) == 3
    verb_dependent_token_1a = [doc[0], doc[1], doc[2]]
    assert vsf_string_constructor.is_eligible_for_vsf_construction(verb_dependent_token_1a)

    ## 1b. len(verb_dependent_token_list) == 2
    verb_dependent_token_1b = [doc[0], doc[1]]
    assert vsf_string_constructor.is_eligible_for_vsf_construction(verb_dependent_token_1b)

    # 2. verb_dependent_token_list が1語で，かつ，be動詞でない
    verb.lemma_ = "eat"
    verb_dependent_token_2 = [verb]
    assert vsf_string_constructor.is_eligible_for_vsf_construction(verb_dependent_token_2)

    # 3. verb_dependent_token_list が1語で，かつ infinitive でない
    for non_inf_verb_tag in ["VBD", "VBG", "VBN", "VBP", "VBZ"]:
        verb.tag_ = non_inf_verb_tag
        verb_dependent_token_3 = [verb]
        assert vsf_string_constructor.is_eligible_for_vsf_construction(verb_dependent_token_3)

    ### False を返す場合 ###
    # 4. verb_dependent_token_list が1語で，かつ，be動詞
    verb.lemma_ = "be"
    verb_dependent_token_4 = [verb]
    assert not vsf_string_constructor.is_eligible_for_vsf_construction(verb_dependent_token_4)

    # 5. verb_dependent_token_list が1語で，かつ，infinitive
    verb.tag_ = "VB"
    verb_dependent_token_5 = [verb]
    assert not vsf_string_constructor.is_eligible_for_vsf_construction(verb_dependent_token_5)


def test_classify_verb_or_copula(nlp, vsf_string_constructor):
    doc = Doc(vocab=nlp.vocab, words=["TEST"], spaces=[True])
    verb = doc[0]

    ### v を返す場合 ###
    verb.dep_ = "ROOT"
    assert vsf_string_constructor.classify_verb_or_copula(verb) == "v"

    ### vcop を返す場合 ###
    verb.dep_ = "cop"
    assert vsf_string_constructor.classify_verb_or_copula(verb) == "vcop"


# TODO: merge 後に mocker で type check を True にする
@pytest.mark.parametrize(
    ("target_dep", "target_pos", "token_tag", "expectation"),
    [
        pytest.param(["nsubj"], ["PRP"], ("nsubj", "PRP"), True, id="[True case] token.dep_=nsubj, token.tag_=PRP"),
        pytest.param(
            ["xcomp"], ["PRP"], ("nsubj", "PRP"), False, id="[False case 1] token.dep_=nsubj, token.tag_=PRP"
        ),
        pytest.param(["nsubj"], ["NN"], ("nsubj", "PRP"), False, id="[False case 2] token.dep_=nsubj, token.tag_=PRP"),
        pytest.param(["xcomp"], ["NN"], ("nsubj", "PRP"), False, id="[False case 3] token.dep_=nsubj, token.tag_=PRP"),
        pytest.param(
            ["nsubj"], ["PRP"], ("xcomp", "PRP"), False, id="[False case 4] token.dep_=xcomp, token.tag_=PRP"
        ),
        pytest.param(["nsubj"], ["PRP"], ("nsubj", "NN"), False, id="[False case 5] token.dep_=nsubj, token.tag_=NN"),
        pytest.param(["nsubj"], ["PRP"], ("xcomp", "NN"), False, id="[False case 6] token.dep_=xcomp, token.tag_=NN"),
    ],
)
def test_does_token_satisfy_dependency_and_pos_condition(
    nlp, vsf_string_constructor, target_dep, target_pos, token_tag, expectation
):
    doc = Doc(vocab=nlp.vocab, words=["TEST"], spaces=[True])
    token = doc[0]
    token.dep_ = token_tag[0]
    token.tag_ = token_tag[1]

    result = vsf_string_constructor.does_token_satisfy_dependency_and_pos_condition(token, target_dep, target_pos)
    assert result == expectation


@pytest.mark.parametrize("dep_", ["xcomp", "ccomp"])
@pytest.mark.parametrize("tag_", ["NN", "NNP", "NNPS", "NNS", "PRP", "PRP$", "CD", "DT"])
def test_is_complement_noun_true_case(nlp, vsf_string_constructor, dep_, tag_):
    doc = Doc(vocab=nlp.vocab, words=["TEST"], spaces=[True])
    token = doc[0]
    token.dep_ = dep_
    token.tag_ = tag_

    result = vsf_string_constructor.is_complement_noun(token)
    assert result


@pytest.mark.parametrize(
    "dep_",
    [
        "ROOT",
        "acl",
        "acl:relcl",
        "advcl",
        "advcl:relcl",
        "advmod",
        "amod",
        "appos",
        "aux",
        "aux:pass",
        "case",
        "cc",
        "cc:preconj",
        "compound",
        "compound:prt",
        "conj",
        "cop",
        "csubj",
        "dep",
        "det",
        "det:predet",
        "discourse",
        "dislocated",
        "expl",
        "fixed",
        "flat",
        "goeswith",
        "iobj",
        "list",
        "mark",
        "nmod",
        "nmod:npmod",
        "nmod:poss",
        "nmod:tmod",
        "nsubj",
        "nsubj:outer",
        "nsubj:pass",
        "nummod",
        "obj",
        "obl",
        "obl:agent",
        "obl:npmod",
        "obl:tmod",
        "orphan",
        "parataxis",
        "punct",
        "reparandum",
        "vocative",
    ],
)
@pytest.mark.parametrize(
    "tag_",
    [
        "CC",
        "EX",
        "FW",
        "IN",
        "JJ",
        "JJR",
        "JJS",
        "LS",
        "MD",
        "PDT",
        "POS",
        "RB",
        "RBR",
        "RBS",
        "RP",
        "SYM",
        "TO",
        "UH",
        "VB",
        "VBD",
        "VBG",
        "VBN",
        "VBP",
        "VBZ",
        "WDT",
        "WP",
        "WP$",
        "WRB",
    ],
)
def test_is_complement_noun_false_case(nlp, vsf_string_constructor, dep_, tag_):
    doc = Doc(vocab=nlp.vocab, words=["TEST"], spaces=[True])
    token = doc[0]
    token.dep_ = dep_
    token.tag_ = tag_

    result = vsf_string_constructor.is_complement_noun(token)
    assert not result


@pytest.mark.parametrize("dep_", ["aux", "aux:pass"])
@pytest.mark.parametrize(
    "tag_",
    [
        "CC",
        "CD",
        "DT",
        "EX",
        "FW",
        "IN",
        "JJ",
        "JJR",
        "JJS",
        "LS",
        "MD",
        "NN",
        "NNS",
        "NNP",
        "NNPS",
        "PDT",
        "POS",
        "PRP",
        "PRP$",
        "RB",
        "RBR",
        "RBS",
        "RP",
        "SYM",
        "TO",
        "UH",
        "VB",
        "VBD",
        "VBG",
        "VBN",
        "VBP",
        "VBZ",
        "WDT",
        "WP",
        "WP$",
        "WRB",
    ],
)
def test_is_auxiliary_token_true_case(nlp, vsf_string_constructor, dep_, tag_):
    doc = Doc(vocab=nlp.vocab, words=["TEST"], spaces=[True])
    token = doc[0]
    token.dep_ = dep_
    token.tag_ = tag_

    result = vsf_string_constructor.is_auxiliary_token(token)
    assert result


@pytest.mark.parametrize(
    "dep_",
    [
        "ROOT",
        "acl",
        "acl:relcl",
        "advcl",
        "advcl:relcl",
        "advmod",
        "amod",
        "appos",
        "case",
        "cc",
        "cc:preconj",
        "ccomp",
        "compound",
        "compound:prt",
        "conj",
        "cop",
        "csubj",
        "dep",
        "det",
        "det:predet",
        "discourse",
        "dislocated",
        "expl",
        "fixed",
        "flat",
        "goeswith",
        "iobj",
        "list",
        "mark",
        "nmod",
        "nmod:npmod",
        "nmod:poss",
        "nmod:tmod",
        "nsubj",
        "nsubj:outer",
        "nsubj:pass",
        "nummod",
        "obj",
        "obl",
        "obl:agent",
        "obl:npmod",
        "obl:tmod",
        "orphan",
        "parataxis",
        "punct",
        "reparandum",
        "vocative",
        "xcomp",
    ],
)
@pytest.mark.parametrize(
    "tag_",
    [
        "CC",
        "CD",
        "DT",
        "EX",
        "FW",
        "IN",
        "JJ",
        "JJR",
        "JJS",
        "LS",
        "MD",
        "NN",
        "NNS",
        "NNP",
        "NNPS",
        "PDT",
        "POS",
        "PRP",
        "PRP$",
        "RB",
        "RBR",
        "RBS",
        "RP",
        "SYM",
        "TO",
        "UH",
        "VB",
        "VBD",
        "VBG",
        "VBN",
        "VBP",
        "VBZ",
        "WDT",
        "WP",
        "WP$",
        "WRB",
    ],
)
def test_is_auxiliary_token_false_case(nlp, vsf_string_constructor, dep_, tag_):
    doc = Doc(vocab=nlp.vocab, words=["TEST"], spaces=[True])
    token = doc[0]
    token.dep_ = dep_
    token.tag_ = tag_

    result = vsf_string_constructor.is_auxiliary_token(token)
    assert not result


@pytest.mark.parametrize("dep_", ["ccomp", "xcomp"])
@pytest.mark.parametrize("tag_", ["VB", "VBD", "VBG", "VBN", "VBP", "VBZ"])
def test_is_complement_verb_true_case(nlp, vsf_string_constructor, dep_, tag_):
    doc = Doc(vocab=nlp.vocab, words=["TEST"], spaces=[True])
    token = doc[0]
    token.dep_ = dep_
    token.tag_ = tag_

    result = vsf_string_constructor.is_complement_verb(token)
    assert result


@pytest.mark.parametrize(
    "dep_",
    [
        "ROOT",
        "acl",
        "acl:relcl",
        "advcl",
        "advcl:relcl",
        "advmod",
        "amod",
        "appos",
        "aux",
        "aux:pass",
        "case",
        "cc",
        "cc:preconj",
        "compound",
        "compound:prt",
        "conj",
        "cop",
        "csubj",
        "dep",
        "det",
        "det:predet",
        "discourse",
        "dislocated",
        "expl",
        "fixed",
        "flat",
        "goeswith",
        "iobj",
        "list",
        "mark",
        "nmod",
        "nmod:npmod",
        "nmod:poss",
        "nmod:tmod",
        "nsubj",
        "nsubj:outer",
        "nsubj:pass",
        "nummod",
        "obj",
        "obl",
        "obl:agent",
        "obl:npmod",
        "obl:tmod",
        "orphan",
        "parataxis",
        "punct",
        "reparandum",
        "vocative",
    ],
)
@pytest.mark.parametrize(
    "tag_",
    [
        "CC",
        "CD",
        "DT",
        "EX",
        "FW",
        "IN",
        "JJ",
        "JJR",
        "JJS",
        "LS",
        "MD",
        "NN",
        "NNS",
        "NNP",
        "NNPS",
        "PDT",
        "POS",
        "PRP",
        "PRP$",
        "RB",
        "RBR",
        "RBS",
        "RP",
        "SYM",
        "TO",
        "UH",
        "WDT",
        "WP",
        "WP$",
        "WRB",
    ],
)
def test_is_complement_verb_false_case(nlp, vsf_string_constructor, dep_, tag_):
    doc = Doc(vocab=nlp.vocab, words=["TEST"], spaces=[True])
    token = doc[0]
    token.dep_ = dep_
    token.tag_ = tag_

    result = vsf_string_constructor.is_complement_verb(token)
    assert not result


def test_is_to_infinitive_true_case(nlp, vsf_string_constructor):
    doc = Doc(vocab=nlp.vocab, words=["TEST", "TEST"], spaces=[True, False])

    left_token = doc[0]
    left_token.tag_ = "TO"
    left_token.head = doc[1]

    verb = doc[1]
    verb.tag_ = "VB"
    verb.head = verb

    result = vsf_string_constructor.is_to_infinitive(verb)
    assert result


def test_is_to_infinitive_false_case(nlp, vsf_string_constructor):
    doc = Doc(vocab=nlp.vocab, words=["TEST", "TEST"], spaces=[True, False])

    # 1. 動詞の品詞タグが "VB" の場合
    # 1a. lefts が空の場合
    verb = doc[1]
    verb.tag_ = "VB"

    result_1a = vsf_string_constructor.is_to_infinitive(verb)
    assert not result_1a

    # 1b. lefts に TO 以外のタグがある場合
    left_token = doc[0]
    left_token.head = doc[1]

    tag_list_wo_TO = [
        "CC",
        "CD",
        "DT",
        "EX",
        "FW",
        "IN",
        "JJ",
        "JJR",
        "JJS",
        "LS",
        "MD",
        "NN",
        "NNS",
        "NNP",
        "NNPS",
        "PDT",
        "POS",
        "PRP",
        "PRP$",
        "RB",
        "RBR",
        "RBS",
        "RP",
        "SYM",
        "UH",
        "VB",
        "VBD",
        "VBG",
        "VBN",
        "VBP",
        "VBZ",
        "WDT",
        "WP",
        "WP$",
        "WRB",
    ]

    for left_token_tag_ in tag_list_wo_TO:
        left_token.tag_ = left_token_tag_
        result_1b = vsf_string_constructor.is_to_infinitive(verb)
        assert not result_1b

    # 2. 動詞の品詞タグが "VB" 以外の場合
    tag_list_wo_VB = [
        "CC",
        "CD",
        "DT",
        "EX",
        "FW",
        "IN",
        "JJ",
        "JJR",
        "JJS",
        "LS",
        "MD",
        "NN",
        "NNS",
        "NNP",
        "NNPS",
        "PDT",
        "POS",
        "PRP",
        "PRP$",
        "RB",
        "RBR",
        "RBS",
        "RP",
        "SYM",
        "TO",
        "UH",
        "VBD",
        "VBG",
        "VBN",
        "VBP",
        "VBZ",
        "WDT",
        "WP",
        "WP$",
        "WRB",
    ]

    for verb_tag_ in tag_list_wo_VB:
        # 2a. left が空の場合
        verb.tag_ = verb_tag_
        left_token.head = left_token
        result_2a = vsf_string_constructor.is_to_infinitive(verb)
        assert not result_2a

        # 2b. left が TO の場合: VB 以外でも TO が直左にある場合は True を返す (修正後の正しい挙動)
        left_token.head = verb
        left_token.tag_ = "TO"
        result_2b = vsf_string_constructor.is_to_infinitive(verb)
        assert result_2b

        # 2c. left が TO 以外の場合
        tag_list_wo_TO = [
            "CC",
            "CD",
            "DT",
            "EX",
            "FW",
            "IN",
            "JJ",
            "JJR",
            "JJS",
            "LS",
            "MD",
            "NN",
            "NNS",
            "NNP",
            "NNPS",
            "PDT",
            "POS",
            "PRP",
            "PRP$",
            "RB",
            "RBR",
            "RBS",
            "RP",
            "SYM",
            "UH",
            "VB",
            "VBD",
            "VBG",
            "VBN",
            "VBP",
            "VBZ",
            "WDT",
            "WP",
            "WP$",
            "WRB",
        ]
        for left_token_tag_ in tag_list_wo_TO:
            left_token.tag_ = left_token_tag_
            result_2c = vsf_string_constructor.is_to_infinitive(verb)
            assert not result_2c


def test_is_gerund_true_case(nlp, vsf_string_constructor):
    doc = Doc(vocab=nlp.vocab, words=["TEST"], spaces=[False])
    verb = doc[0]
    verb.tag_ = "VBG"

    result = vsf_string_constructor.is_gerund(verb)
    assert result


@pytest.mark.parametrize(
    "tag_",
    [
        "CC",
        "CD",
        "DT",
        "EX",
        "FW",
        "IN",
        "JJ",
        "JJR",
        "JJS",
        "LS",
        "MD",
        "NN",
        "NNS",
        "NNP",
        "NNPS",
        "PDT",
        "POS",
        "PRP",
        "PRP$",
        "RB",
        "RBR",
        "RBS",
        "RP",
        "SYM",
        "TO",
        "UH",
        "VB",
        "VBD",
        "VBN",
        "VBP",
        "VBZ",
        "WDT",
        "WP",
        "WP$",
        "WRB",
    ],
)
def test_is_gerund_false_case(nlp, vsf_string_constructor, tag_):
    doc = Doc(vocab=nlp.vocab, words=["TEST"], spaces=[False])
    verb = doc[0]
    verb.tag_ = tag_

    result = vsf_string_constructor.is_gerund(verb)
    assert not result


def test_is_past_participle_true_case(nlp, vsf_string_constructor):
    doc = Doc(vocab=nlp.vocab, words=["TEST"], spaces=[False])
    verb = doc[0]
    verb.tag_ = "VBN"

    result = vsf_string_constructor.is_past_participle(verb)
    assert result


@pytest.mark.parametrize(
    "tag_",
    [
        "CC",
        "CD",
        "DT",
        "EX",
        "FW",
        "IN",
        "JJ",
        "JJR",
        "JJS",
        "LS",
        "MD",
        "NN",
        "NNS",
        "NNP",
        "NNPS",
        "PDT",
        "POS",
        "PRP",
        "PRP$",
        "RB",
        "RBR",
        "RBS",
        "RP",
        "SYM",
        "TO",
        "UH",
        "VB",
        "VBG",
        "VBD",
        "VBP",
        "VBZ",
        "WDT",
        "WP",
        "WP$",
        "WRB",
    ],
)
def test_is_past_participle_false_case(nlp, vsf_string_constructor, tag_):
    doc = Doc(vocab=nlp.vocab, words=["TEST"], spaces=[False])
    verb = doc[0]
    verb.tag_ = tag_

    result = vsf_string_constructor.is_past_participle(verb)
    assert not result


def test_is_bare_infinitive_true_case(nlp, vsf_string_constructor):
    doc = Doc(vocab=nlp.vocab, words=["TEST"], spaces=[False])
    verb = doc[0]
    verb.tag_ = "VB"

    result = vsf_string_constructor.is_bare_infinitive(verb)
    assert result


@pytest.mark.parametrize(
    "tag_",
    [
        "CC",
        "CD",
        "DT",
        "EX",
        "FW",
        "IN",
        "JJ",
        "JJR",
        "JJS",
        "LS",
        "MD",
        "NN",
        "NNS",
        "NNP",
        "NNPS",
        "PDT",
        "POS",
        "PRP",
        "PRP$",
        "RB",
        "RBR",
        "RBS",
        "RP",
        "SYM",
        "TO",
        "UH",
        "VBN",
        "VBG",
        "VBD",
        "VBP",
        "VBZ",
        "WDT",
        "WP",
        "WP$",
        "WRB",
    ],
)
def test_is_bare_infinitive_false_case(nlp, vsf_string_constructor, tag_):
    doc = Doc(vocab=nlp.vocab, words=["TEST"], spaces=[False])
    verb = doc[0]
    verb.tag_ = tag_

    result = vsf_string_constructor.is_bare_infinitive(verb)
    assert not result


@pytest.mark.parametrize(
    ("is_to_infinitive_res", "is_gerund_res", "is_past_participle_res", "is_bare_infinitive_res", "expectation"),
    [
        pytest.param(True, False, False, False, "to-inf", id="to-inf_case"),
        pytest.param(True, False, False, True, "to-inf", id="to-inf_case"),
        pytest.param(True, False, True, False, "to-inf", id="to-inf_case"),
        pytest.param(True, False, True, True, "to-inf", id="to-inf_case"),
        pytest.param(True, True, False, False, "to-inf", id="to-inf_case"),
        pytest.param(True, True, False, True, "to-inf", id="to-inf_case"),
        pytest.param(True, True, True, False, "to-inf", id="to-inf_case"),
        pytest.param(True, True, True, True, "to-inf", id="to-inf_case"),
        pytest.param(False, False, False, True, "bare-inf", id="bare-inf_case"),
        pytest.param(False, True, False, True, "bare-inf", id="bare-inf_case"),
        pytest.param(False, True, True, True, "bare-inf", id="bare-inf_case"),
        pytest.param(False, False, True, True, "bare-inf", id="bare-inf_case"),
        pytest.param(False, True, False, False, "-ing", id="-ing_case"),
        pytest.param(False, True, True, False, "-ing", id="-ing_case"),
        pytest.param(False, False, True, False, "-ed", id="-ed_case"),
        pytest.param(False, False, False, False, "", id="past_or_present_case"),
    ],
)
def test_classify_verb_form(
    mocker,
    nlp,
    vsf_string_constructor,
    is_to_infinitive_res,
    is_gerund_res,
    is_past_participle_res,
    is_bare_infinitive_res,
    expectation,
):
    doc = Doc(vocab=nlp.vocab, words=["TEST"], spaces=[False])
    verb = doc[0]

    mocker.patch.object(VerbTypeTaggedVSFStringConstuctor, "is_to_infinitive", return_value=is_to_infinitive_res)
    mocker.patch.object(VerbTypeTaggedVSFStringConstuctor, "is_gerund", return_value=is_gerund_res)
    mocker.patch.object(VerbTypeTaggedVSFStringConstuctor, "is_past_participle", return_value=is_past_participle_res)
    mocker.patch.object(VerbTypeTaggedVSFStringConstuctor, "is_bare_infinitive", return_value=is_bare_infinitive_res)

    result = vsf_string_constructor.classify_verb_form(verb)
    assert result == expectation


# ---- 新返り値フォーマット検証テスト (task 2.2 / 5.2) ----


def test_verb_type_tagged_construct_vsf_string_returns_tuple_none_none_when_ineligible(
    mocker, nlp, vsf_string_constructor
):
    """VSF構築条件を満たさない場合に tuple[None, None] を返すことを検証する"""
    doc = Doc(nlp.vocab, words=["TEST"], spaces=[False])
    verb = doc[0]
    verb_dependent_token_list = [verb]

    mocker.patch.object(
        VerbTypeTaggedVSFStringConstuctor, "validate_verb_and_verb_dependent_token_list_pair", return_value=None
    )
    mocker.patch.object(VerbTypeTaggedVSFStringConstuctor, "is_eligible_for_vsf_construction", return_value=False)

    result = vsf_string_constructor.construct_vsf_string(verb, verb_dependent_token_list)

    assert result == (None, None)
    assert result[0] is None
    assert result[1] is None


def test_verb_type_tagged_construct_vsf_string_returns_tuple_str_token_list_when_eligible(
    mocker, nlp, vsf_string_constructor
):
    """VSF構築条件を満たす場合に tuple[str, list[Token]] を返すことを検証する"""
    doc = Doc(nlp.vocab, words=["TEST"], spaces=[False])
    verb = doc[0]
    verb.dep_ = "ROOT"
    verb_dependent_token_list = [verb]

    mocker.patch.object(
        VerbTypeTaggedVSFStringConstuctor, "validate_verb_and_verb_dependent_token_list_pair", return_value=None
    )
    mocker.patch.object(VerbTypeTaggedVSFStringConstuctor, "is_eligible_for_vsf_construction", return_value=True)
    mocker.patch.object(VerbTypeTaggedVSFStringConstuctor, "classify_verb_or_copula", return_value="v")
    mocker.patch.object(VerbTypeTaggedVSFStringConstuctor, "is_auxiliary_token", return_value=False)
    mocker.patch.object(VerbTypeTaggedVSFStringConstuctor, "is_adverbial", return_value=False)
    mocker.patch.object(VerbTypeTaggedVSFStringConstuctor, "is_complement_noun", return_value=False)
    mocker.patch.object(VerbTypeTaggedVSFStringConstuctor, "is_complement_verb", return_value=False)
    mocker.patch.object(VerbTypeTaggedVSFStringConstuctor, "classify_verb_form", return_value="")

    result = vsf_string_constructor.construct_vsf_string(verb, verb_dependent_token_list)

    assert isinstance(result, tuple)
    assert len(result) == 2
    assert isinstance(result[0], str)
    assert isinstance(result[1], list)
    assert result[0] == "v"


def test_verb_type_tagged_construct_vsf_string_vsf_token_list_excludes_aux_and_adverbial(nlp, vsf_string_constructor):
    """vsf_token_list に動詞が含まれ、auxiliary・adverbial トークンが含まれないことを検証する"""
    doc = Doc(nlp.vocab, words=["will", "eat", "quickly"], spaces=[True, True, False])

    verb = doc[1]
    verb.dep_ = "ROOT"
    verb.tag_ = "VBP"

    aux_token = doc[0]
    aux_token.dep_ = "aux"
    aux_token.tag_ = "MD"

    adv_token = doc[2]
    adv_token.dep_ = "advmod"
    adv_token.tag_ = "RB"

    verb_dependent_token_list = [aux_token, verb, adv_token]

    result = vsf_string_constructor.construct_vsf_string(verb, verb_dependent_token_list)

    assert isinstance(result, tuple)
    assert result[0] is not None
    vsf_token_list = result[1]
    assert verb in vsf_token_list
    assert aux_token not in vsf_token_list
    assert adv_token not in vsf_token_list

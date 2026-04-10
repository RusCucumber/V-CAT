import pytest
import spacy
from spacy.tokens import Doc

from vsf_freq_counter.pipeline.vsf_constructor_modules.vsf_string_constructor import RefinedTAASSCVACStringConstructor


@pytest.fixture(scope="module")
def nlp():
    nlp = spacy.load("en_ud_L1_combined_trf")
    return nlp


@pytest.fixture(scope="module")
def vsf_string_constructor():
    return RefinedTAASSCVACStringConstructor()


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


def test_is_eligible_for_vac_construction(nlp, vsf_string_constructor):
    doc = Doc(vocab=nlp.vocab, words=["TEST", "TEST", "TEST"], spaces=[True, True, False])
    verb = doc[0]

    ### True を返す場合 ###
    # 1. verb_dependent_token_list が2語以上
    ## 1a. len(verb_dependent_token_list) == 3
    verb_dependent_token_1a = [doc[0], doc[1], doc[2]]
    assert vsf_string_constructor.is_eligible_for_vac_construction(verb_dependent_token_1a)

    ## 1b. len(verb_dependent_token_list) == 2
    verb_dependent_token_1b = [doc[0], doc[1]]
    assert vsf_string_constructor.is_eligible_for_vac_construction(verb_dependent_token_1b)

    # 2. verb_dependent_token_list が1語で，かつ，be動詞でない
    verb.lemma_ = "eat"
    verb_dependent_token_2 = [verb]
    assert vsf_string_constructor.is_eligible_for_vac_construction(verb_dependent_token_2)

    # 3. verb_dependent_token_list が1語で，かつ infinitive でない
    for non_inf_verb_tag in ["VBD", "VBG", "VBN", "VBP", "VBZ"]:
        verb.tag_ = non_inf_verb_tag
        verb_dependent_token_3 = [verb]
        assert vsf_string_constructor.is_eligible_for_vac_construction(verb_dependent_token_3)

    ### False を返す場合 ###
    # 4. verb_dependent_token_list が1語で，かつ，be動詞
    verb.lemma_ = "be"
    verb_dependent_token_4 = [verb]
    assert not vsf_string_constructor.is_eligible_for_vac_construction(verb_dependent_token_4)

    # 5. verb_dependent_token_list が1語で，かつ，infinitive
    verb.tag_ = "VB"
    verb_dependent_token_5 = [verb]
    assert not vsf_string_constructor.is_eligible_for_vac_construction(verb_dependent_token_5)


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
def test_is_dep_ncomp_true_case(nlp, vsf_string_constructor, dep_, tag_):
    doc = Doc(vocab=nlp.vocab, words=["TEST"], spaces=[True])
    token = doc[0]
    token.dep_ = dep_
    token.tag_ = tag_

    result = vsf_string_constructor.is_dep_ncomp(token)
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
def test_is_dep_ncomp_false_case(nlp, vsf_string_constructor, dep_, tag_):
    doc = Doc(vocab=nlp.vocab, words=["TEST"], spaces=[True])
    token = doc[0]
    token.dep_ = dep_
    token.tag_ = tag_

    result = vsf_string_constructor.is_dep_ncomp(token)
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

        # 2b. left がTOの場合
        left_token.head = verb
        left_token.tag_ = "TO"
        result_2b = vsf_string_constructor.is_to_infinitive(verb)
        assert not result_2b

        # 2c. left がTO以外の場合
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


@pytest.mark.parametrize(
    ("is_to_infinitive_res", "is_gerund_res", "is_past_particle_res", "expectation"),
    [
        pytest.param(True, False, False, "to-inf", id="to-inf_case"),
        pytest.param(True, False, True, "to-inf", id="to-inf_case"),
        pytest.param(True, True, False, "to-inf", id="to-inf_case"),
        pytest.param(True, True, True, "to-inf", id="to-inf_case"),
        pytest.param(False, True, False, "-ing", id="-ing_case"),
        pytest.param(False, True, True, "-ing", id="-ing_case"),
        pytest.param(False, False, True, "-ed", id="-ed_case"),
        pytest.param(False, False, False, "", id="past_or_present_case"),
    ],
)
def test_classify_verb_form(
    mocker, nlp, vsf_string_constructor, is_to_infinitive_res, is_gerund_res, is_past_particle_res, expectation
):
    doc = Doc(vocab=nlp.vocab, words=["TEST"], spaces=[False])
    verb = doc[0]

    mocker.patch.object(RefinedTAASSCVACStringConstructor, "is_to_infinitive", return_value=is_to_infinitive_res)
    mocker.patch.object(RefinedTAASSCVACStringConstructor, "is_gerund", return_value=is_gerund_res)
    mocker.patch.object(RefinedTAASSCVACStringConstructor, "is_past_participle", return_value=is_past_particle_res)

    result = vsf_string_constructor.classify_verb_form(verb)
    assert result == expectation


@pytest.fixture
def construct_vsf_string_inputs(nlp, request):
    print(f"input pattern = {request.param}")

    doc = Doc(nlp.vocab, words=["TEST", "TEST"], spaces=[True, True])

    if request.param == "v, [v]":
        verb = doc[0]
        return (verb, [verb])

    if request.param == "v, [v, t]":
        verb = doc[0]
        token = doc[1]
        token.dep_ = "t.dep_"
        return (verb, [verb, token])

    if request.param == "v, [t, v]":
        verb = doc[1]
        token = doc[0]
        token.dep_ = "t.dep_"
        return (verb, [token, verb])


@pytest.mark.parametrize(
    ("construct_vsf_string_inputs"), ["v, [v]", "v, [v, t]", "v, [t, v]"], indirect=["construct_vsf_string_inputs"]
)
@pytest.mark.parametrize(("is_eligible_for_vac_construction_res"), [True, False])
@pytest.mark.parametrize(("classify_verb_or_copula_res"), ["v", "vcop"])
@pytest.mark.parametrize(("is_auxiliary_token_res"), [True, False])
@pytest.mark.parametrize(("is_dep_ncomp_res"), [True, False])
@pytest.mark.parametrize(("is_complement_verb_res"), [True, False])
@pytest.mark.parametrize(("classify_verb_form_res"), ["", "to-inf", "-ing", "-ed"])
def test_vsf_string_constructor_case_0(
    mocker,
    vsf_string_constructor,
    construct_vsf_string_inputs,
    is_eligible_for_vac_construction_res,
    classify_verb_or_copula_res,
    is_auxiliary_token_res,
    is_dep_ncomp_res,
    is_complement_verb_res,
    classify_verb_form_res,
):
    mocker.patch.object(
        RefinedTAASSCVACStringConstructor, "validate_verb_and_verb_dependent_token_list_pair", side_effect=ValueError
    )
    mocker.patch.object(
        RefinedTAASSCVACStringConstructor,
        "is_eligible_for_vac_construction",
        return_value=is_eligible_for_vac_construction_res,
    )
    mocker.patch.object(
        RefinedTAASSCVACStringConstructor, "classify_verb_or_copula", return_value=classify_verb_or_copula_res
    )
    mocker.patch.object(RefinedTAASSCVACStringConstructor, "is_auxiliary_token", return_value=is_auxiliary_token_res)
    mocker.patch.object(RefinedTAASSCVACStringConstructor, "is_dep_ncomp", return_value=is_dep_ncomp_res)
    mocker.patch.object(RefinedTAASSCVACStringConstructor, "is_complement_verb", return_value=is_complement_verb_res)
    mocker.patch.object(RefinedTAASSCVACStringConstructor, "classify_verb_form", return_value=classify_verb_form_res)

    verb, verb_dependent_token_list = construct_vsf_string_inputs

    with pytest.raises(ValueError):
        vsf_string_constructor.construct_vsf_string(verb, verb_dependent_token_list)


@pytest.mark.parametrize(
    ("construct_vsf_string_inputs"), ["v, [v]", "v, [v, t]", "v, [t, v]"], indirect=["construct_vsf_string_inputs"]
)
@pytest.mark.parametrize(("classify_verb_or_copula_res"), ["v", "vcop"])
@pytest.mark.parametrize(("is_auxiliary_token_res"), [True, False])
@pytest.mark.parametrize(("is_dep_ncomp_res"), [True, False])
@pytest.mark.parametrize(("is_complement_verb_res"), [True, False])
@pytest.mark.parametrize(("classify_verb_form_res"), ["", "to-inf", "-ing", "-ed"])
def test_vsf_string_constructor_case_1(
    mocker,
    vsf_string_constructor,
    construct_vsf_string_inputs,
    classify_verb_or_copula_res,
    is_auxiliary_token_res,
    is_dep_ncomp_res,
    is_complement_verb_res,
    classify_verb_form_res,
):
    mocker.patch.object(
        RefinedTAASSCVACStringConstructor, "validate_verb_and_verb_dependent_token_list_pair", return_value=None
    )
    mocker.patch.object(RefinedTAASSCVACStringConstructor, "is_eligible_for_vac_construction", return_value=False)
    mocker.patch.object(
        RefinedTAASSCVACStringConstructor, "classify_verb_or_copula", return_value=classify_verb_or_copula_res
    )
    mocker.patch.object(RefinedTAASSCVACStringConstructor, "is_auxiliary_token", return_value=is_auxiliary_token_res)
    mocker.patch.object(RefinedTAASSCVACStringConstructor, "is_dep_ncomp", return_value=is_dep_ncomp_res)
    mocker.patch.object(RefinedTAASSCVACStringConstructor, "is_complement_verb", return_value=is_complement_verb_res)
    mocker.patch.object(RefinedTAASSCVACStringConstructor, "classify_verb_form", return_value=classify_verb_form_res)

    verb, verb_dependent_token_list = construct_vsf_string_inputs

    result = vsf_string_constructor.construct_vsf_string(verb, verb_dependent_token_list)
    print(result)
    assert result == (None, None)


@pytest.mark.parametrize(
    ("construct_vsf_string_inputs"), ["v, [v]", "v, [v, t]", "v, [t, v]"], indirect=["construct_vsf_string_inputs"]
)
@pytest.mark.parametrize(("classify_verb_or_copula_res"), ["v", "vcop"])
@pytest.mark.parametrize(("is_dep_ncomp_res"), [True, False])
@pytest.mark.parametrize(("is_complement_verb_res"), [True, False])
@pytest.mark.parametrize(("classify_verb_form_res"), ["", "to-inf", "-ing", "-ed"])
def test_vsf_string_constructor_case_2(
    mocker,
    vsf_string_constructor,
    construct_vsf_string_inputs,
    classify_verb_or_copula_res,
    is_dep_ncomp_res,
    is_complement_verb_res,
    classify_verb_form_res,
):
    mocker.patch.object(
        RefinedTAASSCVACStringConstructor, "validate_verb_and_verb_dependent_token_list_pair", return_value=None
    )
    # is_eligible_for_vac_construction=False のときの動作は，case 1 で検証
    mocker.patch.object(RefinedTAASSCVACStringConstructor, "is_eligible_for_vac_construction", return_value=True)
    mocker.patch.object(
        RefinedTAASSCVACStringConstructor, "classify_verb_or_copula", return_value=classify_verb_or_copula_res
    )
    mocker.patch.object(RefinedTAASSCVACStringConstructor, "is_auxiliary_token", return_value=True)
    mocker.patch.object(RefinedTAASSCVACStringConstructor, "is_dep_ncomp", return_value=is_dep_ncomp_res)
    mocker.patch.object(RefinedTAASSCVACStringConstructor, "is_complement_verb", return_value=is_complement_verb_res)
    mocker.patch.object(RefinedTAASSCVACStringConstructor, "classify_verb_form", return_value=classify_verb_form_res)

    verb, verb_dependent_token_list = construct_vsf_string_inputs

    expectation = classify_verb_or_copula_res
    print(f"expectation = {expectation}")

    result = vsf_string_constructor.construct_vsf_string(verb, verb_dependent_token_list)
    print(result)
    assert result[0] == expectation


@pytest.mark.parametrize(
    ("construct_vsf_string_inputs", "expected_format"),
    [("v, [v]", "{}"), ("v, [v, t]", "{}-ncomp"), ("v, [t, v]", "ncomp-{}")],
    indirect=["construct_vsf_string_inputs"],
)
@pytest.mark.parametrize(("classify_verb_or_copula_res"), ["v", "vcop"])
@pytest.mark.parametrize(("is_complement_verb_res"), [True, False])
@pytest.mark.parametrize(("classify_verb_form_res"), ["", "to-inf", "-ing", "-ed"])
def test_vsf_string_constructor_case_3(
    mocker,
    vsf_string_constructor,
    construct_vsf_string_inputs,
    expected_format,
    classify_verb_or_copula_res,
    is_complement_verb_res,
    classify_verb_form_res,
):
    mocker.patch.object(
        RefinedTAASSCVACStringConstructor, "validate_verb_and_verb_dependent_token_list_pair", return_value=None
    )
    # is_eligible_for_vac_construction=False のときの動作は，case 1 で検証
    mocker.patch.object(RefinedTAASSCVACStringConstructor, "is_eligible_for_vac_construction", return_value=True)
    mocker.patch.object(
        RefinedTAASSCVACStringConstructor, "classify_verb_or_copula", return_value=classify_verb_or_copula_res
    )
    # is_auxiliary_token=True のときの動作は，case 2 で検証
    mocker.patch.object(RefinedTAASSCVACStringConstructor, "is_auxiliary_token", return_value=False)
    mocker.patch.object(RefinedTAASSCVACStringConstructor, "is_dep_ncomp", return_value=True)
    mocker.patch.object(RefinedTAASSCVACStringConstructor, "is_complement_verb", return_value=is_complement_verb_res)
    mocker.patch.object(RefinedTAASSCVACStringConstructor, "classify_verb_form", return_value=classify_verb_form_res)

    verb, verb_dependent_token_list = construct_vsf_string_inputs

    expectation = expected_format.format(classify_verb_or_copula_res)
    print(f"expectation = {expectation}")

    result = vsf_string_constructor.construct_vsf_string(verb, verb_dependent_token_list)
    print(result)
    assert result[0] == expectation


@pytest.mark.parametrize(
    ("construct_vsf_string_inputs", "expected_format"),
    [("v, [v]", "{}"), ("v, [v, t]", "{}-t.dep_"), ("v, [t, v]", "t.dep_-{}")],
    indirect=["construct_vsf_string_inputs"],
)
@pytest.mark.parametrize(("classify_verb_or_copula_res"), ["v", "vcop"])
@pytest.mark.parametrize(("classify_verb_form_res"), ["", "to-inf", "-ing", "-ed"])
def test_vsf_string_constructor_case_4(
    mocker,
    vsf_string_constructor,
    construct_vsf_string_inputs,
    expected_format,
    classify_verb_or_copula_res,
    classify_verb_form_res,
):
    mocker.patch.object(
        RefinedTAASSCVACStringConstructor, "validate_verb_and_verb_dependent_token_list_pair", return_value=None
    )
    # is_eligible_for_vac_construction=False のときの動作は，case 1 で検証
    mocker.patch.object(RefinedTAASSCVACStringConstructor, "is_eligible_for_vac_construction", return_value=True)
    mocker.patch.object(
        RefinedTAASSCVACStringConstructor, "classify_verb_or_copula", return_value=classify_verb_or_copula_res
    )
    # is_auxiliary_token=True のときの動作は，case 2 で検証
    mocker.patch.object(RefinedTAASSCVACStringConstructor, "is_auxiliary_token", return_value=False)
    # is_dep_ncomp=True のときの動作は，case 3 で検証
    mocker.patch.object(RefinedTAASSCVACStringConstructor, "is_dep_ncomp", return_value=False)
    mocker.patch.object(RefinedTAASSCVACStringConstructor, "is_complement_verb", return_value=False)
    mocker.patch.object(RefinedTAASSCVACStringConstructor, "classify_verb_form", return_value=classify_verb_form_res)

    verb, verb_dependent_token_list = construct_vsf_string_inputs

    expectation = expected_format.format(classify_verb_or_copula_res)
    print(f"expectation = {expectation}")

    result = vsf_string_constructor.construct_vsf_string(verb, verb_dependent_token_list)
    print(result)
    assert result[0] == expectation


@pytest.mark.parametrize(
    ("construct_vsf_string_inputs", "expected_format"),
    [("v, [v]", "{}"), ("v, [v, t]", "{}-t.dep_"), ("v, [t, v]", "t.dep_-{}")],
    indirect=["construct_vsf_string_inputs"],
)
@pytest.mark.parametrize(("classify_verb_or_copula_res"), ["v", "vcop"])
@pytest.mark.parametrize(("classify_verb_form_res"), ["", "to-inf", "-ing", "-ed"])
def test_vsf_string_constructor_case_5(
    mocker,
    vsf_string_constructor,
    construct_vsf_string_inputs,
    expected_format,
    classify_verb_or_copula_res,
    classify_verb_form_res,
):
    mocker.patch.object(
        RefinedTAASSCVACStringConstructor, "validate_verb_and_verb_dependent_token_list_pair", return_value=None
    )
    # is_eligible_for_vac_construction=False のときの動作は，case 1 で検証
    mocker.patch.object(RefinedTAASSCVACStringConstructor, "is_eligible_for_vac_construction", return_value=True)
    mocker.patch.object(
        RefinedTAASSCVACStringConstructor, "classify_verb_or_copula", return_value=classify_verb_or_copula_res
    )
    # is_auxiliary_token=True のときの動作は，case 2 で検証
    mocker.patch.object(RefinedTAASSCVACStringConstructor, "is_auxiliary_token", return_value=False)
    # is_dep_ncomp=True のときの動作は，case 3 で検証
    mocker.patch.object(RefinedTAASSCVACStringConstructor, "is_dep_ncomp", return_value=False)
    # is_complement_verb=False のときの動作は，case 4 で検証
    mocker.patch.object(RefinedTAASSCVACStringConstructor, "is_complement_verb", return_value=True)
    mocker.patch.object(RefinedTAASSCVACStringConstructor, "classify_verb_form", return_value=classify_verb_form_res)

    verb, verb_dependent_token_list = construct_vsf_string_inputs

    expectation = expected_format.format(classify_verb_or_copula_res)
    if len(verb_dependent_token_list) > 1 and classify_verb_form_res != "":
        expectation += f"[{classify_verb_form_res}]"
    print(f"expectation = {expectation}")

    result = vsf_string_constructor.construct_vsf_string(verb, verb_dependent_token_list)
    print(result)
    assert result[0] == expectation


@pytest.fixture
def construct_vsf_string_inputs_1(nlp):
    doc = Doc(nlp.vocab, words=["TEST", "TEST"], spaces=[True, True])

    verb = doc[0]
    return (verb, [verb])


@pytest.fixture
def construct_vsf_string_inputs_2(nlp):
    doc = Doc(nlp.vocab, words=["TEST", "TEST"], spaces=[True, True])

    verb = doc[0]
    token = doc[1]
    token.dep_ = "t.dep_"
    return (verb, [verb, token])


@pytest.fixture
def construct_vsf_string_inputs_3(nlp):
    doc = Doc(nlp.vocab, words=["TEST", "TEST"], spaces=[True, True])

    verb = doc[1]
    token = doc[0]
    token.dep_ = "t.dep_"
    return (verb, [token, verb])


@pytest.mark.parametrize(
    ("list_pattern"),
    [
        [0, 0, 0],
        [0, 0, 1],
        [0, 0, 2],
        [0, 0, 3],
        [0, 1, 1],
        [0, 1, 2],
        [0, 1, 3],
        [0, 2, 1],
        [0, 2, 2],
        [0, 2, 3],
        [0, 3, 1],
        [0, 3, 2],
        [0, 3, 3],
        [1, 1, 1],
        [1, 1, 2],
        [1, 1, 3],
        [1, 2, 1],
        [1, 2, 2],
        [1, 2, 3],
        [1, 3, 1],
        [1, 3, 2],
        [1, 3, 3],
        [2, 1, 1],
        [2, 1, 2],
        [2, 1, 3],
        [2, 2, 1],
        [2, 2, 2],
        [2, 2, 3],
        [2, 3, 1],
        [2, 3, 2],
        [2, 3, 3],
        [3, 1, 1],
        [3, 1, 2],
        [3, 1, 3],
        [3, 2, 1],
        [3, 2, 2],
        [3, 2, 3],
        [3, 3, 1],
        [3, 3, 2],
        [3, 3, 3],
    ],
)
def test_construct_vsf_string_from_list_valid_case(
    mocker,
    vsf_string_constructor,
    construct_vsf_string_inputs_1,
    construct_vsf_string_inputs_2,
    construct_vsf_string_inputs_3,
    list_pattern,
):
    mocker.patch.object(RefinedTAASSCVACStringConstructor, "construct_vsf_string", return_value="VSF")

    verb_list = []
    verb_dependent_tokens_list = []
    expectation = []
    for key in list_pattern:
        if key == 0:
            continue
        if key == 1:
            verb, verb_dependent_tokens = construct_vsf_string_inputs_1
            verb_list.append(verb)
            verb_dependent_tokens_list.append((verb_dependent_tokens))
            expectation.append("VSF")
            continue
        if key == 2:
            verb, verb_dependent_tokens = construct_vsf_string_inputs_2
            verb_list.append(verb)
            verb_dependent_tokens_list.append((verb_dependent_tokens))
            expectation.append("VSF")
            continue
        if key == 3:
            verb, verb_dependent_tokens = construct_vsf_string_inputs_3
            verb_list.append(verb)
            verb_dependent_tokens_list.append((verb_dependent_tokens))
            expectation.append("VSF")
            continue

    print(f"expectation = {expectation}")

    result = vsf_string_constructor.construct_vsf_string_from_list(verb_list, verb_dependent_tokens_list)
    print(f"result = {result}")
    assert result == expectation


@pytest.mark.parametrize(("list_pattern"), [[1, 1], [1, 2], [1, 3], [2, 1], [2, 2], [2, 3], [3, 1], [3, 2], [3, 3]])
@pytest.mark.parametrize(
    ("shorter"),
    [
        ("verb_list"),
        ("verb_dependent_tokens_list"),
    ],
)
def test_construct_vsf_string_from_list_invalid_case(
    mocker,
    vsf_string_constructor,
    construct_vsf_string_inputs_1,
    construct_vsf_string_inputs_2,
    construct_vsf_string_inputs_3,
    list_pattern,
    shorter,
):
    mocker.patch.object(RefinedTAASSCVACStringConstructor, "construct_vsf_string", return_value="VSF")

    verb_list = []
    verb_dependent_tokens_list = []
    for key in list_pattern:
        if key == 0:
            continue
        if key == 1:
            verb, verb_dependent_tokens = construct_vsf_string_inputs_1
            verb_list.append(verb)
            verb_dependent_tokens_list.append((verb_dependent_tokens))
            continue
        if key == 2:
            verb, verb_dependent_tokens = construct_vsf_string_inputs_2
            verb_list.append(verb)
            verb_dependent_tokens_list.append((verb_dependent_tokens))
            continue
        if key == 3:
            verb, verb_dependent_tokens = construct_vsf_string_inputs_3
            verb_list.append(verb)
            verb_dependent_tokens_list.append((verb_dependent_tokens))
            continue

    if shorter == "verb_list":
        verb_list.pop()
    elif shorter == "verb_dependent_tokens_list":
        verb_dependent_tokens_list.pop()

    print(f"verb_list = {verb_list}")
    print(f"verb_dependent_tokens_list = {verb_dependent_tokens_list}")

    with pytest.raises(ValueError) as excinfo:
        result = vsf_string_constructor.construct_vsf_string_from_list(verb_list, verb_dependent_tokens_list)
        print(result)
        assert "Lengths must be same." in str(excinfo.value)


# ---- 新返り値フォーマット検証テスト (task 2.1 / 5.1) ----


def test_construct_vsf_string_returns_tuple_none_none_when_ineligible(mocker, nlp, vsf_string_constructor):
    """VSF構築条件を満たさない場合に tuple[None, None] を返すことを検証する"""
    doc = Doc(nlp.vocab, words=["TEST"], spaces=[False])
    verb = doc[0]
    verb_dependent_token_list = [verb]

    mocker.patch.object(
        RefinedTAASSCVACStringConstructor, "validate_verb_and_verb_dependent_token_list_pair", return_value=None
    )
    mocker.patch.object(RefinedTAASSCVACStringConstructor, "is_eligible_for_vac_construction", return_value=False)

    result = vsf_string_constructor.construct_vsf_string(verb, verb_dependent_token_list)

    assert result == (None, None)
    assert result[0] is None
    assert result[1] is None


def test_construct_vsf_string_returns_tuple_str_token_list_when_eligible(mocker, nlp, vsf_string_constructor):
    """VSF構築条件を満たす場合に tuple[str, list[Token]] を返すことを検証する"""
    doc = Doc(nlp.vocab, words=["TEST"], spaces=[False])
    verb = doc[0]
    verb.dep_ = "ROOT"
    verb_dependent_token_list = [verb]

    mocker.patch.object(
        RefinedTAASSCVACStringConstructor, "validate_verb_and_verb_dependent_token_list_pair", return_value=None
    )
    mocker.patch.object(RefinedTAASSCVACStringConstructor, "is_eligible_for_vac_construction", return_value=True)
    mocker.patch.object(RefinedTAASSCVACStringConstructor, "classify_verb_or_copula", return_value="v")
    mocker.patch.object(RefinedTAASSCVACStringConstructor, "is_auxiliary_token", return_value=False)
    mocker.patch.object(RefinedTAASSCVACStringConstructor, "is_dep_ncomp", return_value=False)
    mocker.patch.object(RefinedTAASSCVACStringConstructor, "is_complement_verb", return_value=False)
    mocker.patch.object(RefinedTAASSCVACStringConstructor, "classify_verb_form", return_value="")

    result = vsf_string_constructor.construct_vsf_string(verb, verb_dependent_token_list)

    assert isinstance(result, tuple)
    assert len(result) == 2
    assert isinstance(result[0], str)
    assert isinstance(result[1], list)
    assert result[0] == "v"


def test_construct_vsf_string_vsf_token_list_includes_verb_excludes_aux(nlp, vsf_string_constructor):
    """vsf_token_list に動詞が含まれ、auxiliary トークンが含まれないことを検証する"""
    doc = Doc(nlp.vocab, words=["will", "eat", "sushi"], spaces=[True, True, False])

    verb = doc[1]
    verb.dep_ = "ROOT"
    verb.tag_ = "VBP"

    aux_token = doc[0]
    aux_token.dep_ = "aux"
    aux_token.tag_ = "MD"

    obj_token = doc[2]
    obj_token.dep_ = "obj"
    obj_token.tag_ = "NN"

    verb_dependent_token_list = [aux_token, verb, obj_token]

    result = vsf_string_constructor.construct_vsf_string(verb, verb_dependent_token_list)

    assert isinstance(result, tuple)
    assert result[0] is not None
    vsf_token_list = result[1]
    assert verb in vsf_token_list
    assert aux_token not in vsf_token_list
    assert obj_token in vsf_token_list

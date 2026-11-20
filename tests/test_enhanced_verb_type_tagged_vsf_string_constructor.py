import pytest
import spacy
from spacy.tokens import Doc

from v_cat.pipeline.vsf_constructor_modules.verb_dependent_token_identifier import (
    RightwardVerbDependentTokenIdentifier,
)
from v_cat.pipeline.vsf_constructor_modules.vsf_string_constructor import VerbTypeTaggedVSFStringConstuctor


@pytest.fixture(scope="module")
def nlp():
    nlp = spacy.load("en_ud_trf_l1")
    return nlp


@pytest.fixture(scope="module")
def vsf_string_constructor():
    return VerbTypeTaggedVSFStringConstuctor()


@pytest.fixture(scope="module")
def verb_dependent_token_identifier():
    return RightwardVerbDependentTokenIdentifier()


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


def test_is_dep_obl(nlp, vsf_string_constructor):
    doc = Doc(vocab=nlp.vocab, words=["TEST", "TEST"], spaces=[True, False])

    obl_token = doc[0]
    obl_token.dep_ = "obl"

    non_obl_token = doc[1]
    non_obl_token.dep_ = "ROOT"

    assert vsf_string_constructor.is_dep_obl(obl_token)
    assert not vsf_string_constructor.is_dep_obl(non_obl_token)


def test_is_finite_clause(nlp, vsf_string_constructor):
    doc = Doc(vocab=nlp.vocab, words=["TEST", "TEST"], spaces=[True, False])

    # 正常系

    sub_like_deps = ["nsubj", "nsubj:pass", "nsubj:outer", "csubj", "csubj:pass", "csubj:outer", "expl"]
    sub_like_token = doc[0]
    sub_like_token.head = doc[1]

    finite_clause_token = doc[1]
    finite_clause_token.dep_ = "ccomp"

    for dep in sub_like_deps:
        sub_like_token.dep_ = dep
        assert vsf_string_constructor.is_finite_clause(finite_clause_token)

    # 異常系

    non_sub_like_deps = ["ROOT", "advcl", "advmod"]
    non_sub_like_token = doc[0]
    non_sub_like_token.head = doc[1]

    for dep in non_sub_like_deps:
        non_sub_like_token.dep_ = dep
        assert not vsf_string_constructor.is_finite_clause(finite_clause_token)

    non_finite_clause_token = doc[1]
    non_finite_clause_token.dep_ = "advcl"
    assert not vsf_string_constructor.is_finite_clause(non_finite_clause_token)


def test_classify_verb_form(nlp, vsf_string_constructor):
    doc = Doc(vocab=nlp.vocab, words=["TEST", "TEST"], spaces=[True, False])

    doc[0].head = doc[1]

    # to-inf
    doc[0].tag_ = "TO"

    verb_token = doc[1]
    verb_token.tag_ = "VB"

    assert vsf_string_constructor.classify_verb_form(verb_token) == "to-inf"

    doc[0].tag_ = ""

    # bare infinitive
    verb_token.tag_ = "VB"
    assert vsf_string_constructor.classify_verb_form(verb_token) == "bare-inf"

    # finite clause
    verb_tags = ["VBD", "VBG", "VBN", "VBP", "VBZ"]
    sub_like_deps = ["nsubj", "nsubj:pass", "nsubj:outer", "csubj", "csubj:pass", "csubj:outer", "expl"]
    verb_token.dep_ = "ccomp"

    for tag in verb_tags:
        verb_token.tag_ = tag
        for dep in sub_like_deps:
            doc[0].dep_ = dep
            assert vsf_string_constructor.classify_verb_form(verb_token) == "that"

    doc[0].dep_ = ""
    doc[1].dep_ = ""

    # gerund
    verb_token.tag_ = "VBG"
    assert vsf_string_constructor.classify_verb_form(verb_token) == "-ing"

    # past participle
    verb_token.tag_ = "VBN"
    assert vsf_string_constructor.classify_verb_form(verb_token) == "-ed"

    # other verbs
    other_verb_tags = ["VBD", "VBP", "VBZ"]
    for tag in other_verb_tags:
        verb_token.tag_ = tag
        assert vsf_string_constructor.classify_verb_form(verb_token) == ""


def test_extract_preposition(nlp, vsf_string_constructor):
    # 前置詞が存在する場合
    doc = Doc(vocab=nlp.vocab, words=["PREP", "TEST"], spaces=[True, False])

    head_token = doc[1]

    prep_token = doc[0]
    prep_token.dep_ = "case"
    prep_token.head = head_token

    assert vsf_string_constructor.extract_preposition(head_token) == "prep"

    # 前置詞が複数存在する場合
    doc = Doc(vocab=nlp.vocab, words=["PREP1", "PREP2", "TEST"], spaces=[True, True, False])

    head_token = doc[2]

    prep_token1 = doc[0]
    prep_token1.dep_ = "case"
    prep_token1.head = head_token

    prep_token2 = doc[1]
    prep_token2.dep_ = "case"
    prep_token2.head = head_token

    extracted_prep = vsf_string_constructor.extract_preposition(head_token)

    assert extracted_prep == "prep1"
    assert extracted_prep != "prep2"

    # 前置詞が存在しない場合
    doc = Doc(vocab=nlp.vocab, words=["NON_PREP", "TEST"], spaces=[True, False])

    head_token = doc[1]

    non_prep_token = doc[0]
    non_prep_token.dep_ = "nsubj"
    non_prep_token.head = head_token

    assert vsf_string_constructor.extract_preposition(head_token) == ""


def test_substitute_comp(vsf_string_constructor):
    # case 1: vsf_string に xcomp のみが含まれる場合
    vsf_string = "v-xcomp"
    substituted_string = vsf_string_constructor.substitute_comp(vsf_string)
    assert substituted_string == "v-comp"

    # case 2: vsf_string に ccomp のみが含まれる場合
    vsf_string = "v-ccomp"
    substituted_string = vsf_string_constructor.substitute_comp(vsf_string)
    assert substituted_string == "v-comp"

    # case 3: vsf_string に ncomp が含まれる場合
    vsf_string = "v-ncomp"
    substituted_string = vsf_string_constructor.substitute_comp(vsf_string)
    assert substituted_string == "v-comp"

    # case 4: vsf_string に xcomp と ccomp の両方が含まれる場合
    vsf_string = "v-xcomp-ccomp"
    substituted_string = vsf_string_constructor.substitute_comp(vsf_string)
    assert substituted_string == "v-comp-comp"

    # case 5: vsf_string に xcomp と ncomp の両方が含まれる場合
    vsf_string = "v-xcomp-ncomp"
    substituted_string = vsf_string_constructor.substitute_comp(vsf_string)
    assert substituted_string == "v-comp-comp"

    # case 6: vsf_string に ccomp と ncomp の両方が含まれる場合
    vsf_string = "v-ccomp-ncomp"
    substituted_string = vsf_string_constructor.substitute_comp(vsf_string)
    assert substituted_string == "v-comp-comp"

    # case 7: vsf_string に xcomp、ccomp、ncomp のすべてが含まれる場合
    vsf_string = "v-xcomp-ccomp-ncomp"
    substituted_string = vsf_string_constructor.substitute_comp(vsf_string)
    assert substituted_string == "v-comp-comp-comp"

    # case 8: vsf_string に xcomp、ccomp、ncomp のいずれも含まれない場合
    vsf_string = "v-advcl"
    substituted_string = vsf_string_constructor.substitute_comp(vsf_string)
    assert substituted_string == "v-advcl"

    # case 9: vsf_string に adjcomp が含まれる場合
    vsf_string = "v-adjcomp"
    substituted_string = vsf_string_constructor.substitute_comp(vsf_string)
    assert substituted_string == "v-comp"


def test_substitute_iobj(vsf_string_constructor):
    # case 1: vsf_string に iobj のみが含まれる場合
    vsf_string = "v-iobj"
    substituted_string = vsf_string_constructor.substitute_iobj(vsf_string)
    assert substituted_string == "v-obj"

    # case 2: vsf_string に iobj と comp が含まれる場合
    vsf_string = "v-iobj-comp"
    substituted_string = vsf_string_constructor.substitute_iobj(vsf_string)
    assert substituted_string == "v-obj-comp"

    # case 3: vsf_string に iobj が含まれない場合
    vsf_string = "v-obj-comp"
    substituted_string = vsf_string_constructor.substitute_iobj(vsf_string)
    assert substituted_string == "v-obj-comp"


def test_get_vsf_string(vsf_string_constructor):
    # get_vsf_string は以下の引数を受け取り、以下の処理をする
    # 引数:
    #   - vsf_label (list[str]): VSFのラベルのリスト
    #   - vsf_tags (list[str]): VSFの補助タグのリスト
    # 処理:
    #   1. vsf_tags[i] が空文字かどうかを確認する
    #   2. 空文字でない場合、vsf_label[i] と vsf_tags[i] を組み合わせる ("label[tag]")
    #   3. 空文字の場合、vsf_label[i] をそのまま使用する
    #   4. 結果をハイフンで結合
    #   5. xcomp, ccomp, ncomp, adjcomp を comp に置換する
    #   6. iobj を obj に置換する
    #   7. 最終的な文字列を返す

    vsf_label = ["v", "xcomp", "ccomp", "ncomp", "adjcomp", "advcl", "iobj"]

    # case 1: vsf_tags がすべて空文字の場合
    vsf_tags = ["", "", "", "", "", "", ""]
    vsf_string = vsf_string_constructor.get_vsf_string(vsf_label, vsf_tags)
    assert vsf_string == "v-comp-comp-comp-comp-advcl-obj"

    # case 2: vsf_tags の一部が空文字でない場合
    vsf_tags = ["", "tag1", "", "tag2", "", "", ""]
    vsf_string = vsf_string_constructor.get_vsf_string(vsf_label, vsf_tags)
    assert vsf_string == "v-comp[tag1]-comp-comp[tag2]-comp-advcl-obj"

    # case 3: vsf_tags がすべて空文字でない場合
    vsf_tags = ["tag0", "tag1", "tag2", "tag3", "tag4", "tag5", ""]
    vsf_string = vsf_string_constructor.get_vsf_string(vsf_label, vsf_tags)
    assert vsf_string == "v[tag0]-comp[tag1]-comp[tag2]-comp[tag3]-comp[tag4]-advcl[tag5]-obj"


def test_integration_of_vsf_string_construction(nlp, vsf_string_constructor, verb_dependent_token_identifier):
    # case 1: conj が出力に含まれないことを確認
    doc = nlp("I eat and sleep.")
    verb_token = doc[1]  # "eat"
    verb_dependent_token_list = verb_dependent_token_identifier.identify_verb_dependent_tokens(verb_token)
    vsf_string, _ = vsf_string_constructor.construct_vsf_string(verb_token, verb_dependent_token_list)
    assert "conj" not in vsf_string
    assert vsf_string == "v"

    # case 2: 副詞が出力に含まれないことを確認; 今回は advcl で検証
    doc = nlp("I eat when I am hungry.")
    verb_token = doc[1]  # "eat"
    verb_dependent_token_list = verb_dependent_token_identifier.identify_verb_dependent_tokens(verb_token)
    vsf_string, _ = vsf_string_constructor.construct_vsf_string(verb_token, verb_dependent_token_list)
    assert "advcl" not in vsf_string
    assert vsf_string == "v"

    # case 3: obl が出力に含まれることを確認
    doc = nlp("I eat with a fork.")
    verb_token = doc[1]  # "eat"
    verb_dependent_token_list = verb_dependent_token_identifier.identify_verb_dependent_tokens(verb_token)
    vsf_string, _ = vsf_string_constructor.construct_vsf_string(verb_token, verb_dependent_token_list)
    assert "obl" in vsf_string
    assert "v" in vsf_string

    # case 4: compound:prt が出力に含まれることを確認
    doc = nlp("I eat up the food.")
    verb_token = doc[1]  # "eat"
    verb_dependent_token_list = verb_dependent_token_identifier.identify_verb_dependent_tokens(verb_token)
    vsf_string, _ = vsf_string_constructor.construct_vsf_string(verb_token, verb_dependent_token_list)
    assert "compound:prt" in vsf_string
    assert "v" in vsf_string
    assert "obj" in vsf_string

    # case 5: obl が出力に含まれるとき、前置詞もタグに含まれることを確認
    doc = nlp("I eat with a fork.")
    verb_token = doc[1]  # "eat"
    verb_dependent_token_list = verb_dependent_token_identifier.identify_verb_dependent_tokens(verb_token)
    vsf_string, _ = vsf_string_constructor.construct_vsf_string(verb_token, verb_dependent_token_list)
    assert "obl[with]" in vsf_string
    assert vsf_string == "v-obl[with]"

    # case 6: compound:prt が出力に含まれるとき、前置詞もタグに含まれることを確認
    doc = nlp("I eat up the food.")
    verb_token = doc[1]  # "eat"
    verb_dependent_token_list = verb_dependent_token_identifier.identify_verb_dependent_tokens(verb_token)
    vsf_string, _ = vsf_string_constructor.construct_vsf_string(verb_token, verb_dependent_token_list)
    assert "compound:prt[up]" in vsf_string
    assert vsf_string == "v-compound:prt[up]-obj"

    # case 7: comp の出力を確認 (i.e., 形容詞を補語に取る動詞)
    doc = nlp("I find the movie interesting.")
    verb_token = doc[1]  # "find"
    verb_dependent_token_list = verb_dependent_token_identifier.identify_verb_dependent_tokens(verb_token)
    vsf_string, _ = vsf_string_constructor.construct_vsf_string(verb_token, verb_dependent_token_list)
    assert "comp" in vsf_string
    assert vsf_string == "v-obj-comp"

    # case 8: comp[to-inf] の出力を確認 (i.e., to不定詞を補語に取る動詞)
    doc = nlp("I want to eat.")
    verb_token = doc[1]  # "want"
    verb_dependent_token_list = verb_dependent_token_identifier.identify_verb_dependent_tokens(verb_token)
    vsf_string, _ = vsf_string_constructor.construct_vsf_string(verb_token, verb_dependent_token_list)
    assert "comp[to-inf]" in vsf_string
    assert vsf_string == "v-comp[to-inf]"

    # case 9: comp[-ing] の出力を確認 (i.e., 動名詞を補語に取る動詞)
    doc = nlp("I enjoy eating.")
    verb_token = doc[1]  # "enjoy"
    verb_dependent_token_list = verb_dependent_token_identifier.identify_verb_dependent_tokens(verb_token)
    vsf_string, _ = vsf_string_constructor.construct_vsf_string(verb_token, verb_dependent_token_list)
    assert "comp[-ing]" in vsf_string
    assert vsf_string == "v-comp[-ing]"

    # case 10: comp[-ed] の出力を確認 (i.e., 過去分詞を補語に取る動詞)
    doc = nlp("I found the car damaged.")
    verb_token = doc[1]  # "found"
    verb_dependent_token_list = verb_dependent_token_identifier.identify_verb_dependent_tokens(verb_token)
    vsf_string, _ = vsf_string_constructor.construct_vsf_string(verb_token, verb_dependent_token_list)
    assert "comp[-ed]" in vsf_string
    assert vsf_string == "v-obj-comp[-ed]"

    # case 11: comp[bare-inf] の出力を確認 (i.e., bare infinitive を補語に取る動詞)
    doc = nlp("I made him eat.")
    verb_token = doc[1]  # "made"
    verb_dependent_token_list = verb_dependent_token_identifier.identify_verb_dependent_tokens(verb_token)
    vsf_string, _ = vsf_string_constructor.construct_vsf_string(verb_token, verb_dependent_token_list)
    assert "comp[bare-inf]" in vsf_string
    assert vsf_string == "v-obj-comp[bare-inf]"

    # case 12: comp[that] の出力を確認 (i.e., finite clause を補語に取る動詞)
    doc = nlp("I think that he eats.")
    verb_token = doc[1]  # "think"
    verb_dependent_token_list = verb_dependent_token_identifier.identify_verb_dependent_tokens(verb_token)
    vsf_string, _ = vsf_string_constructor.construct_vsf_string(verb_token, verb_dependent_token_list)
    assert "comp[that]" in vsf_string
    assert vsf_string == "v-comp[that]"

    # case 14: that が存在しないが、comp[that] が出力に含まれることを確認
    doc = nlp("I think he eats.")
    verb_token = doc[1]  # "think"
    verb_dependent_token_list = verb_dependent_token_identifier.identify_verb_dependent_tokens(verb_token)
    vsf_string, _ = vsf_string_constructor.construct_vsf_string(verb_token, verb_dependent_token_list)
    assert "comp[that]" in vsf_string
    assert vsf_string == "v-comp[that]"

    # case 15: that節に copula が存在する場合の comp[that] の出力を確認 (名詞の場合)
    # NOTE: copula がある場合、主動詞は copula の補語と係り受け関係になるため、is_complement_verb が False を返す
    doc = nlp("I think that he is a student.")
    verb_token = doc[1]  # "think"
    verb_dependent_token_list = verb_dependent_token_identifier.identify_verb_dependent_tokens(verb_token)
    vsf_string, _ = vsf_string_constructor.construct_vsf_string(verb_token, verb_dependent_token_list)
    assert "comp[that]" in vsf_string
    assert vsf_string == "v-comp[that]"

    # case 16: that節に copula が存在する場合の comp[that] の出力を確認 (形容詞の場合)
    doc = nlp("I find that he is interesting.")
    verb_token = doc[1]  # "find"
    verb_dependent_token_list = verb_dependent_token_identifier.identify_verb_dependent_tokens(verb_token)
    vsf_string, _ = vsf_string_constructor.construct_vsf_string(verb_token, verb_dependent_token_list)
    assert "comp[that]" in vsf_string
    assert vsf_string == "v-comp[that]"


def test_is_complement_noun(nlp, vsf_string_constructor):
    doc = Doc(vocab=nlp.vocab, words=["TEST"], spaces=[False])

    # 正常系
    target_dep = ["xcomp", "ccomp"]
    target_pos = ["NN", "NNP", "NNPS", "NNS", "PRP", "PRP$", "CD", "DT"]

    for dep in target_dep:
        for pos in target_pos:
            token = doc[0]
            token.dep_ = dep
            token.tag_ = pos
            assert vsf_string_constructor.is_complement_noun(token)

    # 異常系; 今回は obj となる形容詞を想定
    non_target_deps = "obj"
    non_target_pos = "JJ"

    token = doc[0]
    token.dep_ = non_target_deps
    token.tag_ = non_target_pos
    assert not vsf_string_constructor.is_complement_noun(token)


def test_is_complement_adjective(nlp, vsf_string_constructor):
    doc = Doc(vocab=nlp.vocab, words=["TEST"], spaces=[False])

    # 正常系
    target_dep = ["xcomp", "ccomp"]
    target_pos = ["JJ", "JJR", "JJS"]

    for dep in target_dep:
        for pos in target_pos:
            token = doc[0]
            token.dep_ = dep
            token.tag_ = pos
            assert vsf_string_constructor.is_complement_adjective(token)

    # 異常系; 今回は obj となる名詞を想定
    non_target_deps = "obj"
    non_target_pos = "NN"

    token = doc[0]
    token.dep_ = non_target_deps
    token.tag_ = non_target_pos
    assert not vsf_string_constructor.is_complement_adjective(token)


def test_is_to_infinitive_verb_case(nlp, vsf_string_constructor):
    doc = Doc(vocab=nlp.vocab, words=["TO", "VERB"], spaces=[True, False])

    doc[0].tag_ = "TO"
    doc[0].dep_ = "mark"
    doc[0].head = doc[1]

    doc[1].tag_ = "VB"
    doc[1].dep_ = "ROOT"

    assert vsf_string_constructor.is_to_infinitive(doc[1])


def test_is_to_infinitive_cop_case(nlp, vsf_string_constructor):
    doc = Doc(vocab=nlp.vocab, words=["TO", "BE", "NOUN"], spaces=[True, True, False])

    doc[0].tag_ = "TO"
    doc[0].dep_ = "mark"
    doc[0].head = doc[2]

    doc[1].tag_ = "VB"
    doc[1].dep_ = "cop"
    doc[1].lemma_ = "be"
    doc[1].head = doc[2]

    doc[2].tag_ = "NN"
    doc[2].dep_ = "ROOT"

    assert vsf_string_constructor.is_to_infinitive(doc[1])


def test_is_to_infinitive_cop_with_aux_case(nlp, vsf_string_constructor):
    """cop + 完了不定詞 (e.g., 'to have been happy/a teacher') で TO が aux の左に付く場合に True を返す"""
    # "to have been a teacher": to → have, have (aux) → teacher, been (cop) → teacher
    doc = Doc(vocab=nlp.vocab, words=["to", "have", "been", "teacher"], spaces=[True, True, True, False])
    to_token = doc[0]
    have_token = doc[1]
    been_token = doc[2]
    teacher_token = doc[3]

    to_token.tag_ = "TO"
    to_token.dep_ = "mark"
    to_token.head = have_token  # TO は have の左側の子

    have_token.tag_ = "VB"
    have_token.dep_ = "aux"
    have_token.head = teacher_token

    been_token.tag_ = "VBN"
    been_token.dep_ = "cop"
    been_token.head = teacher_token

    teacher_token.tag_ = "NN"
    teacher_token.dep_ = "xcomp"

    assert vsf_string_constructor.is_to_infinitive(been_token)


def test_is_invalid_dependency(nlp, vsf_string_constructor):
    doc = Doc(vocab=nlp.vocab, words=["TEST"], spaces=[False])

    # valid case
    valid_tags = ["obj", "iobj", "ccomp", "xcomp", "obl", "compound:prt"]
    for tag in valid_tags:
        token = doc[0]
        token.dep_ = tag
        assert not vsf_string_constructor.is_invalid_dependency(token)

    # invalid case
    invalid_tags = ["parataxis", "appos", "nsubj", "obl:nmod", "dep", "vocative"]
    for tag in invalid_tags:
        token = doc[0]
        token.dep_ = tag
        assert vsf_string_constructor.is_invalid_dependency(token)


def test_classify_nominal_adjectival_form(nlp, vsf_string_constructor):
    # case 1: 補語が名詞/形容詞かつ出力が空 (e.g., I consider him a friend.)
    exp_tag = ""

    doc = nlp("I consider him a friend.")
    comp_token = doc[4]  # "friend"
    assert vsf_string_constructor.classify_nominal_adjectival_form(comp_token) == exp_tag

    doc = nlp("I consider him happy.")
    comp_token = doc[3]  # "happy"
    assert vsf_string_constructor.classify_nominal_adjectival_form(comp_token) == exp_tag

    # case 2: 補語が名詞/形容詞かつ出力が to-inf  (e.g., I want to be a teacher.)
    exp_tag = "to-inf"

    doc = nlp("I want to be a teacher.")
    comp_token = doc[5]  # "teacher"
    assert vsf_string_constructor.classify_nominal_adjectival_form(comp_token) == exp_tag

    doc = nlp("I want to be happy.")
    comp_token = doc[4]  # "happy"
    assert vsf_string_constructor.classify_nominal_adjectival_form(comp_token) == exp_tag

    # case 3: 補語が名詞/形容詞かつ出力が -ing (e.g., I enjoy being a student.)
    exp_tag = "-ing"

    doc = nlp("I enjoy being a student.")
    comp_token = doc[4]  # "student"
    assert vsf_string_constructor.classify_nominal_adjectival_form(comp_token) == exp_tag

    doc = nlp("I enjoy being happy.")
    comp_token = doc[3]  # "happy"
    assert vsf_string_constructor.classify_nominal_adjectival_form(comp_token) == exp_tag

    # case 4: 補語が名詞/形容詞かつ出力が -ed (e.g., I found the car been a teacher.)
    exp_tag = "-ed"

    doc = nlp("I found the car been a teacher.")
    comp_token = doc[6]  # "teacher"
    assert vsf_string_constructor.classify_nominal_adjectival_form(comp_token) == exp_tag

    doc = nlp("I found the car been happy.")
    comp_token = doc[5]  # "happy"
    assert vsf_string_constructor.classify_nominal_adjectival_form(comp_token) == exp_tag

    # case 5: 補語が名詞/形容詞かつ出力が bare-inf (e.g., let him be a teacher.)
    exp_tag = "bare-inf"

    doc = nlp("Let him be a teacher.")
    comp_token = doc[4]  # "teacher"
    assert vsf_string_constructor.classify_nominal_adjectival_form(comp_token) == exp_tag

    doc = nlp("Let him be happy.")
    comp_token = doc[3]  # "happy"
    assert vsf_string_constructor.classify_nominal_adjectival_form(comp_token) == exp_tag

    # case 6: 補語が名詞/形容詞かつ出力が that (e.g., I know that he is a doctor.)
    exp_tag = "that"

    doc = nlp("I know that he is a doctor.")
    comp_token = doc[6]  # "doctor"
    assert vsf_string_constructor.classify_nominal_adjectival_form(comp_token) == exp_tag

    doc = nlp("I know that he is happy.")
    comp_token = doc[5]  # "happy"
    assert vsf_string_constructor.classify_nominal_adjectival_form(comp_token) == exp_tag


def test_process_single_token_verb_itself(nlp, vsf_string_constructor):
    """token == verb のとき ('v', '') を返す"""
    doc = Doc(vocab=nlp.vocab, words=["VERB"], spaces=[False])
    verb = doc[0]
    verb.dep_ = "ROOT"
    result = vsf_string_constructor._process_single_token(verb, verb)
    assert result == ("v", "")


def test_process_single_token_verb_copula(nlp, vsf_string_constructor):
    """token == verb かつ dep_='cop' のとき ('vcop', '') を返す"""
    doc = Doc(vocab=nlp.vocab, words=["VERB"], spaces=[False])
    verb = doc[0]
    verb.dep_ = "cop"
    result = vsf_string_constructor._process_single_token(verb, verb)
    assert result == ("vcop", "")


def test_process_single_token_auxiliary_skips(nlp, vsf_string_constructor):
    """aux/aux:pass トークンは None を返す"""
    doc = Doc(vocab=nlp.vocab, words=["VERB", "AUX"], spaces=[True, False])
    verb = doc[0]
    aux_token = doc[1]

    for dep in ["aux", "aux:pass"]:
        aux_token.dep_ = dep
        result = vsf_string_constructor._process_single_token(aux_token, verb)
        assert result is None, f"Expected None for dep_={dep}"


def test_process_single_token_conj_skips(nlp, vsf_string_constructor):
    """conj トークンは None を返す"""
    doc = Doc(vocab=nlp.vocab, words=["VERB", "CONJ"], spaces=[True, False])
    verb = doc[0]
    conj_token = doc[1]
    conj_token.dep_ = "conj"
    result = vsf_string_constructor._process_single_token(conj_token, verb)
    assert result is None


def test_process_single_token_obl_with_preposition(nlp, vsf_string_constructor):
    """obl トークンに case 子がある場合 ('obl', 'with') を返す"""
    doc = Doc(vocab=nlp.vocab, words=["VERB", "with", "OBL"], spaces=[True, True, False])
    verb = doc[0]
    prep_token = doc[1]
    obl_token = doc[2]

    obl_token.dep_ = "obl"
    prep_token.dep_ = "case"
    prep_token.head = obl_token

    result = vsf_string_constructor._process_single_token(obl_token, verb)
    assert result == ("obl", "with")


def test_process_single_token_obl_without_preposition(nlp, vsf_string_constructor):
    """obl トークンに case 子がない場合 ('obl', '') を返す"""
    doc = Doc(vocab=nlp.vocab, words=["VERB", "OBL"], spaces=[True, False])
    verb = doc[0]
    obl_token = doc[1]
    obl_token.dep_ = "obl"
    result = vsf_string_constructor._process_single_token(obl_token, verb)
    assert result == ("obl", "")


def test_process_single_token_adverbial_skips(nlp, vsf_string_constructor):
    """advcl/advmod 等の副詞トークン（obl 系を除く）は None を返す"""
    doc = Doc(vocab=nlp.vocab, words=["VERB", "ADV"], spaces=[True, False])
    verb = doc[0]
    adv_token = doc[1]

    adv_deps = ["advcl", "advcl:relcl", "advmod", "obl:agent", "obl:tmod"]
    for dep in adv_deps:
        adv_token.dep_ = dep
        result = vsf_string_constructor._process_single_token(adv_token, verb)
        assert result is None, f"Expected None for dep_={dep}"


def test_process_single_token_compound_prt(nlp, vsf_string_constructor):
    """compound:prt トークンは ('compound:prt', token.text) を返す"""
    doc = Doc(vocab=nlp.vocab, words=["VERB", "up"], spaces=[True, False])
    verb = doc[0]
    prt_token = doc[1]
    prt_token.dep_ = "compound:prt"
    result = vsf_string_constructor._process_single_token(prt_token, verb)
    assert result == ("compound:prt", "up")


def test_process_single_token_complement_noun(nlp, vsf_string_constructor):
    """xcomp/ccomp + 名詞タグ のとき ('ncomp', '') を返す (copula なし)"""
    doc = Doc(vocab=nlp.vocab, words=["VERB", "NOUN"], spaces=[True, False])
    verb = doc[0]
    noun_token = doc[1]
    noun_token.tag_ = "NN"

    for dep in ["xcomp", "ccomp"]:
        noun_token.dep_ = dep
        result = vsf_string_constructor._process_single_token(noun_token, verb)
        assert result == ("ncomp", ""), f"Expected ('ncomp', '') for dep_={dep}"


def test_process_single_token_complement_adjective(nlp, vsf_string_constructor):
    """xcomp/ccomp + 形容詞タグ のとき ('adjcomp', '') を返す (copula なし)"""
    doc = Doc(vocab=nlp.vocab, words=["VERB", "ADJ"], spaces=[True, False])
    verb = doc[0]
    adj_token = doc[1]
    adj_token.tag_ = "JJ"

    for dep in ["xcomp", "ccomp"]:
        adj_token.dep_ = dep
        result = vsf_string_constructor._process_single_token(adj_token, verb)
        assert result == ("adjcomp", ""), f"Expected ('adjcomp', '') for dep_={dep}"


def test_process_single_token_complement_verb(nlp, vsf_string_constructor):
    """xcomp + 動詞タグ のとき ('comp', <verb_form>) を返す"""
    doc = Doc(vocab=nlp.vocab, words=["VERB", "TO", "COMP_VERB"], spaces=[True, True, False])
    verb = doc[0]
    to_token = doc[1]
    comp_verb_token = doc[2]
    comp_verb_token.dep_ = "xcomp"
    to_token.head = comp_verb_token

    # to-inf ケース
    to_token.tag_ = "TO"
    comp_verb_token.tag_ = "VB"
    result = vsf_string_constructor._process_single_token(comp_verb_token, verb)
    assert result == ("comp", "to-inf")

    # bare-inf ケース (TO なし)
    to_token.tag_ = ""
    comp_verb_token.tag_ = "VB"
    result = vsf_string_constructor._process_single_token(comp_verb_token, verb)
    assert result == ("comp", "bare-inf")

    # -ing ケース
    comp_verb_token.tag_ = "VBG"
    result = vsf_string_constructor._process_single_token(comp_verb_token, verb)
    assert result == ("comp", "-ing")

    # -ed ケース
    comp_verb_token.tag_ = "VBN"
    result = vsf_string_constructor._process_single_token(comp_verb_token, verb)
    assert result == ("comp", "-ed")


def test_process_single_token_invalid_dependency_skips(nlp, vsf_string_constructor):
    """valid_tag_set 外の dep のトークンは None を返す"""
    doc = Doc(vocab=nlp.vocab, words=["VERB", "TEST"], spaces=[True, False])
    verb = doc[0]
    token = doc[1]

    invalid_deps = ["parataxis", "appos", "nsubj", "obl:nmod", "dep", "vocative"]
    for dep in invalid_deps:
        token.dep_ = dep
        result = vsf_string_constructor._process_single_token(token, verb)
        assert result is None, f"Expected None for dep_={dep}"


def test_process_single_token_other_valid_dependency(nlp, vsf_string_constructor):
    """obj/iobj 等の valid dep は (dep_, '') を返す"""
    doc = Doc(vocab=nlp.vocab, words=["VERB", "TEST"], spaces=[True, False])
    verb = doc[0]
    token = doc[1]

    for dep in ["obj", "iobj"]:
        token.dep_ = dep
        result = vsf_string_constructor._process_single_token(token, verb)
        assert result == (dep, ""), f"Expected ({dep!r}, '') but got {result}"


def test_process_single_token_obl_not_caught_by_adverbial(nlp, vsf_string_constructor):
    """obl は is_adverbial が True を返すが、is_dep_obl が先に捕捉する（評価順序確認）"""
    doc = Doc(vocab=nlp.vocab, words=["VERB", "OBL"], spaces=[True, False])
    verb = doc[0]
    obl_token = doc[1]
    obl_token.dep_ = "obl"

    assert vsf_string_constructor.is_adverbial(obl_token)

    result = vsf_string_constructor._process_single_token(obl_token, verb)
    assert result is not None
    assert result[0] == "obl"


def test_is_prepositional_advcl(nlp, vsf_string_constructor):
    """is_prepositional_advcl: 前置詞 mark を持つ advcl トークンの検出"""
    # True: advcl + mark(IN) + nsubj なし
    doc = Doc(vocab=nlp.vocab, words=["VERB", "for", "ADVCL"], spaces=[True, True, False])
    mark_token = doc[1]
    advcl_token = doc[2]
    advcl_token.dep_ = "advcl"
    mark_token.dep_ = "mark"
    mark_token.tag_ = "IN"
    mark_token.head = advcl_token
    assert vsf_string_constructor.is_prepositional_advcl(advcl_token)

    # False: advcl + mark(WRB) (when/where 等の副詞接続詞)
    mark_token.tag_ = "WRB"
    assert not vsf_string_constructor.is_prepositional_advcl(advcl_token)

    # False: advcl + mark(IN) + nsubj あり（有限節）
    doc = Doc(vocab=nlp.vocab, words=["VERB", "for", "ADVCL", "SUBJ"], spaces=[True, True, True, False])
    mark_token = doc[1]
    advcl_token = doc[2]
    nsubj_token = doc[3]
    advcl_token.dep_ = "advcl"
    mark_token.dep_ = "mark"
    mark_token.tag_ = "IN"
    mark_token.head = advcl_token
    nsubj_token.dep_ = "nsubj"
    nsubj_token.head = advcl_token
    assert not vsf_string_constructor.is_prepositional_advcl(advcl_token)

    # False: advcl + mark(IN) + nsubj:pass あり
    nsubj_token.dep_ = "nsubj:pass"
    assert not vsf_string_constructor.is_prepositional_advcl(advcl_token)

    # False: advcl + mark(IN) + nsubj:outer あり
    nsubj_token.dep_ = "nsubj:outer"
    assert not vsf_string_constructor.is_prepositional_advcl(advcl_token)

    # False: advcl + mark(IN) + csubj あり (clausal subject)
    nsubj_token.dep_ = "csubj"
    assert not vsf_string_constructor.is_prepositional_advcl(advcl_token)

    # False: advcl + mark(IN) + csubj:pass あり
    nsubj_token.dep_ = "csubj:pass"
    assert not vsf_string_constructor.is_prepositional_advcl(advcl_token)

    # False: advcl + mark(IN) + csubj:outer あり
    nsubj_token.dep_ = "csubj:outer"
    assert not vsf_string_constructor.is_prepositional_advcl(advcl_token)

    # False: advcl + mark(IN) + expl あり (expletive subject)
    nsubj_token.dep_ = "expl"
    assert not vsf_string_constructor.is_prepositional_advcl(advcl_token)

    # False: advcl + mark 子なし
    doc = Doc(vocab=nlp.vocab, words=["VERB", "ADVCL"], spaces=[True, False])
    advcl_token = doc[1]
    advcl_token.dep_ = "advcl"
    assert not vsf_string_constructor.is_prepositional_advcl(advcl_token)

    # False: 非 advcl + mark(IN)
    doc = Doc(vocab=nlp.vocab, words=["VERB", "for", "XCOMP"], spaces=[True, True, False])
    mark_token = doc[1]
    non_advcl_token = doc[2]
    non_advcl_token.dep_ = "xcomp"
    mark_token.dep_ = "mark"
    mark_token.tag_ = "IN"
    mark_token.head = non_advcl_token
    assert not vsf_string_constructor.is_prepositional_advcl(non_advcl_token)


def test_extract_mark_preposition(nlp, vsf_string_constructor):
    """extract_mark_preposition: mark(IN) 子から前置詞テキストを抽出"""
    # mark(IN) 子あり → 前置詞テキストを返す
    doc = Doc(vocab=nlp.vocab, words=["for", "ADVCL"], spaces=[True, False])
    mark_token = doc[0]
    advcl_token = doc[1]
    mark_token.dep_ = "mark"
    mark_token.tag_ = "IN"
    mark_token.head = advcl_token
    assert vsf_string_constructor.extract_mark_preposition(advcl_token) == "for"

    # mark(IN) が大文字/混在文字の場合も小文字化して返す
    doc = Doc(vocab=nlp.vocab, words=["FoR", "ADVCL"], spaces=[True, False])
    mark_token = doc[0]
    advcl_token = doc[1]
    mark_token.dep_ = "mark"
    mark_token.tag_ = "IN"
    mark_token.head = advcl_token
    assert vsf_string_constructor.extract_mark_preposition(advcl_token) == "for"

    # mark(WRB) 子のみ → 空文字を返す
    mark_token.tag_ = "WRB"
    assert vsf_string_constructor.extract_mark_preposition(advcl_token) == ""

    # mark 子なし → 空文字を返す
    doc = Doc(vocab=nlp.vocab, words=["NSUBJ", "ADVCL"], spaces=[True, False])
    nsubj_token = doc[0]
    advcl_token = doc[1]
    nsubj_token.dep_ = "nsubj"
    nsubj_token.head = advcl_token
    assert vsf_string_constructor.extract_mark_preposition(advcl_token) == ""

    # 複数の mark(IN) 子がある場合 → 最初のものを返す
    doc = Doc(vocab=nlp.vocab, words=["for", "of", "ADVCL"], spaces=[True, True, False])
    mark_token1 = doc[0]
    mark_token2 = doc[1]
    advcl_token = doc[2]
    mark_token1.dep_ = "mark"
    mark_token1.tag_ = "IN"
    mark_token1.head = advcl_token
    mark_token2.dep_ = "mark"
    mark_token2.tag_ = "IN"
    mark_token2.head = advcl_token
    extracted = vsf_string_constructor.extract_mark_preposition(advcl_token)
    assert extracted == "for"
    assert extracted != "of"


def test_process_single_token_prepositional_advcl(nlp, vsf_string_constructor):
    """prepositional advcl トークンは ('obl', 前置詞) を返す"""
    doc = Doc(vocab=nlp.vocab, words=["VERB", "for", "ADVCL"], spaces=[True, True, False])
    verb = doc[0]
    mark_token = doc[1]
    advcl_token = doc[2]
    advcl_token.dep_ = "advcl"
    mark_token.dep_ = "mark"
    mark_token.tag_ = "IN"
    mark_token.head = advcl_token

    result = vsf_string_constructor._process_single_token(advcl_token, verb)
    assert result == ("obl", "for")


def test_process_single_token_prepositional_advcl_with_nsubj_skips(nlp, vsf_string_constructor):
    """nsubj 子がある advcl トークンは None を返す（有限節として処理）"""
    doc = Doc(vocab=nlp.vocab, words=["VERB", "for", "ADVCL", "SUBJ"], spaces=[True, True, True, False])
    verb = doc[0]
    mark_token = doc[1]
    advcl_token = doc[2]
    nsubj_token = doc[3]
    advcl_token.dep_ = "advcl"
    mark_token.dep_ = "mark"
    mark_token.tag_ = "IN"
    mark_token.head = advcl_token
    nsubj_token.dep_ = "nsubj"
    nsubj_token.head = advcl_token

    result = vsf_string_constructor._process_single_token(advcl_token, verb)
    assert result is None


def test_process_single_token_prepositional_advcl_precedes_adverbial(nlp, vsf_string_constructor):
    """prepositional advcl は is_adverbial が True を返すが、is_prepositional_advcl が先に捕捉する"""
    doc = Doc(vocab=nlp.vocab, words=["VERB", "for", "ADVCL"], spaces=[True, True, False])
    verb = doc[0]
    mark_token = doc[1]
    advcl_token = doc[2]
    advcl_token.dep_ = "advcl"
    mark_token.dep_ = "mark"
    mark_token.tag_ = "IN"
    mark_token.head = advcl_token

    assert vsf_string_constructor.is_adverbial(advcl_token)

    result = vsf_string_constructor._process_single_token(advcl_token, verb)
    assert result is not None
    assert result[0] == "obl"


def test_integration_prepositional_advcl_produces_obl(nlp, vsf_string_constructor, verb_dependent_token_identifier):
    """前置詞 + 動名詞/名詞句の advcl パターンで obl スロットが出力される"""
    # "He blamed his friend for breaking the window."
    doc = nlp("He blamed his friend for breaking the window.")
    verb_token = doc[1]  # "blamed"
    verb_dependent_token_list = verb_dependent_token_identifier.identify_verb_dependent_tokens(verb_token)
    vsf_string, _ = vsf_string_constructor.construct_vsf_string(verb_token, verb_dependent_token_list)
    assert vsf_string == "v-obj-obl[for]", f"Expected 'v-obj-obl[for]' but got '{vsf_string}'"

    # "The traffic jam prevented me from arriving on time."
    doc = nlp("The traffic jam prevented me from arriving on time.")
    verb_token = doc[3]  # "prevented"
    verb_dependent_token_list = verb_dependent_token_identifier.identify_verb_dependent_tokens(verb_token)
    vsf_string, _ = vsf_string_constructor.construct_vsf_string(verb_token, verb_dependent_token_list)
    assert vsf_string == "v-obj-obl[from]", f"Expected 'v-obj-obl[from]' but got '{vsf_string}'"

    # "I accused her of being a liar."
    doc = nlp("I accused her of being a liar.")
    verb_token = doc[1]  # "accused"
    verb_dependent_token_list = verb_dependent_token_identifier.identify_verb_dependent_tokens(verb_token)
    vsf_string, _ = vsf_string_constructor.construct_vsf_string(verb_token, verb_dependent_token_list)
    assert vsf_string == "v-obj-obl[of]", f"Expected 'v-obj-obl[of]' but got '{vsf_string}'"


def test_integration_finite_advcl_still_skipped(nlp, vsf_string_constructor, verb_dependent_token_identifier):
    """有限節の advcl は引き続きスキップされる（回帰テスト）"""
    # "I eat when I am hungry." - 'when' は接続詞
    doc = nlp("I eat when I am hungry.")
    verb_token = doc[1]  # "eat"
    verb_dependent_token_list = verb_dependent_token_identifier.identify_verb_dependent_tokens(verb_token)
    vsf_string, _ = vsf_string_constructor.construct_vsf_string(verb_token, verb_dependent_token_list)
    assert "obl" not in vsf_string
    assert vsf_string == "v"

    # "She worked because she needed money." - 'because' は接続詞
    doc = nlp("She worked because she needed money.")
    verb_token = doc[1]  # "worked"
    verb_dependent_token_list = verb_dependent_token_identifier.identify_verb_dependent_tokens(verb_token)
    vsf_string, _ = vsf_string_constructor.construct_vsf_string(verb_token, verb_dependent_token_list)
    assert "obl" not in vsf_string
    assert vsf_string == "v"


# ---- comp 補助タグ: 助動詞の有無を考慮した修正 (#128) ----


def test_has_vbg_auxiliary_true_aux_pass(nlp, vsf_string_constructor):
    """VBG の aux:pass 子がある場合 (gerund-passive: 'being involved') に True を返す"""
    doc = Doc(vocab=nlp.vocab, words=["being", "involved"], spaces=[True, False])
    being_token = doc[0]
    involved_token = doc[1]
    being_token.tag_ = "VBG"
    being_token.dep_ = "aux:pass"
    being_token.head = involved_token
    assert vsf_string_constructor.has_vbg_auxiliary(involved_token)


def test_has_vbg_auxiliary_true_aux(nlp, vsf_string_constructor):
    """VBG の aux 子がある場合 (完了動名詞: 'having eaten') に True を返す"""
    doc = Doc(vocab=nlp.vocab, words=["having", "eaten"], spaces=[True, False])
    having_token = doc[0]
    eaten_token = doc[1]
    having_token.tag_ = "VBG"
    having_token.dep_ = "aux"
    having_token.head = eaten_token
    assert vsf_string_constructor.has_vbg_auxiliary(eaten_token)


def test_has_vbg_auxiliary_false_no_aux(nlp, vsf_string_constructor):
    """aux 子がない場合に False を返す"""
    doc = Doc(vocab=nlp.vocab, words=["involved"], spaces=[False])
    assert not vsf_string_constructor.has_vbg_auxiliary(doc[0])


def test_has_vbg_auxiliary_false_non_vbg_aux(nlp, vsf_string_constructor):
    """aux:pass 子があっても VBG でない場合 (e.g., 'been': VBN) に False を返す"""
    doc = Doc(vocab=nlp.vocab, words=["been", "involved"], spaces=[True, False])
    been_token = doc[0]
    involved_token = doc[1]
    been_token.tag_ = "VBN"
    been_token.dep_ = "aux:pass"
    been_token.head = involved_token
    assert not vsf_string_constructor.has_vbg_auxiliary(involved_token)


def test_has_vbg_auxiliary_true_vbg_sibling(nlp, vsf_string_constructor):
    """VBG aux が直接の子でなく同一 head の sibling として付く場合に True を返す
    ('having been in the building' で 'having' → aux of 'building'、'been' → cop of 'building')
    """
    doc = Doc(vocab=nlp.vocab, words=["having", "been", "building"], spaces=[True, True, False])
    having_token = doc[0]
    been_token = doc[1]
    building_token = doc[2]

    having_token.tag_ = "VBG"
    having_token.dep_ = "aux"
    having_token.head = building_token

    been_token.tag_ = "VBN"
    been_token.dep_ = "cop"
    been_token.head = building_token

    building_token.tag_ = "NN"
    building_token.dep_ = "ccomp"

    assert vsf_string_constructor.has_vbg_auxiliary(been_token)


def test_is_to_infinitive_vbg_head_with_to_on_aux(nlp, vsf_string_constructor):
    """VBG ヘッドで aux 子の左側に TO がある場合 (e.g., 'to be eating') に True を返す"""
    doc = Doc(vocab=nlp.vocab, words=["to", "be", "eating"], spaces=[True, True, False])
    to_token = doc[0]
    be_token = doc[1]
    eating_token = doc[2]

    to_token.tag_ = "TO"
    to_token.dep_ = "mark"
    to_token.head = be_token  # TO は be の左側の子

    be_token.tag_ = "VB"
    be_token.dep_ = "aux"
    be_token.head = eating_token

    eating_token.tag_ = "VBG"
    eating_token.dep_ = "xcomp"

    assert vsf_string_constructor.is_to_infinitive(eating_token)


def test_is_to_infinitive_vbn_head_with_to_on_aux(nlp, vsf_string_constructor):
    """VBN ヘッドで aux:pass 子の左側に TO がある場合 (e.g., 'to be involved') に True を返す"""
    doc = Doc(vocab=nlp.vocab, words=["to", "be", "involved"], spaces=[True, True, False])
    to_token = doc[0]
    be_token = doc[1]
    involved_token = doc[2]

    to_token.tag_ = "TO"
    to_token.dep_ = "mark"
    to_token.head = be_token

    be_token.tag_ = "VB"
    be_token.dep_ = "aux:pass"
    be_token.head = involved_token

    involved_token.tag_ = "VBN"
    involved_token.dep_ = "xcomp"

    assert vsf_string_constructor.is_to_infinitive(involved_token)


def test_is_to_infinitive_vbg_head_without_to_returns_false(nlp, vsf_string_constructor):
    """VBG ヘッドで TO がどこにもない場合 (e.g., 'being involved') に False を返す"""
    doc = Doc(vocab=nlp.vocab, words=["being", "involved"], spaces=[True, False])
    being_token = doc[0]
    involved_token = doc[1]

    being_token.tag_ = "VBG"
    being_token.dep_ = "aux:pass"
    being_token.head = involved_token

    involved_token.tag_ = "VBN"
    involved_token.dep_ = "xcomp"

    assert not vsf_string_constructor.is_to_infinitive(involved_token)


def test_is_complement_verb_modal_head(nlp, vsf_string_constructor):
    """MD タグのトークンが ccomp/xcomp 位置にある場合に True を返す（省略節対応）"""
    doc = Doc(vocab=nlp.vocab, words=["TEST"], spaces=[False])
    token = doc[0]
    token.tag_ = "MD"

    token.dep_ = "ccomp"
    assert vsf_string_constructor.is_complement_verb(token)

    token.dep_ = "xcomp"
    assert vsf_string_constructor.is_complement_verb(token)


def test_classify_verb_form_vb_in_finite_clause(nlp, vsf_string_constructor):
    """VB タグの動詞が ccomp かつ nsubj 子を持つ場合に 'that' を返す（bare-inf より優先）"""
    doc = Doc(vocab=nlp.vocab, words=["he", "can", "speak"], spaces=[True, True, False])

    nsubj_token = doc[0]
    nsubj_token.dep_ = "nsubj"
    nsubj_token.head = doc[2]

    aux_token = doc[1]
    aux_token.tag_ = "MD"
    aux_token.dep_ = "aux"
    aux_token.head = doc[2]

    verb_token = doc[2]
    verb_token.tag_ = "VB"
    verb_token.dep_ = "ccomp"

    assert vsf_string_constructor.classify_verb_form(verb_token) == "that"


def test_classify_verb_form_vbn_with_vbg_aux(nlp, vsf_string_constructor):
    """VBN タグの動詞が VBG の aux:pass 子 (being) を持つ場合に '-ing' を返す"""
    doc = Doc(vocab=nlp.vocab, words=["being", "involved"], spaces=[True, False])

    being_token = doc[0]
    being_token.tag_ = "VBG"
    being_token.dep_ = "aux:pass"
    being_token.head = doc[1]

    verb_token = doc[1]
    verb_token.tag_ = "VBN"
    verb_token.dep_ = "xcomp"

    assert vsf_string_constructor.classify_verb_form(verb_token) == "-ing"


def test_classify_verb_form_vbn_with_having_aux(nlp, vsf_string_constructor):
    """VBN タグの動詞が VBG の aux 子 (having) を持つ場合に '-ing' を返す"""
    doc = Doc(vocab=nlp.vocab, words=["having", "eaten"], spaces=[True, False])

    having_token = doc[0]
    having_token.tag_ = "VBG"
    having_token.dep_ = "aux"
    having_token.head = doc[1]

    verb_token = doc[1]
    verb_token.tag_ = "VBN"
    verb_token.dep_ = "xcomp"

    assert vsf_string_constructor.classify_verb_form(verb_token) == "-ing"


@pytest.mark.parametrize(
    ("sentence", "verb_index", "expected_vsf"),
    [
        pytest.param(
            "I know that he can speak English.",
            1,
            "v-comp[that]",
            id="know-modal-in-that-clause",
        ),
        pytest.param(
            "She advised what would be the best way.",
            1,
            "v-comp[that]",
            id="advise-modal-in-that-clause",
        ),
        pytest.param(
            "We considered that he had been in the room.",
            1,
            "v-comp[that]",
            id="consider-perfect-in-that-clause",
        ),
        pytest.param(
            "He denied being involved in the crime.",
            1,
            "v-comp[-ing]",
            id="deny-gerund-passive",
        ),
        pytest.param(
            "He admitted having eaten the cake.",
            1,
            "v-comp[-ing]",
            id="admit-perfect-gerund",
        ),
        pytest.param(
            "They allowed us to be eating in the restaurant.",
            1,
            "v-obj-comp[to-inf]",
            id="allow-to-inf-progressive",
        ),
        pytest.param(
            "You indicated you wouldn't.",
            1,
            "v-comp[that]",
            id="indicate-elliptical-modal",
        ),
        pytest.param(  # to have been a teacher が to-inf として正しく分類されることの確認
            "She claimed to have been a teacher.",
            1,
            "v-comp[to-inf]",
            id="claim-to-inf-perfect",
        ),
        pytest.param(
            "The suspect denied having been in the building then.",
            2,
            "v-comp[-ing]",
            id="deny-perfect-gerund-passive",
        ),
    ],
)
def test_integration_comp_subtag_aux_verb_fixes(
    nlp,
    vsf_string_constructor,
    verb_dependent_token_identifier,
    sentence,
    verb_index,
    expected_vsf,
):
    """comp 補助タグが助動詞の有無に関わらず正しく分類されることを確認する (#128)"""
    doc = nlp(sentence)
    verb_token = doc[verb_index]
    verb_dependent_token_list = verb_dependent_token_identifier.identify_verb_dependent_tokens(verb_token)
    vsf_string, _ = vsf_string_constructor.construct_vsf_string(verb_token, verb_dependent_token_list)
    assert vsf_string == expected_vsf, (
        f"sentence={sentence!r}, verb={verb_token.text!r}: expected {expected_vsf!r}, got {vsf_string!r}"
    )


@pytest.mark.parametrize(
    "sentence, verb_index, expected_vsf",
    [
        pytest.param(
            "I saw him break the beautiful vase.",
            1,
            "v-obj-comp[bare-inf]",
            id="ect-perception-saw",
        ),
        # TODO(#242): en_ud_trf_l1 では "beat" が VB と解析され v-obj-comp[bare-inf] となり失敗する。
        #       期待値 v-comp[that] が理想の挙動のため，モデル再学習または規則側で対応する。
        pytest.param(
            "I felt my heart beat fast.",
            1,
            "v-comp[that]",
            id="ect-perception-felt-vbd-limitation",
        ),
        pytest.param(
            "He heard someone sing a song.",
            1,
            "v-obj-comp[bare-inf]",
            id="ect-perception-heard",
        ),
    ],
)
def test_integration_ect_obj_detection(
    nlp,
    vsf_string_constructor,
    verb_dependent_token_identifier,
    sentence,
    verb_index,
    expected_vsf,
):
    """ECT 構文（知覚動詞 + 裸不定詞補語）で obj が正しく検出されることを確認する (#132)"""
    doc = nlp(sentence)
    verb_token = doc[verb_index]
    verb_dependent_token_list = verb_dependent_token_identifier.identify_verb_dependent_tokens(verb_token)
    vsf_string, _ = vsf_string_constructor.construct_vsf_string(verb_token, verb_dependent_token_list)
    assert vsf_string == expected_vsf, (
        f"sentence={sentence!r}, verb={verb_token.text!r}: expected {expected_vsf!r}, got {vsf_string!r}"
    )


@pytest.mark.parametrize(
    "sentence, verb_index, expected_vsf",
    [
        pytest.param(
            "I saw him break the beautiful vase.",
            3,
            "v-obj",
            id="ect-complement-verb-saw-break",
        ),
        pytest.param(
            "He heard her talk about it.",
            3,
            "v-obl[about]",
            id="ect-complement-verb-heard-talk",
        ),
        pytest.param(
            "I saw him push her.",
            3,
            "v-obj",
            id="ect-complement-verb-saw-push",
        ),
    ],
)
def test_integration_ect_complement_verb_own_vsf(
    nlp,
    vsf_string_constructor,
    verb_dependent_token_identifier,
    sentence,
    verb_index,
    expected_vsf,
):
    """ECT 補語動詞自身の VSF に obj/obl が先頭に誤挿入されないことを確認する (#138)"""
    doc = nlp(sentence)
    verb_token = doc[verb_index]
    verb_dependent_token_list = verb_dependent_token_identifier.identify_verb_dependent_tokens(verb_token)
    vsf_string, _ = vsf_string_constructor.construct_vsf_string(verb_token, verb_dependent_token_list)
    assert vsf_string == expected_vsf, (
        f"sentence={sentence!r}, verb={verb_token.text!r}: expected {expected_vsf!r}, got {vsf_string!r}"
    )

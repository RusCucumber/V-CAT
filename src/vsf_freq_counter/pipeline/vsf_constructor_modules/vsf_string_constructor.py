from abc import ABCMeta, abstractmethod
from collections.abc import Collection

from spacy.tokens import Token

from vsf_freq_counter.common.value_checker import validate_all_lengths_same

DEFAULT_VALID_DEP_SET = {"obj", "iobj", "ccomp", "xcomp", "obl", "compound:prt"}


class VSFStringConstructor(metaclass=ABCMeta):
    @abstractmethod
    def construct_vsf_string(
        self, verb: Token, verb_dependent_token_list: list[Token]
    ) -> tuple[str, list[Token]] | tuple[None, None]:
        raise NotImplementedError

    @abstractmethod
    def construct_vsf_string_from_list(
        self, verb_list: list[Token], verb_dependent_tokens_list: list[list[Token]]
    ) -> list[tuple[str, list[Token]] | tuple[None, None]]:
        raise NotImplementedError

    def __call__(
        self, verb_list: list[Token], verb_dependent_tokens_list: list[list[Token]]
    ) -> list[tuple[str, list[Token]] | tuple[None, None]]:
        return self.construct_vsf_string_from_list(verb_list, verb_dependent_tokens_list)


# VSF ではなく，VAC を構築するためのクラス
# TODO: rename vsf to vac in variables
class RefinedTAASSCVACStringConstructor(VSFStringConstructor):
    def __init__(self):
        pass

    def validate_verb_and_verb_dependent_token_list_pair(
        self, verb: Token, verb_dependent_token_list: list[Token]
    ) -> None:
        if verb not in verb_dependent_token_list:
            raise ValueError(f"{verb} must be in {verb_dependent_token_list}.")

        n_verb = 0
        for token in verb_dependent_token_list:
            if token == verb:
                n_verb += 1
            if n_verb > 1:
                raise ValueError(f"Only one {verb} must be included in {verb_dependent_token_list}")

        return

    # VSF 構築の適正検証
    def is_eligible_for_vac_construction(self, verb_dependent_token_list: list[Token]) -> bool:
        """
        - input: verb_dependent_token_list (list[Token]) ... verb and its adjacent tokens
        - output: bool
        Determines whether the verb and its adjacent tokens are eligible for VSF construction.
        Specifically, the following conditions are checked:
        1. True if the verb and its adjacent tokens total 2 or more words.
        2. True if the verb is a single word and is NOT a be-verb.
        3. True if the verb is a single word and is NOT used as a base form (i.e., False if only to + infinitive).
        """

        # 条件1. 動詞が1つ以上のトークンと隣接している場合 True
        if len(verb_dependent_token_list) >= 2:
            return True

        verb = verb_dependent_token_list[0]

        # 条件2. 動詞1語で，かつ，be動詞でない
        if verb.lemma_ == "be":
            return False

        # 条件3. 動詞1語，かつ，原型でない
        if verb.tag_ == "VB":
            return False

        return True

    # 動詞の種類を識別
    def classify_verb_or_copula(self, verb: Token) -> str:
        """
        - input: verb (Token) ... verb token
        - output: verb_type (str) ... v or vcop
        Analyzes whether the given verb has a cop(xxxx, verb) dependency relation.
        Returns "vcop" if it does, otherwise returns "v".
        """
        if verb.dep_ == "cop":
            return "vcop"

        return "v"

    # あるトークンが，特定の依存関係と品詞を満たすか判定する
    def does_token_satisfy_dependency_and_pos_condition(
        self, token: Token, target_dep: Collection[str], target_pos: Collection[str]
    ) -> bool:
        """
        - input:
            token (Token) ... token to check
            target_dep (Collection[str]) ... list of UD v2 dependency labels
            target_pos (Collection[str]) ... list of xpos tags
        - output: bool
        Validates the dependency label of the given token against target_dep and target_pos.
        """
        if token.dep_ not in target_dep:
            return False

        if token.tag_ not in target_pos:
            return False

        return True

    # 動詞の auxiliary かの判定 (e.g., 助動詞や受動態のための be 動詞)
    # NOTE: TAASSCではaux(MD, VERB)の関係性があるとき，auxをmodalと変更する処理があるが，vsf構築には関係ないため未実装
    def is_auxiliary_token(self, token: Token) -> bool:
        """
        - input: token (Token) ... token to check
        - output: bool
        Returns True if the dependency label of the given token is auxiliary.
        """

        # modal という依存関係は UD v2 には存在しないが，TAASSC に基づいて検証する
        target_dep = ["aux", "aux:pass", "modal"]
        target_pos = [token.tag_]

        return self.does_token_satisfy_dependency_and_pos_condition(token, target_dep, target_pos)

    # ncomp の判定
    def is_dep_ncomp(self, token: Token) -> bool:
        """
        - input: token (Token) ... token to check
        - output: bool
        Returns True only if the dependency label of the given token is xcomp or ccomp
        and the token's part of speech is a noun.
        """

        target_dep = ["xcomp", "ccomp"]
        target_pos = ["NN", "NNP", "NNPS", "NNS", "PRP", "PRP$", "CD", "DT"]

        return self.does_token_satisfy_dependency_and_pos_condition(token, target_dep, target_pos)

    # 補語が動詞かの判定
    def is_complement_verb(self, token: Token) -> bool:
        """
        - input: token (Token) ... token to check
        - output: bool
        Returns True if the given token is a verb and is used as a complement of another verb.
        """

        target_dep = ["xcomp", "ccomp"]
        target_pos = ["VB", "VBD", "VBG", "VBN", "VBP", "VBZ"]

        return self.does_token_satisfy_dependency_and_pos_condition(token, target_dep, target_pos)

    # to-inf 判定
    def is_to_infinitive(self, verb: Token) -> bool:
        """
        - input: verb (Token) ... verb token
        - output: bool
        Returns True if the verb is a to-infinitive.

        """
        if verb.tag_ != "VB":
            return False

        # TODO: copular verb の場合は verb.lefts に to が含まれない
        #       verb の head にアクセスし，その head の lefts に "TO" が含まれるか
        #       検証する必要あり！
        for left_token in verb.lefts:
            if left_token.tag_ == "TO":
                return True

        return False

    # 動名詞判定
    def is_gerund(self, verb: Token) -> bool:
        """
        - input: verb (Token) ... verb token
        - output: bool
        Returns True if the verb is a gerund (-ing form).
        """
        if verb.tag_ == "VBG":
            return True

        return False

    # 過去分詞判定
    def is_past_participle(self, verb: Token) -> bool:
        """
        - input: verb (Token) ... verb token
        - output: bool
        Returns True if the verb is a past participle (-ed form).
        """
        if verb.tag_ == "VBN":
            return True

        return False

    # 動詞の活用判定
    def classify_verb_form(self, verb: Token) -> str:
        """
        - input: verb (Token) ... verb token
        - output: "to-inf.", "-ing", "-ed", ""
        Classifies the verb inflection as to-infinitive, gerund, past participle, or other.
        """
        if self.is_to_infinitive(verb):
            return "to-inf"

        if self.is_gerund(verb):
            return "-ing"

        if self.is_past_participle(verb):
            return "-ed"

        return ""

    # VSF文字列の構築
    # TODO: verb と verb_dependent_token_list の組み合わせが妥当か検証する処理を追加
    # MEMO: verb_dependent_token_list をループで回して，verb と一致する場合のみ，
    # MEMO: → 諸々の処理をスキップするようにすれば良さそう
    # MEMO: ineligible verb の場合，(None, None) を返す
    def construct_vsf_string(
        self, verb: Token, verb_dependent_token_list: list[Token]
    ) -> tuple[str, list[Token]] | tuple[None, None]:
        """
        - input:
            verb (Token) ... verb token
            verb_dependent_token_list (list[Token]) ... verb and its adjacent tokens
        - output: (vsf_string, vsf_token_list) ... tuple of VSF string and list of adopted tokens
        Constructs the VSF string.
        """

        # 入力値の validation
        self.validate_verb_and_verb_dependent_token_list_pair(verb, verb_dependent_token_list)

        # vsf構築の条件を満たすか検証
        if not self.is_eligible_for_vac_construction(verb_dependent_token_list):
            return (None, None)

        vsf_label_list = []
        vsf_token_list: list[Token] = []
        complement_verb_tag = ""
        for token in verb_dependent_token_list:
            # vsf構築対象の動詞への処理
            if token == verb:
                vsf_label = self.classify_verb_or_copula(verb)
                vsf_label_list.append(vsf_label)
                vsf_token_list.append(token)
                continue

            # 「vsf構築対象の動詞」の隣接トークンへの処理
            if self.is_auxiliary_token(token):
                continue
            if self.is_dep_ncomp(token):
                vsf_label_list.append("ncomp")
                vsf_token_list.append(token)
                continue

            vsf_label_list.append(token.dep_)
            vsf_token_list.append(token)
            if self.is_complement_verb(token):
                # TODO: 現状の実装だと，目的語と補語の両方が動詞のvsfに対応できない
                # MEMO: 例) "I consider eating apples to make us happy."
                #       理論的に，上記の文は 2つの「動詞-xcomp->動詞句」依存関係がある
                #       1. consider-xcomp[-ing]->eating
                #       2. consider-xcomp[-to-inf]->make
                #       現状の実装では，上記の例の場合，後に現れる[-to-inf]がタグ付けされる
                # MEMO: ただ，en_ud_L1_combined_trf では "to make us happy" を "eating applese" の
                #       副詞節とみなす傾向にある．そのため，動詞に2つの動詞句が補語として自動アノテーションされる
                #       ケースは少ないかもしれない
                complement_verb_tag = self.classify_verb_form(token)

        vsf_string = "-".join(vsf_label_list)
        if complement_verb_tag != "":
            vsf_string += f"[{complement_verb_tag}]"

        return (vsf_string, vsf_token_list)

    # VSF文字列の構築（リスト版）
    def construct_vsf_string_from_list(
        self, verb_list: list[Token], verb_dependent_tokens_list: list[list[Token]]
    ) -> list[tuple[str, list[Token]] | tuple[None, None]]:
        """
        - input:
            verb_list (list[Token]) ... list of verb tokens
            verb_dependent_tokens_list (list[list[Token]]) ... list of lists of each verb and its adjacent tokens
        - output: vsf_result_list (list[tuple]) ... list of tuples of VSF string and adopted token list
        """
        validate_all_lengths_same(verb_list, verb_dependent_tokens_list)

        vsf_result_list = []
        for verb, verb_dependent_tokens in zip(verb_list, verb_dependent_tokens_list):
            vsf_result = self.construct_vsf_string(verb, verb_dependent_tokens)
            vsf_result_list.append(vsf_result)

        return vsf_result_list

    def __call__(
        self, verb_list: list[Token], verb_dependent_tokens_list: list[list[Token]]
    ) -> list[tuple[str, list[Token]] | tuple[None, None]]:
        """
        - input:
            verb_list (list[Token]) ... list of verb tokens
            verb_dependent_tokens_list (list[list[Token]]) ... list of lists of each verb and its adjacent tokens
        - output: vsf_result_list (list[tuple]) ... list of tuples of VSF string and adopted token list
        """

        return self.construct_vsf_string_from_list(verb_list, verb_dependent_tokens_list)


class VerbTypeTaggedVSFStringConstuctor(VSFStringConstructor):
    # Class-level default so deserialized instances (restored via __new__ without __init__)
    # can still resolve valid_tag_set through normal class-dict lookup.
    valid_tag_set: frozenset[str] = frozenset(DEFAULT_VALID_DEP_SET)

    def __init__(self, valid_tag_set: set[str] | None = None) -> None:
        if valid_tag_set is not None:
            self.valid_tag_set = frozenset(valid_tag_set)
        else:
            self.valid_tag_set = frozenset(DEFAULT_VALID_DEP_SET)

    def validate_verb_and_verb_dependent_token_list_pair(
        self, verb: Token, verb_dependent_token_list: list[Token]
    ) -> None:
        if verb not in verb_dependent_token_list:
            raise ValueError(f"{verb} must be in {verb_dependent_token_list}.")

        n_verb = 0
        for token in verb_dependent_token_list:
            if token == verb:
                n_verb += 1
            if n_verb > 1:
                raise ValueError(f"Only one {verb} must be included in {verb_dependent_token_list}")

        return

    # VSF 構築の適正検証
    def is_eligible_for_vsf_construction(self, verb_dependent_token_list: list[Token]) -> bool:
        """
        - input: verb_dependent_token_list (list[Token]) ... verb and its adjacent tokens
        - output: bool
        Determines whether the verb and its adjacent tokens are eligible for VSF construction.
        Specifically, the following conditions are checked:
        1. True if the verb and its adjacent tokens total 2 or more words.
        2. True if the verb is a single word and is NOT a be-verb.
        3. True if the verb is a single word and is NOT used as a base form (i.e., False if only to + infinitive).
        """

        # 条件1. 動詞が1つ以上のトークンと隣接している場合 True
        if len(verb_dependent_token_list) >= 2:
            return True

        verb = verb_dependent_token_list[0]

        # 条件2. 動詞1語で，かつ，be動詞でない
        if verb.lemma_ == "be":
            return False

        # 条件3. 動詞1語，かつ，原型でない
        if verb.tag_ == "VB":
            return False

        return True

    # 動詞の種類を識別
    def classify_verb_or_copula(self, verb: Token) -> str:
        """
        - input: verb (Token) ... verb token
        - output: verb_type (str) ... v or vcop
        Analyzes whether the given verb has a cop(xxxx, verb) dependency relation.
        Returns "vcop" if it does, otherwise returns "v".
        """
        if verb.dep_ == "cop":
            return "vcop"

        return "v"

    # あるトークンが，特定の依存関係と品詞を満たすか判定する
    def does_token_satisfy_dependency_and_pos_condition(
        self, token: Token, target_dep: Collection[str], target_pos: Collection[str]
    ) -> bool:
        """
        - input:
            token (Token) ... token to check
            target_dep (Collection[str]) ... list of UD v2 dependency labels
            target_pos (Collection[str]) ... list of xpos tags
        - output: bool
        Validates the dependency label of the given token against target_dep and target_pos.
        """
        if token.dep_ not in target_dep:
            return False

        if token.tag_ not in target_pos:
            return False

        return True

    # 動詞の auxiliary かの判定 (e.g., 助動詞や受動態のための be 動詞)
    # NOTE: TAASSCではaux(MD, VERB)の関係性があるとき，auxをmodalと変更する処理があるが，vsf構築には関係ないため未実装
    def is_auxiliary_token(self, token: Token) -> bool:
        """
        - input: token (Token) ... token to check
        - output: bool
        Returns True if the dependency label of the given token is auxiliary.
        """

        # modal という依存関係は UD v2 には存在しないが，TAASSC に基づいて検証する
        target_dep = ["aux", "aux:pass", "modal"]
        target_pos = [token.tag_]

        return self.does_token_satisfy_dependency_and_pos_condition(token, target_dep, target_pos)

    # adverbial の判定
    def is_adverbial(self, token: Token) -> bool:
        """
        - input: token (Token) ... token to check
        - output: bool
        Returns True if the dependency label of the given token is adverbial.
        See the target dependency labels below for details.
            - advcl
            - advcl:relcl
            - advmod
            - obl
            - obl:agent
            - obl:tmod
        """
        target_dep = ["advcl", "advcl:relcl", "advmod", "obl", "obl:agent", "obl:tmod"]
        target_pos = [token.tag_]

        return self.does_token_satisfy_dependency_and_pos_condition(token, target_dep, target_pos)

    def is_dep_obl(self, token: Token) -> bool:
        """
        - input: token (Token) ... token to check
        - output: bool
        Returns True if the dependency label of the given token is obl.
        """

        target_dep = ["obl"]
        target_pos = [token.tag_]

        return self.does_token_satisfy_dependency_and_pos_condition(token, target_dep, target_pos)

    def is_prepositional_advcl(self, token: Token) -> bool:
        """
        - input: token (Token) ... token to check
        - output: bool
        Returns True if the token is an adverbial clause (advcl) governed by a preposition
        rather than a subordinating conjunction. Specifically, all three conditions must hold:
        1. The token's dependency label is "advcl".
        2. The token has at least one child with dep_=="mark" and tag_=="IN" (preposition),
           e.g., "for", "of", "from", "without".
        3. The token has no child with a subject dependency
           (nsubj, nsubj:pass, nsubj:outer, csubj, csubj:pass, csubj:outer, expl),
           which distinguishes prepositional phrases from finite subordinate clauses.
        NOTE: "because"/"when" also have tag_=="IN"/"WRB", but finite clauses always surface
        an explicit subject in UD parses, making the nsubj-absence heuristic reliable.
        The subject-dep set is kept consistent with is_finite_clause().
        """
        if token.dep_ != "advcl":
            return False
        has_mark_preposition = any(child.dep_ == "mark" and child.tag_ == "IN" for child in token.children)
        if not has_mark_preposition:
            return False
        has_subject = any(
            child.dep_ in {"nsubj", "nsubj:pass", "nsubj:outer", "csubj", "csubj:pass", "csubj:outer", "expl"}
            for child in token.children
        )
        return not has_subject

    # ncomp の判定
    def is_complement_noun(self, token: Token) -> bool:
        """
        - input: token (Token) ... token to check
        - output: bool
        Returns True only if the dependency label of the given token is xcomp or ccomp
        and the token's part of speech is a noun.
        """

        target_dep = ["xcomp", "ccomp"]
        target_pos = ["NN", "NNP", "NNPS", "NNS", "PRP", "PRP$", "CD", "DT"]

        return self.does_token_satisfy_dependency_and_pos_condition(token, target_dep, target_pos)

    # adjcomp の判定
    def is_complement_adjective(self, token: Token) -> bool:
        """
        - input: token (Token) ... token to check
        - output: bool
        Returns True only if the dependency label of the given token is xcomp or ccomp
        and the token's part of speech is an adjective.
        """

        target_dep = ["xcomp", "ccomp"]
        target_pos = ["JJ", "JJR", "JJS"]

        return self.does_token_satisfy_dependency_and_pos_condition(token, target_dep, target_pos)

    # conj の判定
    def is_dep_conj(self, token: Token) -> bool:
        """
        - input: token (Token) ... token to check
        - output: bool
        Returns True if the dependency label of the given token is conj.
        """

        target_dep = ["conj"]
        target_pos = [token.tag_]

        return self.does_token_satisfy_dependency_and_pos_condition(token, target_dep, target_pos)

    # compound:prt の判定
    def is_dep_compound_prt(self, token: Token) -> bool:
        """
        - input: token (Token) ... token to check
        - output: bool
        Returns True if the dependency label of the given token is compound:prt.
        """

        target_dep = ["compound:prt"]
        target_pos = [token.tag_]

        return self.does_token_satisfy_dependency_and_pos_condition(token, target_dep, target_pos)

    # 補語が動詞かの判定
    def is_complement_verb(self, token: Token) -> bool:
        """
        - input: token (Token) ... token to check
        - output: bool
        Returns True if the given token is a verb and is used as a complement of another verb.
        MD (modal) を含めることで，省略節のヘッドが助動詞の場合 (e.g., "you wouldn't") も検出できる。
        """

        target_dep = ["xcomp", "ccomp"]
        target_pos = ["VB", "VBD", "VBG", "VBN", "VBP", "VBZ", "MD"]

        return self.does_token_satisfy_dependency_and_pos_condition(token, target_dep, target_pos)

    def _has_to_on_aux_children(self, token: Token) -> bool:
        """
        - input: token (Token) ... token to check
        - output: bool
        token の aux/aux:pass 子の lefts に TO タグがあるかを確認するヘルパー。
        is_to_infinitive で再利用される。
        """
        for child in token.children:
            if child.dep_ in ("aux", "aux:pass"):
                for left_token in child.lefts:
                    if left_token.tag_ == "TO":
                        return True
        return False

    # to-inf 判定
    def is_to_infinitive(self, verb: Token) -> bool:
        """
        - input: verb (Token) ... verb token
        - output: bool
        Returns True if the verb is a to-infinitive.
        VBG/VBN ヘッドの場合 (e.g., "to be eating", "to be involved") も検出するため，
        verb 自身の lefts に加え，aux/aux:pass 子の lefts も TO を検索する。
        cop の場合 (e.g., "to have been happy/a teacher") は head の lefts に加え，
        head の aux/aux:pass 子の lefts も検索する（TO が have 等に付く場合に対応）。
        """
        left_tokens = list(verb.lefts)
        if verb.dep_ == "cop":
            left_tokens = list(verb.head.lefts)

        for left_token in left_tokens:
            if left_token.tag_ == "TO":
                return True

        # aux/aux:pass 子の lefts にも TO があるか確認する (e.g., "to be eating")
        if self._has_to_on_aux_children(verb):
            return True

        # cop の場合，head の aux/aux:pass 子の lefts にも TO を検索する
        # (e.g., "to have been happy/a teacher": have が happy/teacher の aux で TO が have に付く)
        if verb.dep_ == "cop" and self._has_to_on_aux_children(verb.head):
            return True

        return False

    # 動名詞判定
    def is_gerund(self, verb: Token) -> bool:
        """
        - input: verb (Token) ... verb token
        - output: bool
        Returns True if the verb is a gerund (-ing form).
        """
        if verb.tag_ == "VBG":
            return True

        return False

    # 過去分詞判定
    def is_past_participle(self, verb: Token) -> bool:
        """
        - input: verb (Token) ... verb token
        - output: bool
        Returns True if the verb is a past participle (-ed form).
        """
        if verb.tag_ == "VBN":
            return True

        return False

    def is_bare_infinitive(self, verb: Token) -> bool:
        """
        - input: verb (Token) ... verb token
        - output: bool
        Returns True if the verb is a bare infinitive.
        """
        if verb.tag_ == "VB":
            return True

        return False

    def has_vbg_auxiliary(self, verb: Token) -> bool:
        """
        - input: verb (Token) ... verb token
        - output: bool
        VBG タグの aux/aux:pass トークン (being, having 等) を持つか判定する。
        gerund-passive (e.g., "being involved")・完了動名詞 (e.g., "having eaten") を検出する。
        copula 構文では VBG aux が cop と同じ head に付くため，sibling も確認する
        (e.g., "having been in the building": 'having' → aux of 'building', 'been' → cop of 'building')
        """
        for child in verb.children:
            if child.dep_ in ("aux", "aux:pass") and child.tag_ == "VBG":
                return True
        for sibling in verb.head.children:
            if (
                sibling != verb
                and sibling.dep_ in ("aux", "aux:pass")
                and sibling.tag_ == "VBG"
                and sibling.i < verb.i
            ):
                return True
        return False

    def is_finite_clause(self, verb: Token) -> bool:
        """
        - input: verb (Token) ... verb token
        - output: bool
        Returns True if the verb is a finite clause.
        Specifically, the following conditions are checked:
        1. The dependency label of the given verb is ccomp.
        2. If the given verb is a bare infinitive (VB), it is treated as non-finite
           (ECT construction, e.g., "I saw him break") UNLESS it has either:
           - a finite auxiliary dependent (dep_ in ("aux", "aux:pass") with tag_ in
             ("MD", "VBD", "VBP", "VBZ")), or
           - a complementizer dependent (dep_ == "mark" with text in {"that", "if", "whether"}).
           In those exceptional cases the VB is treated as finite.
        3. The given verb has a dependent token whose dependency label is:
            - nsubj,
            - nsubj:pass,
            - nsubj:outer,
            - csubj,
            - csubj:pass,
            - csubj:outer,
            - or expl.
        """

        if verb.dep_ != "ccomp":
            return False

        # VB (bare infinitive) は原則として有限節にはなれない（ECT 構文の ccomp に対応）。
        # ただし，有限形 aux (MD/VBD/VBP/VBZ) または従属接続詞 (that/if/whether) がある場合は
        # 有限節内の動詞として扱う（例: "he can speak" や "that he speak"）。
        if verb.tag_ == "VB":
            has_finite_aux = any(
                child.dep_ in ("aux", "aux:pass") and child.tag_ in ("MD", "VBD", "VBP", "VBZ")
                for child in verb.children
            )
            has_complementizer = any(
                child.dep_ == "mark" and child.text.lower() in {"that", "if", "whether"} for child in verb.children
            )
            if not has_finite_aux and not has_complementizer:
                return False

        for child in verb.children:
            if child.dep_ in ["nsubj", "nsubj:pass", "nsubj:outer", "csubj", "csubj:pass", "csubj:outer", "expl"]:
                return True

        return False

    # 動詞の活用判定
    def classify_verb_form(self, verb: Token) -> str:
        """
        - input: verb (Token) ... verb token
        - output: "to-inf", "that", "bare-inf", "-ing", "-ed", ""
        Classifies the verb inflection as to-infinitive, gerund, past participle, or other.
        NOTE: is_finite_clause を is_bare_infinitive より先に検査することで，
        that 節内の助動詞 (e.g., "can speak") が bare-inf と誤分類されるのを防ぐ。
        """
        if self.is_to_infinitive(verb):
            return "to-inf"

        if self.is_finite_clause(verb):
            return "that"

        if self.is_bare_infinitive(verb):
            return "bare-inf"

        if self.is_gerund(verb) or self.has_vbg_auxiliary(verb):
            return "-ing"

        if self.is_past_participle(verb):
            return "-ed"

        return ""

    # 名詞・形容詞が補語の場合の copula の活用判定
    def classify_nominal_adjectival_form(self, token: Token) -> str:
        """
        - input: token (Token) ... token to check
        - output: "that", "to-inf", "bare-inf", "-ing", "-ed", ""
        Classifies the copula complement form as finite clause, to-infinitive, bare infinitive, gerund,
        past participle, or other.
        """

        # 1. token と係り受け関係にある copula を抽出
        copula_token = None
        for child in token.children:
            if child.dep_ == "cop":
                copula_token = child
                break

        # 2. copula が存在しない場合: "being"/"having" 等の VBG aux があれば "-ing"，なければ空文字を返す
        if copula_token is None:
            if self.has_vbg_auxiliary(token):
                return "-ing"
            return ""

        # 3. copula の活用を判定
        copula_form = self.classify_verb_form(copula_token)

        if copula_form == "":
            # copula の dep_ は cop であるため、is_finite_clause が False となる
            # is_gerund や is_past_participle も False となるため、copula_form は "" となる
            return "that"

        # copula が bare-inf (VB) / -ed (VBN) / -ing (VBG) でも，
        # head が有限形 aux を持つ場合は有限節 (that)
        # e.g., "would be the best way" (MD aux) → that
        # e.g., "had been in the room" (VBD aux) → that
        # e.g., "is being silly" (VBZ aux) → that
        # 一方，有限形 aux のない bare-inf/-ed/-ing はそのまま返す
        # e.g., "Let him be a teacher" (no aux) → bare-inf
        # e.g., "found the car been a teacher" (no aux) → -ed
        if copula_form in ("bare-inf", "-ed", "-ing"):
            for child in token.children:
                if child.dep_ == "aux" and child.tag_ in ("MD", "VBD", "VBP", "VBZ"):
                    return "that"

        return copula_form

    # 入力 token と係り受け関係にある前置詞を抽出
    def extract_preposition(self, token: Token) -> str:
        """
        - input: token (Token) ... token to check
        - output: str
        Returns the lowercased preposition that has a case dependency relation with the given token.
        If there are multiple prepositions, returns the most left one.
        If there is no such preposition, returns an empty string.
        """

        for child in token.children:
            if child.dep_ == "case":
                return child.text.lower()

        return ""

    def extract_mark_preposition(self, token: Token) -> str:
        """
        - input: token (Token) ... token to check
        - output: str
        Returns the text of the first preposition that has a mark dependency relation with
        the given token and whose tag is "IN". Returns an empty string if no such child exists.
        """
        for child in token.children:
            if child.dep_ == "mark" and child.tag_ == "IN":
                return child.text.lower()
        return ""

    def substitute_comp(self, vsf_string: str) -> str:
        """
        - input: vsf_string (str) ... VSF string to substitute
        - output: str
        Substitutes "comp" for "xcomp", "ccomp", "ncomp", "adjcomp" in the given VSF string and returns the result.
        """

        substituted_vsf_string = vsf_string

        comp_labels = ["xcomp", "ccomp", "ncomp", "adjcomp"]
        for comp_label in comp_labels:
            substituted_vsf_string = substituted_vsf_string.replace(comp_label, "comp")

        return substituted_vsf_string

    def substitute_iobj(self, vsf_string: str) -> str:
        """
        - input: vsf_string (str) ... VSF string to substitute
        - output: str
        Substitutes "obj" for "iobj" in the given VSF string and returns the result.
        """

        substituted_vsf_string = vsf_string.replace("iobj", "obj")

        return substituted_vsf_string

    def get_vsf_string(self, vsf_label_list: list[str], tag_list: list[str]) -> str:
        """
        - input:
            vsf_label_list (list[str]) ... list of VSF labels
            tag_list (list[str]) ... list of tags
        - output: str
        Constructs the VSF string by combining the given vsf_label_list and tag_list.
        Specifically, the following steps are performed:
        1. For each index i,
            a. if tag_list[i] is not an empty string, combine vsf_label_list[i] and tag_list[i] as "label[tag]".
            b. If tag_list[i] is an empty string, use vsf_label_list[i] as is.
        2. Join the resulting list of strings with hyphens.
        3. Substitute "comp" for "xcomp", "ccomp", "ncomp", "adjcomp" in the resulting string.
        4. Substitute "obj" for "iobj" in the resulting string.
        """

        validate_all_lengths_same(vsf_label_list, tag_list)
        vsf_string_list = []
        for vsf_label, tag in zip(vsf_label_list, tag_list):
            if tag != "":
                vsf_string_list.append(f"{vsf_label}[{tag}]")
            else:
                vsf_string_list.append(vsf_label)
        vsf_string = "-".join(vsf_string_list)
        vsf_string = self.substitute_comp(vsf_string)
        vsf_string = self.substitute_iobj(vsf_string)
        return vsf_string

    def is_invalid_dependency(self, token: Token) -> bool:
        """
        - input: token (Token) ... token to check
        - output: bool
        Returns True if the dependency label of the given token is invalid for VSF construction.
        Specifically, this function returns True if self.valid_tag_set does NOT include the token's dependency label
        """
        return token.dep_ not in self.valid_tag_set

    def _process_single_token(  # noqa: C901
        self, token: Token, verb: Token
    ) -> tuple[str, str] | None:
        """
        - input: token (Token), verb (Token)
        - output: (vsf_label, tag) | None
        Classifies a single token for VSF construction.
        Returns None if the token should be skipped, otherwise (label, tag).
        NOTE: is_dep_obl and is_prepositional_advcl must be evaluated before is_adverbial —
        these tokens satisfy is_adverbial but must be included as obl[prep] rather than skipped.
        """
        if token == verb:
            return (self.classify_verb_or_copula(verb), "")
        if self.is_auxiliary_token(token):
            return None
        if self.is_dep_conj(token):
            return None
        if self.is_dep_obl(token):
            return ("obl", self.extract_preposition(token))
        if self.is_prepositional_advcl(token):
            return ("obl", self.extract_mark_preposition(token))
        if self.is_adverbial(token):
            return None
        if self.is_dep_compound_prt(token):
            return ("compound:prt", token.text.lower())
        if self.is_complement_noun(token):
            return ("ncomp", self.classify_nominal_adjectival_form(token))
        if self.is_complement_adjective(token):
            return ("adjcomp", self.classify_nominal_adjectival_form(token))
        if self.is_complement_verb(token):
            return ("comp", self.classify_verb_form(token))
        if self.is_invalid_dependency(token):
            return None
        return (token.dep_, "")

    def _find_covert_obj_from_complement_verb(
        self, complement_verb: Token, verb_dependent_token_list: list[Token]
    ) -> Token | None:
        """
        - input:
            complement_verb (Token) ... complement verb token (xcomp or ccomp)
            verb_dependent_token_list (list[Token]) ... current verb's dependent token list
        - output: Token | None
        ECT 構文（知覚動詞・使役動詞の非有限補語）において，補語動詞の nsubj 子を
        「covert obj」として返す。以下の条件をすべて満たす場合に限り返す:
        1. 補語動詞が有限節でない（is_finite_clause が False）
        2. 補語動詞に nsubj または nsubj:pass の子が存在する
        3. その子が verb_dependent_token_list に含まれていない（重複防止）
        """
        if self.is_finite_clause(complement_verb):
            return None
        for child in complement_verb.children:
            if child.dep_ in ("nsubj", "nsubj:pass") and child not in verb_dependent_token_list:
                return child
        return None

    def construct_vsf_string(
        self, verb: Token, verb_dependent_token_list: list[Token]
    ) -> tuple[str, list[Token]] | tuple[None, None]:
        """
        - input:
            verb (Token) ... verb token
            verb_dependent_token_list (list[Token]) ... verb and its adjacent tokens
        - output: (vsf_string, vsf_token_list) ... tuple of VSF string and list of adopted tokens
        Constructs the VSF string.
        """

        self.validate_verb_and_verb_dependent_token_list_pair(verb, verb_dependent_token_list)

        if not self.is_eligible_for_vsf_construction(verb_dependent_token_list):
            return (None, None)

        vsf_label_list: list[str] = []
        vsf_tag_list: list[str] = []
        vsf_token_list: list[Token] = []

        for token in verb_dependent_token_list:
            # ECT 構文の非有限補語動詞に対し，nsubj を covert obj として挿入
            # token != verb: verb 自身が xcomp/ccomp dep を持つ場合に誤挿入しないよう除外
            if self.is_complement_verb(token) and token != verb:
                covert_obj = self._find_covert_obj_from_complement_verb(token, verb_dependent_token_list)
                if covert_obj is not None:
                    vsf_label_list.append("obj")
                    vsf_tag_list.append("")
                    vsf_token_list.append(covert_obj)

            result = self._process_single_token(token, verb)
            if result is None:
                continue
            label, tag = result
            vsf_label_list.append(label)
            vsf_tag_list.append(tag)
            vsf_token_list.append(token)

        vsf_string = self.get_vsf_string(vsf_label_list, vsf_tag_list)

        return (vsf_string, vsf_token_list)

    # VSF文字列の構築（リスト版）
    def construct_vsf_string_from_list(
        self, verb_list: list[Token], verb_dependent_tokens_list: list[list[Token]]
    ) -> list[tuple[str, list[Token]] | tuple[None, None]]:
        """
        - input:
            verb_list (list[Token]) ... list of verb tokens
            verb_dependent_tokens_list (list[list[Token]]) ... list of lists of each verb and its adjacent tokens
        - output: vsf_result_list (list[tuple]) ... list of tuples of VSF string and adopted token list
        """
        validate_all_lengths_same(verb_list, verb_dependent_tokens_list)

        vsf_result_list = []
        for verb, verb_dependent_tokens in zip(verb_list, verb_dependent_tokens_list):
            vsf_result = self.construct_vsf_string(verb, verb_dependent_tokens)
            vsf_result_list.append(vsf_result)

        return vsf_result_list

    def __call__(
        self, verb_list: list[Token], verb_dependent_tokens_list: list[list[Token]]
    ) -> list[tuple[str, list[Token]] | tuple[None, None]]:
        """
        - input:
            verb_list (list[Token]) ... list of verb tokens
            verb_dependent_tokens_list (list[list[Token]]) ... list of lists of each verb and its adjacent tokens
        - output: vsf_result_list (list[tuple]) ... list of tuples of VSF string and adopted token list
        """

        return self.construct_vsf_string_from_list(verb_list, verb_dependent_tokens_list)

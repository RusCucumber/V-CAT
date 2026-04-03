from abc import ABCMeta, abstractmethod
from collections.abc import Collection

from spacy.tokens import Token

from vsf_freq_counter.common.value_checker import validate_all_lengths_same


class VSFStringConstructor(metaclass=ABCMeta):
    @abstractmethod
    def construct_vsf_string(
            self,
            verb: Token,
            verb_dependent_token_list: list[Token]
    ) -> tuple[str, list[Token]] | tuple[None, None]:
        raise NotImplementedError

    @abstractmethod
    def construct_vsf_string_from_list(
            self,
            verb_list: list[Token],
            verb_dependent_tokens_list: list[list[Token]]
    ) -> list[tuple[str, list[Token]] | tuple[None, None]]:
        raise NotImplementedError

    def __call__(
            self,
            verb_list: list[Token],
            verb_dependent_tokens_list: list[list[Token]]
    ) -> list[tuple[str, list[Token]] | tuple[None, None]]:
        return self.construct_vsf_string_from_list(verb_list, verb_dependent_tokens_list)

# VSF ではなく，VAC を構築するためのクラス
# TODO: rename vsf to vac in variables
class RefinedTAASSCVACStringConstructor(VSFStringConstructor):
    def __init__(self):
        pass

    def validate_verb_and_verb_dependent_token_list_pair(
            self,
            verb: Token,
            verb_dependent_token_list: list[Token]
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
    def is_eligible_for_vac_construction(self, verb_depedent_token_list: list[Token]) -> bool:
        """
        - input: verb_dependent_token_list (list[Token]) ... 動詞と，その動詞と隣接するトークンのリスト
        - output: bool
        動詞と，その動詞と隣接するトークンが VSF 構築に適当か判定する．具体的には以下の項目を確認する．
        1. 動詞と，その動詞と隣接するトークンが，全て合わせて2語以上の場合，True
        2. 動詞1語かつ，be 動詞で「ない」場合，True
        3. 動詞1語かつ，原型として利用され「ない」場合，True (i.e., to + infinitive だけの場合，False)
        """

        # 条件1. 動詞が1つ以上のトークンと隣接している場合 True
        if len(verb_depedent_token_list) >= 2:
            return True

        verb = verb_depedent_token_list[0]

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
        - input: verb (Token) ... 動詞
        - output: verb_type (str) ... v or vcop
        受け取った動詞 verb に cop(xxxx, verb) という依存関係があるか解析し，ある場合に vcop ない場合に v を返す
        """
        if verb.dep_ == "cop":
            return "vcop"

        return "v"

    # あるトークンが，特定の依存関係と品詞を満たすか判定する
    def does_token_satisfy_dependency_and_pos_condition(
            self,
            token: Token,
            target_dep: Collection[str],
            target_pos: Collection[str]
    ) -> bool:
        """
        - input:
            token (Token) ... トークン
            target_dep (Collection[str]) ... UD v2 ラベルのリスト
            target_pos (Collection[str]) ... xpos tag のリスト
        - output: bool
        受け取ったトークンの依存関係ラベルを target_dep と target_pos に応じて検証する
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
        - input: token (Token) ... トークン
        - output: bool
        受け取ったトークンの依存関係ラベルが auxiliary の場合に True を返す
        """

        # modal という依存関係は UD v2 には存在しないが，TAASSC に基づいて検証する
        target_dep = ["aux", "aux:pass", "modal"]
        target_pos = [token.tag_]

        return self.does_token_satisfy_dependency_and_pos_condition(token, target_dep, target_pos)

    # ncomp の判定
    def is_dep_ncomp(self, token: Token) -> bool:
        """
        - input: token (Token) ... トークン
        - output: bool
        受け取ったトークンの依存関係ラベルが xcomp か ccomp で，かつトークンの品詞が名詞の場合のみに True を返す
        """

        target_dep = ["xcomp", "ccomp"]
        target_pos = ["NN", "NNP", "NNPS", "NNS", "PRP", "PRP$", "CD", "DT"]

        return self.does_token_satisfy_dependency_and_pos_condition(token, target_dep, target_pos)

    # 補語が動詞かの判定
    def is_complement_verb(self, token: Token) -> bool:
        """
        - input: token (Token) ... トークン
        - output: bool
        受け取ったトークンが動詞でかつ，ある動詞の補語として使われている場合 True を返す
        """

        target_dep = ["xcomp", "ccomp"]
        target_pos = ["VB", "VBD", "VBG", "VBN", "VBP", "VBZ"]

        return self.does_token_satisfy_dependency_and_pos_condition(token, target_dep, target_pos)

    # to-inf 判定
    def is_to_infinitive(self, verb: Token) -> bool:
        """
        - input: verb (Token) ... 動詞
        - output: bool
        動詞が to+不定詞の場合に True を返す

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
        - input: verb (Token) ... 動詞
        - output: bool
        動詞が動名詞（-ing形) の場合に True を返す
        """
        if verb.tag_ == "VBG":
            return True

        return False

    # 過去分詞判定
    def is_past_participle(self, verb: Token) -> bool:
        """
        - input: verb (Token) ... 動詞
        - output: bool
        動詞がが過去分詞 (-ed) の場合に True を返す
        """
        if verb.tag_ == "VBN":
            return True

        return False

    # 動詞の活用判定
    def classify_verb_form(self, verb: Token) -> str:
        """
        - input: verb (Token) ... 動詞
        - output: "to-inf.", "-ing", "-ed", ""
        動詞の活用を to+不定詞，動名詞，過去分詞，それ以外 に判定する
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
    # MEMO: verb_depedent_token_list をループで回して，verb と一致する場合のみ，
    # MEMO: → 諸々の処理をスキップするようにすれば良さそう
    # MEMO: ineligible verb の場合，(None, None) を返す
    def construct_vsf_string(
            self,
            verb: Token,
            verb_dependent_token_list: list[Token]
    ) -> tuple[str, list[Token]] | tuple[None, None]:
        """
        - input:
            verb (Token) ... 動詞
            verb_dependent_token_list (list[Token]) ... 動詞と，その動詞と隣接するトークンのリスト
        - output: (vsf_string, vsf_token_list) ... VSF文字列と採用トークンリストのタプル
        vsf文字列を構築する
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
            self,
            verb_list: list[Token],
            verb_dependent_tokens_list: list[list[Token]]
    ) -> list[tuple[str, list[Token]] | tuple[None, None]]:
        """
        - input:
            verb_list (list[Token]) ... 動詞のリスト
            verb_dependent_tokens_list (list[list[Token]]) ... 動詞とその動詞と隣接するトークンのリストのリスト
        - output: vsf_result_list (list[tuple]) ... VSF文字列と採用トークンリストのタプルのリスト
        """
        validate_all_lengths_same(verb_list, verb_dependent_tokens_list)

        vsf_result_list = []
        for verb, verb_dependent_tokens in zip(verb_list, verb_dependent_tokens_list):
            vsf_result = self.construct_vsf_string(verb, verb_dependent_tokens)
            vsf_result_list.append(vsf_result)

        return vsf_result_list

    def __call__(
            self,
            verb_list: list[Token],
            verb_dependent_tokens_list: list[list[Token]]
    ) -> list[tuple[str, list[Token]] | tuple[None, None]]:
        """
        - input:
            verb_list (list[Token]) ... 動詞のリスト
            verb_dependent_tokens_list (list[list[Token]]) ... 動詞とその動詞と隣接するトークンのリストのリスト
        - output: vsf_result_list (list[tuple]) ... VSF文字列と採用トークンリストのタプルのリスト
        """

        return self.construct_vsf_string_from_list(verb_list, verb_dependent_tokens_list)


class VerbTypeTaggedVSFStringConstuctor(VSFStringConstructor):
    def __init__(self) -> None:
        pass

    def validate_verb_and_verb_dependent_token_list_pair(
            self,
            verb: Token,
            verb_dependent_token_list: list[Token]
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
    def is_eligible_for_vsf_construction(self, verb_depedent_token_list: list[Token]) -> bool:
        """
        - input: verb_dependent_token_list (list[Token]) ... 動詞と，その動詞と隣接するトークンのリスト
        - output: bool
        動詞と，その動詞と隣接するトークンが VSF 構築に適当か判定する．具体的には以下の項目を確認する．
        1. 動詞と，その動詞と隣接するトークンが，全て合わせて2語以上の場合，True
        2. 動詞1語かつ，be 動詞で「ない」場合，True
        3. 動詞1語かつ，原型として利用され「ない」場合，True (i.e., to + infinitive だけの場合，False)
        """

        # 条件1. 動詞が1つ以上のトークンと隣接している場合 True
        if len(verb_depedent_token_list) >= 2:
            return True

        verb = verb_depedent_token_list[0]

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
        - input: verb (Token) ... 動詞
        - output: verb_type (str) ... v or vcop
        受け取った動詞 verb に cop(xxxx, verb) という依存関係があるか解析し，ある場合に vcop ない場合に v を返す
        """
        if verb.dep_ == "cop":
            return "vcop"

        return "v"

    # あるトークンが，特定の依存関係と品詞を満たすか判定する
    def does_token_satisfy_dependency_and_pos_condition(
            self,
            token: Token,
            target_dep: Collection[str],
            target_pos: Collection[str]
    ) -> bool:
        """
        - input:
            token (Token) ... トークン
            target_dep (Collection[str]) ... UD v2 ラベルのリスト
            target_pos (Collection[str]) ... xpos tag のリスト
        - output: bool
        受け取ったトークンの依存関係ラベルを target_dep と target_pos に応じて検証する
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
        - input: token (Token) ... トークン
        - output: bool
        受け取ったトークンの依存関係ラベルが auxiliary の場合に True を返す
        """

        # modal という依存関係は UD v2 には存在しないが，TAASSC に基づいて検証する
        target_dep = ["aux", "aux:pass", "modal"]
        target_pos = [token.tag_]

        return self.does_token_satisfy_dependency_and_pos_condition(token, target_dep, target_pos)

    # adverbial の判定
    def is_adverbial(self, token: Token) -> bool:
        """
        - input: token (Token) ... トークン
        - output: bool
        以下の2つの条件を満たすか判定
        1. 動詞と副詞の関係性があるか
        2. 依存先の token に主語またはそれと同等の関係性がある token との依存関係があるか (i.e., closed な副詞句)

        なお，副詞は以下とする．
        - advcl (副詞句)
        - advcl:relcl
            (
                関係代名詞による副詞句;
                I tried to explain myself, which was a bad idea における advcl:relcl(explain, idea)
            ).
        - advmod (副詞)
        - obl (副詞的名詞; I will arrive there on Friday における obl(arrive, Friday))
        - obl:agent (受動態の動作主)
        - obl:tmod (時間に関する副詞的名詞)

        また，主語またはそれと同等の関係性は，依存関係が advcl のときのみ判定し，以下を対象とする
        - nsubj
        - nsubj:pass
        - nsubj:outer
        - csubj
        - csubj:pass
        - csubj:outer
        - expl
        """
        target_dep = ["advcl", "advcl:relcl", "advmod", "obl", "obl:agent", "obl:tmod"]
        target_pos = [token.tag_]

        # token が動詞と副詞的な依存関係を持つか判定
        ## 動詞と副詞的な依存関係を持たない場合，False を返す
        if not self.does_token_satisfy_dependency_and_pos_condition(token, target_dep, target_pos):
            return False

        # token の head が主語またはそれと同等の関係性を持つか判定
        ## token の依存関係が advcl でない場合，True を返す
        if token.dep_ != "advcl":
            return True

        target_subj_like_dep = [
            "nsubj", "nsubj:pass", "nsubj:outer",
            "csubj", "csubj:pass", "csubj:outer",
            "expl"
        ]
        for child_token in token.children:
            if child_token.dep_ in target_subj_like_dep:
                return True

        return False

    # ncomp の判定
    def is_dep_ncomp(self, token: Token) -> bool:
        """
        - input: token (Token) ... トークン
        - output: bool
        受け取ったトークンの依存関係ラベルが xcomp か ccomp で，かつトークンの品詞が名詞の場合のみに True を返す
        """

        target_dep = ["xcomp", "ccomp"]
        target_pos = ["NN", "NNP", "NNPS", "NNS", "PRP", "PRP$", "CD", "DT"]

        return self.does_token_satisfy_dependency_and_pos_condition(token, target_dep, target_pos)

    # 補語が動詞かの判定
    def is_complement_verb(self, token: Token) -> bool:
        """
        - input: token (Token) ... トークン
        - output: bool
        受け取ったトークンが動詞でかつ，ある動詞の補語として使われている場合 True を返す
        """

        target_dep = ["xcomp", "ccomp"]
        target_pos = ["VB", "VBD", "VBG", "VBN", "VBP", "VBZ"]

        return self.does_token_satisfy_dependency_and_pos_condition(token, target_dep, target_pos)

    # to-inf 判定
    def is_to_infinitive(self, verb: Token) -> bool:
        """
        - input: verb (Token) ... 動詞
        - output: bool
        動詞が to+不定詞の場合に True を返す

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
        - input: verb (Token) ... 動詞
        - output: bool
        動詞が動名詞（-ing形) の場合に True を返す
        """
        if verb.tag_ == "VBG":
            return True

        return False

    # 過去分詞判定
    def is_past_participle(self, verb: Token) -> bool:
        """
        - input: verb (Token) ... 動詞
        - output: bool
        動詞がが過去分詞 (-ed) の場合に True を返す
        """
        if verb.tag_ == "VBN":
            return True

        return False

    def is_bare_infinitive(self, verb: Token) -> bool:
        """
        - input: verb (Token) ... 動詞
        - output: bool
        動詞が原型不定詞 (bare infinitive) の場合に True を返す
        """
        if verb.tag_ == "VB":
            return True

        return False

    # 動詞の活用判定
    def classify_verb_form(self, verb: Token) -> str:
        """
        - input: verb (Token) ... 動詞
        - output: "to-inf.", "-ing", "-ed", ""
        動詞の活用を to+不定詞，動名詞，過去分詞，それ以外 に判定する
        """
        if self.is_to_infinitive(verb):
            return "to-inf"

        if self.is_gerund(verb):
            return "-ing"

        if self.is_past_participle(verb):
            return "-ed"

        if self.is_bare_infinitive(verb):
            return "bare-inf"

        return ""


    def construct_vsf_string(
            self,
            verb: Token,
            verb_dependent_token_list: list[Token]
    ) -> tuple[str, list[Token]] | tuple[None, None]:
        """
        - input:
            verb (Token) ... 動詞
            verb_dependent_token_list (list[Token]) ... 動詞と，その動詞と隣接するトークンのリスト
        - output: (vsf_string, vsf_token_list) ... VSF文字列と採用トークンリストのタプル
        vsf文字列を構築する
        """

        # 入力値の validation
        self.validate_verb_and_verb_dependent_token_list_pair(verb, verb_dependent_token_list)

        # vsf構築の条件を満たすか検証
        if not self.is_eligible_for_vsf_construction(verb_dependent_token_list):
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
            if self.is_adverbial(token):
                continue
            if self.is_dep_ncomp(token):
                vsf_label_list.append("ncomp")
                vsf_token_list.append(token)
                continue

            vsf_label_list.append(token.dep_)
            vsf_token_list.append(token)
            if self.is_complement_verb(token):
                complement_verb_tag = self.classify_verb_form(token)

        vsf_string = "-".join(vsf_label_list)
        if complement_verb_tag != "":
            vsf_string += f"[{complement_verb_tag}]"

        return (vsf_string, vsf_token_list)

    # VSF文字列の構築（リスト版）
    def construct_vsf_string_from_list(
            self,
            verb_list: list[Token],
            verb_dependent_tokens_list: list[list[Token]]
    ) -> list[tuple[str, list[Token]] | tuple[None, None]]:
        """
        - input:
            verb_list (list[Token]) ... 動詞のリスト
            verb_dependent_tokens_list (list[list[Token]]) ... 動詞とその動詞と隣接するトークンのリストのリスト
        - output: vsf_result_list (list[tuple]) ... VSF文字列と採用トークンリストのタプルのリスト
        """
        validate_all_lengths_same(verb_list, verb_dependent_tokens_list)

        vsf_result_list = []
        for verb, verb_dependent_tokens in zip(verb_list, verb_dependent_tokens_list):
            vsf_result = self.construct_vsf_string(verb, verb_dependent_tokens)
            vsf_result_list.append(vsf_result)

        return vsf_result_list

    def __call__(
            self,
            verb_list: list[Token],
            verb_dependent_tokens_list: list[list[Token]]
    ) -> list[tuple[str, list[Token]] | tuple[None, None]]:
        """
        - input:
            verb_list (list[Token]) ... 動詞のリスト
            verb_dependent_tokens_list (list[list[Token]]) ... 動詞とその動詞と隣接するトークンのリストのリスト
        - output: vsf_result_list (list[tuple]) ... VSF文字列と採用トークンリストのタプルのリスト
        """

        return self.construct_vsf_string_from_list(verb_list, verb_dependent_tokens_list)

from abc import ABCMeta, abstractmethod
from collections.abc import Collection, Iterator

from spacy.tokens import Token

from vsf_freq_counter.common.type_checker import validate_collection_of_str

_VERB_XPOS = frozenset({"VB", "VBD", "VBG", "VBN", "VBP", "VBZ"})
_COORDINATION_DEP = frozenset({"conj", "cc"})


class VerbDependentTokenIdentifier(metaclass=ABCMeta):
    @abstractmethod
    def identify_verb_dependent_tokens(self, verb: Token) -> list[Token]:
        raise NotImplementedError

    @abstractmethod
    def identify_verb_dependent_tokens_from_list(self, verb_list: list[Token]) -> list[list[Token]]:
        raise NotImplementedError


class TAASSCLikeVerbDependentTokenIdentifier(VerbDependentTokenIdentifier):
    def __init__(self, punct_dep_list: Collection[str] = ["punct", "discourse"]):
        self._punct_dep_list = validate_collection_of_str(punct_dep_list)

    @property
    def punct_dep_list(self) -> Collection[str]:
        return self._punct_dep_list

    def is_punctuation(self, token: Token) -> bool:
        if token.dep_ in self.punct_dep_list:
            return True

        return False

    def identify_eligible_adjacent_tokens(self, adjacent_token_generator: Iterator) -> list[Token]:
        adjacent_token_list = []
        for adjacent_token in adjacent_token_generator:
            if self.is_punctuation(adjacent_token):
                continue

            adjacent_token_list.append(adjacent_token)

        return adjacent_token_list

    def identify_verb_dependent_tokens(self, verb: Token) -> list[Token]:
        adjacent_left_token_list = self.identify_eligible_adjacent_tokens(verb.lefts)
        adjacent_right_token_list = self.identify_eligible_adjacent_tokens(verb.rights)

        verb_depndent_token_list = adjacent_left_token_list + [verb] + adjacent_right_token_list

        return verb_depndent_token_list

    def identify_verb_dependent_tokens_from_list(self, verb_list: list[Token]) -> list[list[Token]]:
        verb_depedent_tokens_list = []
        for verb in verb_list:
            verb_depndent_tokens = self.identify_verb_dependent_tokens(verb)
            verb_depedent_tokens_list.append(verb_depndent_tokens)

        return verb_depedent_tokens_list

    def __call__(self, verb_list: list[Token]) -> list[list[Token]]:
        return self.identify_verb_dependent_tokens_from_list(verb_list)


class RightwardVerbDependentTokenIdentifier(VerbDependentTokenIdentifier):
    def __init__(self, punct_dep_list: Collection[str] = ["punct", "discourse"]) -> None:
        self._punct_dep_list = validate_collection_of_str(punct_dep_list)

    @property
    def punct_dep_list(self) -> Collection[str]:
        return self._punct_dep_list

    def is_punctuation(self, token: Token) -> bool:
        if token.dep_ in self.punct_dep_list:
            return True

        return False

    def identify_eligible_adjacent_tokens(self, adjacent_token_generator: Iterator) -> list[Token]:
        adjacent_token_list = []
        for adjacent_token in adjacent_token_generator:
            if self.is_punctuation(adjacent_token):
                continue

            adjacent_token_list.append(adjacent_token)

        return adjacent_token_list

    def _has_only_coordination_rights(self, verb: Token) -> bool:
        """Judge whether the rightward tokens of the verb are empty or only coordination tokens."""

        for child in verb.rights:
            if self.is_punctuation(child):
                continue

            if child.dep_ not in _COORDINATION_DEP:
                return False
        return True

    def _find_first_conjunct_verb_with_rights(self, verb: Token) -> Token | None:
        for conjunct in verb.conjuncts:
            if conjunct.tag_ not in _VERB_XPOS:
                continue

            # If the conjunct verb has no rightward tokens or only coordination tokens,
            # -> skip it and check the next conjunct verb
            if self._has_only_coordination_rights(conjunct):
                continue
            return conjunct
        return None

    def identify_verb_dependent_tokens(self, verb: Token) -> list[Token]:
        adjacent_right_token_list = self.identify_eligible_adjacent_tokens(verb.rights)

        if (
            self._has_only_coordination_rights(verb)
            and verb.conjuncts
            and (conjunct_verb := self._find_first_conjunct_verb_with_rights(verb)) is not None
        ):
            adjacent_right_token_list = []
            for t in self.identify_eligible_adjacent_tokens(conjunct_verb.rights):
                if t.dep_ in _COORDINATION_DEP:
                    continue
                adjacent_right_token_list.append(t)

        return [verb] + adjacent_right_token_list

    def identify_verb_dependent_tokens_from_list(self, verb_list: list[Token]) -> list[list[Token]]:
        verb_depedent_tokens_list = []
        for verb in verb_list:
            verb_depndent_tokens = self.identify_verb_dependent_tokens(verb)
            verb_depedent_tokens_list.append(verb_depndent_tokens)

        return verb_depedent_tokens_list

    def __call__(self, verb_list: list[Token]) -> list[list[Token]]:
        return self.identify_verb_dependent_tokens_from_list(verb_list)

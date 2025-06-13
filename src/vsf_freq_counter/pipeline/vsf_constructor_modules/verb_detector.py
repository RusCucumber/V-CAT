from abc import ABCMeta, abstractmethod
from collections.abc import Collection
from typing import Optional

from spacy.tokens import Doc, Token

from vsf_freq_counter.common.type_checker import validate_collection_of_str


class VerbDetector(metaclass=ABCMeta):
    @abstractmethod
    def detect_verbs(self, doc: Doc) -> list[Token]:
        raise NotImplementedError

class TargetVerbDetector(VerbDetector):
    def __init__(
            self,
            verb_xpos_list: Collection[str] =["VB", "VBD", "VBG", "VBN", "VBP", "VBZ"],
            ineligible_dependency_list: Collection[str] =["aux", "aux:pass", "nsubj", "nsubj:pass", "iobj", "amod"],
            target_verb_list: Optional[Collection[str]] =None
        ):
        self._verb_xpos_list = validate_collection_of_str(verb_xpos_list)
        self._ineligible_dependency_list = validate_collection_of_str(ineligible_dependency_list)

        if target_verb_list is None:
            self._target_verb_list = None
            return

        self._target_verb_list = validate_collection_of_str(target_verb_list)

    @property
    def verb_xpos_list(self) -> Collection[str]:
        return self._verb_xpos_list

    @property
    def ineligible_dependency_list(self) -> Collection[str]:
        return self._ineligible_dependency_list

    @property
    def target_verb_list(self) -> Collection[str]|None:
        return self._target_verb_list

    def is_verb(self, token: Token) -> bool:
        xpos = token.tag_

        if xpos in self.verb_xpos_list:
            return True

        return False

    def is_eligible_verb(self, token: Token) -> bool:
        if token.dep_ in self.ineligible_dependency_list: # MEMO: 現状 Parser クラスと密結合...
            return False

        return True

    def is_target_verb(self, token: Token) -> bool:
        if self.target_verb_list is None:
            return True

        lemma = token.lemma_
        if lemma in self.target_verb_list:
            return True

        return False

    def detect_verbs(self, doc: Doc) -> list[Token]:
        verb_list = []
        for token in doc:
            if not self.is_verb(token):
                continue

            if not self.is_eligible_verb(token):
                continue

            if not self.is_target_verb(token):
                continue

            verb_list.append(token)

        return verb_list

    def __call__(self, doc: Doc) -> list[Token]:
        return self.detect_verbs(doc)

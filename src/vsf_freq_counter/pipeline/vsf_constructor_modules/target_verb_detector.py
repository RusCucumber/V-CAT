from typing import Iterable, List, Optional

from spacy.tokens import Doc, Token

VERB_XPOS_LIST = ["VB", "VBD", "VBG", "VBN", "VBP", "VBZ"]
INELIGIBLE_DEPENDENCY_LIST = ["aux", "aux:pass", "nsubj", "nsubj:pass", "iobj", "amod"]

class TargetVerbDetector:
    def __init__(self, target_verb_list: Optional[Iterable[str]] =None):
        if target_verb_list is None:
            self.target_verb_list = None
            return

        if not isinstance(target_verb_list, Iterable):
            raise TypeError(f"target_verb_list must be an Iterable object of str, not {type(target_verb_list)}.")

        if isinstance(target_verb_list, str):
            raise TypeError("target_verb_list must be an Iterable oject of str, not str.")

        if not all(isinstance(target_verb, str) for target_verb in target_verb_list):
            raise TypeError("target_verb_list must be an Iterable object of str. Included non-str element(s).")

        self.target_verb_list = target_verb_list

    def is_verb(self, token: Token) -> bool:
        xpos = token.tag_

        if xpos in VERB_XPOS_LIST:
            return True

        return False

    def is_eligible_verb(self, token: Token) -> bool:
        if token._.dep_udv2_ in INELIGIBLE_DEPENDENCY_LIST:
            return False

        return True

    def is_target_verb(self, token: Token) -> bool:
        if self.target_verb_list is None:
            return True

        lemma = token.lemma_
        if lemma in self.target_verb_list:
            return True

        return False

    def detect_verbs(self, doc: Doc) -> List[Token]:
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

    def __call__(self, doc: Doc) -> List[Token]:
        return self.detect_verbs(doc)

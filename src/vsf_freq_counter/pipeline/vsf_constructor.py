from abc import ABCMeta, abstractmethod
from collections.abc import Collection
from typing import Optional

from spacy.tokens import Token

from vsf_freq_counter.pipeline.vsf_constructor_modules.parser import EnUdL1CombinedTrfParser, Parser
from vsf_freq_counter.pipeline.vsf_constructor_modules.verb_dependent_token_identifier import (
    RightwardVerbDependentTokenIdentifier,
    TAASSCLikeVerbDependentTokenIdentifier,
    VerbDependentTokenIdentifier,
)
from vsf_freq_counter.pipeline.vsf_constructor_modules.verb_detector import TargetVerbDetector, VerbDetector
from vsf_freq_counter.pipeline.vsf_constructor_modules.vsf_string_constructor import (
    RefinedTAASSCVACStringConstructor,
    VerbTypeTaggedVSFStringConstuctor,
    VSFStringConstructor,
)


class VSFConstructor(metaclass=ABCMeta):
    @abstractmethod
    def construct(
            self,
            doc: str
    ) -> tuple[list[Token], list[tuple[str, list[Token]] | tuple[None, None]]]:
        raise NotImplementedError

    @property
    @abstractmethod
    def parser(self) -> Parser:
        raise NotImplementedError

    @property
    @abstractmethod
    def verb_detector(self) -> VerbDetector:
        raise NotImplementedError

    @property
    @abstractmethod
    def verb_dependent_token_identifier(self) -> VerbDependentTokenIdentifier:
        raise NotImplementedError

    @property
    @abstractmethod
    def vsf_string_constructor(self) -> VSFStringConstructor:
        raise NotImplementedError

class RefinedTAASSCVACConstructor(VSFConstructor):
    def __init__(
            self,
            verb_xpos_list: Collection[str] = ["VB", "VBD", "VBG", "VBN", "VBP", "VBZ"],
            ineligible_dependency_list: Collection[str] = ["aux", "aux:pass", "nsubj", "nsubj:pass", "iobj", "amod"],
            target_verb_list: Optional[Collection[str]] = None,
            punct_dep_list: Collection[str] = ["punct", "discourse"]
    ) -> None:
        self._parser = EnUdL1CombinedTrfParser()
        self._verb_detector = TargetVerbDetector(verb_xpos_list, ineligible_dependency_list, target_verb_list)
        self._verb_dependent_token_identifier = TAASSCLikeVerbDependentTokenIdentifier(punct_dep_list)
        self._vsf_string_constructor = RefinedTAASSCVACStringConstructor()

    @property
    def parser(self):
        return self._parser

    @property
    def verb_detector(self):
        return self._verb_detector

    @property
    def verb_dependent_token_identifier(self):
        return self._verb_dependent_token_identifier

    @property
    def vsf_string_constructor(self):
        return self._vsf_string_constructor

    def construct(
            self,
            doc: str
    ) -> tuple[list[Token], list[tuple[str, list[Token]] | tuple[None, None]]]:
        doc_parsed = self.parser(doc)
        verb_list = self.verb_detector(doc_parsed)
        verb_dependent_tokens_list = self._verb_dependent_token_identifier(verb_list)
        vsf_result_list = self.vsf_string_constructor(verb_list, verb_dependent_tokens_list)

        return verb_list, vsf_result_list

class VerbTypeTaggedVSFConstructor(VSFConstructor):
    def __init__(
            self,
            verb_xpos_list: Collection[str] = ["VB", "VBD", "VBG", "VBN", "VBP", "VBZ"],
            ineligible_dependency_list: Collection[str] = ["aux", "aux:pass", "nsubj", "nsubj:pass", "iobj", "amod"],
            target_verb_list: Optional[Collection[str]] = None,
            punct_dep_list: Collection[str] = ["punct", "discourse"]
    ) -> None:
        self._parser = EnUdL1CombinedTrfParser()
        self._verb_detector = TargetVerbDetector(verb_xpos_list, ineligible_dependency_list, target_verb_list)
        self._verb_dependent_token_identifier = RightwardVerbDependentTokenIdentifier(punct_dep_list)
        self._vsf_string_constructor = VerbTypeTaggedVSFStringConstuctor()

    @property
    def parser(self):
        return self._parser

    @property
    def verb_detector(self):
        return self._verb_detector

    @property
    def verb_dependent_token_identifier(self):
        return self._verb_dependent_token_identifier

    @property
    def vsf_string_constructor(self):
        return self._vsf_string_constructor

    def construct(
            self,
            doc: str
    ) -> tuple[list[Token], list[tuple[str, list[Token]] | tuple[None, None]]]:
        doc_parsed = self.parser(doc)
        verb_list = self.verb_detector(doc_parsed)
        verb_dependent_tokens_list = self._verb_dependent_token_identifier(verb_list)
        vsf_result_list = self.vsf_string_constructor(verb_list, verb_dependent_tokens_list)

        return verb_list, vsf_result_list

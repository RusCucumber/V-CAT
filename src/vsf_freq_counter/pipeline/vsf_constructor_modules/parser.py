from abc import ABCMeta, abstractmethod

import spacy
from spacy.tokens import Doc


class Parser(metaclass=ABCMeta):
    @abstractmethod
    def parse(self, doc: str) -> Doc:
        raise NotImplementedError

class EnUdL1CombinedTrfParser(Parser):
    def __init__(self):
        spacy.prefer_gpu() # type: ignore
        self.nlp = spacy.load("en_ud_L1_combined_trf")

    def parse(self, doc: str) -> Doc:
        doc_parsed = self.nlp(doc)
        return doc_parsed

    def __call__(self, doc: str) -> Doc:
        return self.parse(doc)

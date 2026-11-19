from abc import ABCMeta, abstractmethod

import spacy
from spacy.tokens import Doc


class Parser(metaclass=ABCMeta):
    @abstractmethod
    def parse(self, doc: str) -> Doc:
        raise NotImplementedError


class BatchProcessingParser(metaclass=ABCMeta):
    @abstractmethod
    def parse_batch(self, docs: list[str]) -> list[Doc]:
        raise NotImplementedError


class EnUdL1CombinedTrfParser(Parser):
    def __init__(self):
        spacy.prefer_gpu()  # type: ignore

        # NOTE: lemmatizer が実装されていないため，en_core_web_sm から取得
        #       英語の lemmatizer はルールベースのため，処理には影響を与えないだろう
        self.nlp = spacy.load("en_ud_L1_combined_trf")
        source_nlp = spacy.load("en_core_web_sm")

        self.nlp.add_pipe("attribute_ruler", source=source_nlp)
        self.nlp.add_pipe("lemmatizer", source=source_nlp)

    def parse(self, doc: str) -> Doc:
        doc_parsed = self.nlp(doc)
        return doc_parsed

    def __call__(self, doc: str) -> Doc:
        return self.parse(doc)


class BatchProcessingEnUdL1CombinedTrfParser(BatchProcessingParser):
    def __init__(self, batch_size: int = 32):
        spacy.prefer_gpu()  # type: ignore

        # NOTE: lemmatizer が実装されていないため，en_core_web_sm から取得
        #       英語の lemmatizer はルールベースのため，処理には影響を与えないだろう
        self.nlp = spacy.load("en_ud_L1_combined_trf")
        source_nlp = spacy.load("en_core_web_sm")

        self.nlp.add_pipe("attribute_ruler", source=source_nlp)
        self.nlp.add_pipe("lemmatizer", source=source_nlp)

        self._batch_size = batch_size

    def parse_batch(self, docs: list[str]) -> list[Doc]:
        docs_parsed = list(self.nlp.pipe(docs, batch_size=self._batch_size))
        return docs_parsed

    def __call__(self, docs: list[str]) -> list[Doc]:
        return self.parse_batch(docs)

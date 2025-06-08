import spacy
from spacy.tokens import Doc


class Parser:
    def __init__(self):
        spacy.prefer_gpu() # type: ignore
        self.nlp = spacy.load("en_core_web_trf")

    def parse(self, doc: str) -> Doc:
        doc_parsed = self.nlp(doc)
        return doc_parsed

    def __call__(self, doc: str) -> Doc:
        return self.parse(doc)

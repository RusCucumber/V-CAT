from abc import ABCMeta, abstractmethod

import spacy
from spacy.tokens import Doc

# TODO: 将来的に抽象クラスを使って，VSF construction pipeline のモジュールを実装
# MEMO: pipeline module 同士をなるべく疎結合にするため，spacy の Token object に extension を付ける方法を避ける
# MEMO: parser による品詞タグ・依存関係ラベルの揺れは，各モジュールのクラス変数で対応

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

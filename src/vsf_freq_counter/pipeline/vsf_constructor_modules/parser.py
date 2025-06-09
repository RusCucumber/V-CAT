import spacy
from spacy.tokens import Doc, Token

# MEMO: en_core_web_trf は UD と parsing のルールが全く異なり，後段の処理にも影響するため削除

def map_spacy_en_ud_L1_combined_trf_depparse_2_udv2(token: Token):
    return token.dep_

# MEMO: 例えば stanza では root を ROOT と表したりなど，ラベルの表記揺れがあるため，map 処理は残しておく
depparse_mapper = {
    "en_ud_L1_combined_trf": map_spacy_en_ud_L1_combined_trf_depparse_2_udv2
}

class Parser:
    # TODO: モデルを変更できるようにする
    def __init__(self):
        spacy.prefer_gpu() # type: ignore
        # 将来的にモデルが変わったとき，dep_udv2_ の getter を強制的に更新したいため，force=True を設定
        Token.set_extension("dep_udv2_", getter=depparse_mapper["en_ud_L1_combined_trf"], force=True)

        self.nlp = spacy.load("en_ud_L1_combined_trf")

    def parse(self, doc: str) -> Doc:
        doc_parsed = self.nlp(doc)
        return doc_parsed

    def __call__(self, doc: str) -> Doc:
        return self.parse(doc)

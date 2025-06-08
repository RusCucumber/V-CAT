import spacy
from spacy.tokens import Doc, Token


def map_spacy_trf_depparse_2_udv2(token: Token) -> str:
    mapper = {
        "acomp": "xcomp",
        "agent": "oblagent",
        "attr": "cop",
        "dative": "iobj",
        "dobj": "obj",
        "intj": "discourse",
        "meta": "discourse",
        "neg": "advmod",
        "npadvmod": "nmodtmod",
        "oprd": "obj",
        "pobj": "nmod",
        "poss": "nmodposs",
        "preconj": "ccpreconj",
        "predet": "det",
        "prep": "case",
        "prt": "compoundprt",
        "quantmod": "advmod",
        "relcl": "aclrelcl"
    }
    # NOTE:
    ## Although a spacy-trf dep. label set includes pcomp, that is not included in UD v2,
    ## pcomp is not transformed because it cannot uniquely map to a UD vs label.

    spacy_trf_dep = token.dep_
    if spacy_trf_dep not in mapper:
        return spacy_trf_dep

    return mapper[spacy_trf_dep]

depparse_mapper = {
    "en_core_web_trf": map_spacy_trf_depparse_2_udv2
}

class Parser:
    def __init__(self):
        spacy.prefer_gpu() # type: ignore
        Token.set_extension("dep_udv2_", getter=depparse_mapper["en_core_web_trf"])

        self.nlp = spacy.load("en_core_web_trf")

    def parse(self, doc: str) -> Doc:
        doc_parsed = self.nlp(doc)
        return doc_parsed

    def __call__(self, doc: str) -> Doc:
        return self.parse(doc)

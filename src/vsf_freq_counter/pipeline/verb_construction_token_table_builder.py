from abc import ABCMeta, abstractmethod

import pandas as pd
from spacy.tokens import Token

from vsf_freq_counter.common.value_checker import validate_all_lengths_same, validate_none_synchronized


class VerbConstructionTokenTableBuilder(metaclass=ABCMeta):
    @abstractmethod
    def build_verb_construction_token_table(
        self,
        verb_list: list[Token],
        vsf_string: list[str | None],
        vsf_token_list: list[list[Token] | None],
    ) -> pd.DataFrame:
        raise NotImplementedError

    def __call__(
        self,
        verb_list: list[Token],
        vsf_string: list[str | None],
        vsf_token_list: list[list[Token] | None],
    ) -> pd.DataFrame:
        return self.build_verb_construction_token_table(verb_list, vsf_string, vsf_token_list)


def _build_tokens_repr(token_list: list[Token], verb: Token) -> str:
    tokens: list[str] = []
    for t in token_list:
        if t == verb:
            tokens.append(t.lemma_)
            continue
        tokens.append(t.text)
    return str(tokens)


class BasicVerbConstructionTokenTableBuilder(VerbConstructionTokenTableBuilder):
    def build_verb_construction_token_table(
        self,
        verb_list: list[Token],
        vsf_string: list[str | None],
        vsf_token_list: list[list[Token] | None],
    ) -> pd.DataFrame:
        validate_all_lengths_same(verb_list, vsf_string, vsf_token_list)
        validate_none_synchronized(vsf_string, vsf_token_list)

        columns = ["verb", "construction", "tokens", "token_ids", "sentence", "sentence_tokens", "sentence_token_ids"]
        rows: list[dict] = []

        for i, vsf_str in enumerate(vsf_string):
            if vsf_str is None:
                continue

            verb = verb_list[i]
            token_list = vsf_token_list[i]

            tokens_repr = _build_tokens_repr(token_list, verb)  # type: ignore[arg-type]

            token_ids_repr = str([t.i for t in token_list])  # type: ignore[union-attr]

            rows.append(
                {
                    "verb": verb.lemma_,
                    "construction": vsf_str,
                    "tokens": tokens_repr,
                    "token_ids": token_ids_repr,
                    "sentence": verb.sent.text,
                    "sentence_tokens": str([t.text for t in verb.sent]),
                    "sentence_token_ids": str([t.i for t in verb.sent]),
                }
            )

        return pd.DataFrame(rows, columns=columns)

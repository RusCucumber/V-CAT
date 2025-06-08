import os
import re
from pathlib import Path
from typing import List

MAX_LENGTH = 1000000
EOS_PUNCTUATION = [".", "!", "?"]

class InvalidExtensionError(OSError):
    pass

class DocumentLoader:
    def __init__(self, max_length: int =MAX_LENGTH, eos_punctuation: List[str] =EOS_PUNCTUATION):
        self.__max_length = max_length
        self.__eos_punctuation = eos_punctuation

    def to_path(self, doc_txt_path: str|os.PathLike) -> Path:
        if isinstance(doc_txt_path, (str, os.PathLike)):
            return Path(doc_txt_path)

        raise ValueError(f"{doc_txt_path} is not str or os.PathLike object, but {type(doc_txt_path)}.")

    def check_is_exist(self, doc_txt_path: Path) -> None:
        if doc_txt_path.exists():
            return

        raise FileNotFoundError(f"{str(doc_txt_path)} was not found.")

    def check_is_txt_file(self, doc_txt_path: Path) -> None:
        suffix = doc_txt_path.suffix
        if suffix == ".txt":
            return

        raise InvalidExtensionError(f"{str(suffix)} is invalid extension. Use .txt file.")

    def clean_sentence(self, sentence_raw: str) -> str:
        sentence_clean = sentence_raw.strip()
        sentence_clean = re.sub(r"\s{2,}", " ", sentence_clean)

        if sentence_clean[-1] in self.__eos_punctuation:
            return sentence_clean

        sentence_clean += "."

        return sentence_clean

    def doc_2_sentence_list(self, doc_str_raw: str) -> List[str]:
        sentence_list_raw = doc_str_raw.splitlines()

        sentence_list = []
        for sentence_raw in sentence_list_raw:
            if len(sentence_raw) == 0:
                continue

            sentence_clean = self.clean_sentence(sentence_raw)

            sentence_list.append(sentence_clean)

        return sentence_list

    def concat_sentences(self, sentence_list: List[str]) -> List[str]:
        doc_list = []

        doc = ""
        for sentence in sentence_list:
            if len(doc) + len(sentence) > self.__max_length:
                doc_list.append(doc)
                doc = ""

            doc += f"{sentence} "

        doc_list.append(doc)

        return doc_list

    def load_document(self, doc_txt_pathlike: str|os.PathLike) -> List[str]:
        doc_txt_path: Path = self.to_path(doc_txt_pathlike)

        self.check_is_exist(doc_txt_path)
        self.check_is_txt_file(doc_txt_path)

        doc_str_raw = doc_txt_path.read_text()

        sentence_list = self.doc_2_sentence_list(doc_str_raw)
        doc_list = self.concat_sentences(sentence_list)

        return doc_list

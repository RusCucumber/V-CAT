import os
import re
from abc import ABCMeta, abstractmethod
from pathlib import Path
from typing import Any


class InvalidExtensionError(OSError):
    pass


class DocumentLoader(metaclass=ABCMeta):
    @abstractmethod
    def load_document(self, document_source: Any) -> list[str]:
        raise NotImplementedError


class TxtFileDocumentLoader(DocumentLoader):
    __concat_sentences: bool = True

    def __init__(
        self,
        max_length: int = 1000000,
        eos_punctuation: tuple[str, ...] = (".", "!", "?"),
        concat_sentences: bool = True,
    ):
        self.__max_length = max_length
        self.__eos_punctuation = eos_punctuation
        self.__concat_sentences = concat_sentences

    def to_path(self, doc_txt_path: str | os.PathLike) -> Path:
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

    def doc_2_sentence_list(self, doc_str_raw: str) -> list[str]:
        sentence_list_raw = doc_str_raw.splitlines()

        sentence_list = []
        for sentence_raw in sentence_list_raw:
            if len(sentence_raw) == 0:
                continue

            sentence_clean = self.clean_sentence(sentence_raw)

            sentence_list.append(sentence_clean)

        return sentence_list

    def concat_sentences(self, sentence_list: list[str]) -> list[str]:
        doc_list = []

        doc = ""
        for sentence in sentence_list:
            if len(doc) + len(sentence) > self.__max_length:
                doc_list.append(doc)
                doc = ""

            doc += f"{sentence} "

        doc_list.append(doc)

        return doc_list

    def load_document(self, document_source: str | os.PathLike) -> list[str]:
        doc_txt_path: Path = self.to_path(document_source)

        self.check_is_exist(doc_txt_path)
        self.check_is_txt_file(doc_txt_path)

        doc_str_raw = doc_txt_path.read_text()

        sentence_list = self.doc_2_sentence_list(doc_str_raw)

        if not self.__concat_sentences:
            return sentence_list

        doc_list = self.concat_sentences(sentence_list)

        return doc_list


class COCATxtFileDocumentLoader(DocumentLoader):
    __concat_sentences: bool = True
    __simple_sentence_splitting: bool = False

    def __init__(
        self,
        max_length: int = 1000000,
        eos_punctuation: tuple[str, ...] = (".", "!", "?"),
        concat_sentences: bool = True,
        simple_sentence_splitting: bool = False,
    ):
        self.__max_length = max_length
        self.__eos_punctuation = eos_punctuation
        self.__tags = ["<p>", "<h>"]
        self.__anonymized_tag = "@ @ @ @ @ @ @ @ @ @"
        self.__text_id_regex = re.compile(r"@@\S+")
        self.__concat_sentences = concat_sentences
        self.__simple_sentence_splitting = simple_sentence_splitting

    def to_path(self, doc_txt_path: str | os.PathLike) -> Path:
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

    def remove_text_id(self, sentence_raw: str) -> str:
        sentence_clean = self.__text_id_regex.sub("", sentence_raw)

        return sentence_clean

    def remove_tags(self, sentence_raw: str) -> str:
        sentence_clean = sentence_raw
        for tag in self.__tags:
            sentence_clean = sentence_clean.replace(tag, " ")

        return sentence_clean

    def replace_anonymized_tag(self, sentence_raw: str) -> str:
        sentence_clean = sentence_raw.replace(self.__anonymized_tag, "X")

        return sentence_clean

    def split_sentence_simple(self, sentence_raw: str) -> list[str]:
        sentence = sentence_raw.rstrip() + " "
        parts = re.split(r" [.!?] ", sentence)
        return [p.strip() for p in parts if len(p.strip()) > 1]

    def clean_sentence(self, sentence_raw: str) -> str:
        sentence_clean = sentence_raw.strip()
        sentence_clean = re.sub(r"\s{2,}", " ", sentence_clean)

        if sentence_clean[-1] in self.__eos_punctuation:
            return sentence_clean

        sentence_clean += "."

        return sentence_clean

    def _preprocess_line(self, sentence_raw: str) -> str:
        sentence = self.remove_text_id(sentence_raw)
        sentence = self.remove_tags(sentence)
        sentence = self.replace_anonymized_tag(sentence)
        return sentence

    def _line_to_sentences(self, sentence_raw: str) -> list[str]:
        preprocessed = self._preprocess_line(sentence_raw)
        if self.__simple_sentence_splitting:
            return [self.clean_sentence(sub) for sub in self.split_sentence_simple(preprocessed)]
        return [self.clean_sentence(preprocessed)]

    def doc_2_sentence_list(self, doc_str_raw: str) -> list[str]:
        return [
            sentence
            for line in doc_str_raw.splitlines()
            if line
            for sentence in self._line_to_sentences(line)
        ]

    def concat_sentences(self, sentence_list: list[str]) -> list[str]:
        doc_list = []

        doc = ""
        for sentence in sentence_list:
            if len(doc) + len(sentence) > self.__max_length:
                doc_list.append(doc)
                doc = ""

            doc += f"{sentence} "

        doc_list.append(doc)

        return doc_list

    def load_document(self, document_source: str | os.PathLike) -> list[str]:
        doc_txt_path: Path = self.to_path(document_source)

        self.check_is_exist(doc_txt_path)
        self.check_is_txt_file(doc_txt_path)

        doc_str_raw = doc_txt_path.read_text()

        sentence_list = self.doc_2_sentence_list(doc_str_raw)

        if not self.__concat_sentences:
            return sentence_list

        doc_list = self.concat_sentences(sentence_list)

        return doc_list

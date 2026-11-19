from pathlib import Path

import pytest

from vsf_freq_counter.pipeline.document_loader import (
    COCATxtFileDocumentLoader,
    InvalidExtensionError,
    TxtFileDocumentLoader,
)


@pytest.fixture
def max_length() -> int:
    return 100

@pytest.fixture
def document_loader(max_length):
    document_loader = TxtFileDocumentLoader(max_length)

    return document_loader

SAMPLE_DOCUMENT = """He helps me solve this problem.
He helps me solve this problem!
He helps me solve this problem?
I enjoy    reading books.
You stopped to drink coffee
They ask me to share documents.
I live in Tokyo.
He is a professor.
I had to study math.
We should sleep now.
"""


@pytest.fixture
def raw_dir(tmp_path: Path) -> Path:
    """sample_1.txt / sample_2.txt / sample_3.tsv を置いた一時ディレクトリ（sample_4.txt は存在しない）。"""
    for name in ("sample_1.txt", "sample_2.txt", "sample_3.tsv"):
        (tmp_path / name).write_text(SAMPLE_DOCUMENT, encoding="utf-8")
    return tmp_path

def test_to_path(document_loader):
    # 正常系
    result = document_loader.to_path("sample_1.txt")
    assert isinstance(result, Path)

    result = document_loader.to_path(Path("sample_1.txt"))
    assert isinstance(result, Path)

    # 異常系
    with pytest.raises(ValueError) as excinfo:
        document_loader.to_path(0)
        assert "is not str or os.PathLike object, but" in str(excinfo.value)

    with pytest.raises(ValueError) as excinfo:
        document_loader.to_path(0.1)
        assert "is not str or os.PathLike object, but" in str(excinfo.value)

    with pytest.raises(ValueError) as excinfo:
        document_loader.to_path(b"sample_1.txt")
        assert "is not str or os.PathLike object, but" in str(excinfo.value)

def test_check_is_exist(document_loader, raw_dir):
    # 正常系
    result = document_loader.check_is_exist(raw_dir / "sample_1.txt")
    assert result is None

    result = document_loader.check_is_exist(raw_dir / "sample_2.txt")
    assert result is None

    result = document_loader.check_is_exist(raw_dir / "sample_3.tsv")
    assert result is None

    # 異常系
    with pytest.raises(FileNotFoundError) as excinfo:
        document_loader.check_is_exist(raw_dir / "sample_4.txt")
        assert "was not found." in str(excinfo.value)

def test_check_is_txt_file(document_loader, raw_dir):
    # 正常系
    result = document_loader.check_is_txt_file(raw_dir / "sample_1.txt")
    assert result is None

    result = document_loader.check_is_txt_file(raw_dir / "sample_2.txt")
    assert result is None

    result = document_loader.check_is_txt_file(raw_dir / "sample_4.txt")
    assert result is None

    # 異常系
    with pytest.raises(InvalidExtensionError) as excinfo:
        document_loader.check_is_txt_file(raw_dir / "sample_3.tsv")
        assert "is invalid extension. Use .txt file." in str(excinfo.value)

@pytest.mark.parametrize(("sentence_raw", "expected"),[
    ("He helps me solve this problem.", "He helps me solve this problem."),
    ("He helps me solve this problem!", "He helps me solve this problem!"),
    ("He helps me solve this problem?", "He helps me solve this problem?"),
    ("I enjoy    reading books.", "I enjoy reading books."),
    ("You stopped to drink coffee", "You stopped to drink coffee."),
    ("I had to study math. ", "I had to study math."),
    (" I live in Tokyo.", "I live in Tokyo."),
])
def test_clean_sentence(document_loader, sentence_raw, expected):
    sentence_clean = document_loader.clean_sentence(sentence_raw)
    assert sentence_clean == expected

def test_doc_2_sentence_list(document_loader, mocker):
    doc_str_raw = """He helps me solve this problem.
    He helps me solve this problem!
    He helps me solve this problem?

    I enjoy    reading books.
    You stopped to drink coffee
    I had to study math.

     I live in Tokyo."""

    expected = [
        "THIS IS A FAKE SENTENCE.",
        "THIS IS A FAKE SENTENCE.",
        "THIS IS A FAKE SENTENCE.",
        "THIS IS A FAKE SENTENCE.",
        "THIS IS A FAKE SENTENCE.",
        "THIS IS A FAKE SENTENCE.",
        "THIS IS A FAKE SENTENCE.",
    ]

    fake_sentence_clean = "THIS IS A FAKE SENTENCE."

    mock_clean_sentece = mocker.patch.object(TxtFileDocumentLoader, "clean_sentence", return_value=fake_sentence_clean)

    result = document_loader.doc_2_sentence_list(doc_str_raw)
    assert result == expected
    mock_clean_sentece.assert_called()

def test_concat_sentences(document_loader):
    sentence_list = [
        "He helps me solve this problem.",
        "He helps me solve this problem!",
        "He helps me solve this problem?",
        "I enjoy reading books.",
        "You stopped to drink coffee.",
        "I had to study math.",
        "I live in Tokyo."
    ]

    expected = [
        "He helps me solve this problem. He helps me solve this problem! He helps me solve this problem? ",
        "I enjoy reading books. You stopped to drink coffee. I had to study math. I live in Tokyo. "
    ]

    result = document_loader.concat_sentences(sentence_list)
    assert result == expected

# 上記メソッドの統合テスト
def test_load_document(document_loader, raw_dir):
    expected = [
        "He helps me solve this problem. He helps me solve this problem! He helps me solve this problem? ",
        "I enjoy reading books. You stopped to drink coffee. They ask me to share documents. I live in Tokyo. ",
        "He is a professor. I had to study math. We should sleep now. "
    ]

    # 正常系
    doc_str_raw_1 = str(raw_dir / "sample_1.txt")
    result_1 = document_loader.load_document(doc_str_raw_1)
    assert result_1 == expected

    doc_str_raw_2 = raw_dir / "sample_2.txt"
    result_2 = document_loader.load_document(doc_str_raw_2)
    assert result_2 == expected

    # 異常系
    ## 無効なパスが入力された場合
    doc_str_raw_3 = 0
    with pytest.raises(ValueError) as excinfo:
        document_loader.load_document(doc_str_raw_3)
        assert "is not str or os.PathLike object, but" in str(excinfo.value)

    doc_str_raw_4 = 0.1
    with pytest.raises(ValueError) as excinfo:
        document_loader.load_document(doc_str_raw_4)
        assert "is not str or os.PathLike object, but" in str(excinfo.value)

    doc_str_raw_5 = b"sample_1.txt"
    with pytest.raises(ValueError) as excinfo:
        document_loader.load_document(doc_str_raw_5)
        assert "is not str or os.PathLike object, but" in str(excinfo.value)

    ## 存在しないパスが入力された場合
    doc_str_raw_6 = raw_dir / "sample_4.txt"
    with pytest.raises(FileNotFoundError) as excinfo:
        document_loader.load_document(doc_str_raw_6)
        assert "was not found." in str(excinfo.value)

    ## txt ファイル以外が入力された場合
    doc_str_raw_6 = raw_dir / "sample_3.tsv"
    with pytest.raises(InvalidExtensionError) as excinfo:
        document_loader.load_document(doc_str_raw_6)
        assert "is invalid extension. Use .txt file." in str(excinfo.value)


def test_load_document_without_concat(tmp_path):
    doc_content = (
        "He helps me solve this problem.\n"
        "He helps me solve this problem!\n"
        "He helps me solve this problem?\n"
        "\n"
        "I enjoy    reading books.\n"
        "You stopped to drink coffee\n"
        "I had to study math.\n"
        " I live in Tokyo."
    )

    doc_file = tmp_path / "sample.txt"
    doc_file.write_text(doc_content)

    loader = TxtFileDocumentLoader(concat_sentences=False)
    result = loader.load_document(doc_file)

    expected = [
        "He helps me solve this problem.",
        "He helps me solve this problem!",
        "He helps me solve this problem?",
        "I enjoy reading books.",
        "You stopped to drink coffee.",
        "I had to study math.",
        "I live in Tokyo.",
    ]

    assert result == expected


@pytest.mark.parametrize(("sentence_raw", "expected"), [
    ("He helps me .", ["He helps me"]),
    ("He helps me . I enjoy reading .", ["He helps me", "I enjoy reading"]),
    ("XXXX ! ! !", ["XXXX"]),
    ("The price is 1.25 .", ["The price is 1.25"]),
    ("Did he come ? Yes he did .", ["Did he come", "Yes he did"]),
])
def test_coca_split_sentence_simple(sentence_raw, expected):
    loader = COCATxtFileDocumentLoader(simple_sentence_splitting=True)
    result = loader.split_sentence_simple(sentence_raw)
    assert result == expected


def test_coca_load_document_with_simple_sentence_splitting(tmp_path):
    doc_content = (
        "@@text_id_001 <p> He helps me . I enjoy reading .\n"
        "@@text_id_002 <p> XXXX ! ! !\n"
        "@@text_id_003 <p> The price is 1.25 .\n"
        "@@text_id_004 <p> @ @ @ @ @ @ @ @ @ @ stopped to drink coffee"
    )

    doc_file = tmp_path / "coca_sample.txt"
    doc_file.write_text(doc_content)

    loader = COCATxtFileDocumentLoader(concat_sentences=False, simple_sentence_splitting=True)
    result = loader.load_document(doc_file)

    expected = [
        "He helps me.",
        "I enjoy reading.",
        "XXXX.",
        "The price is 1.25.",
        "X stopped to drink coffee.",
    ]

    assert result == expected


def test_coca_load_document_without_concat(tmp_path):
    doc_content = """@@text_id_001 <p> He helps me solve this problem.
@@text_id_002 <h> I enjoy    reading books.
@@text_id_003 <p> @ @ @ @ @ @ @ @ @ @ stopped to drink coffee
@@text_id_004 <p> I had to study math"""

    doc_file = tmp_path / "coca_sample.txt"
    doc_file.write_text(doc_content)

    loader = COCATxtFileDocumentLoader(concat_sentences=False)
    result = loader.load_document(doc_file)

    expected = [
        "He helps me solve this problem.",
        "I enjoy reading books.",
        "X stopped to drink coffee.",
        "I had to study math.",
    ]

    assert result == expected


def test_txt_loader_falls_back_to_class_default_on_missing_concat_sentences(tmp_path):
    doc_content = "He helps me solve this problem.\nI enjoy reading books.\n"
    doc_file = tmp_path / "sample.txt"
    doc_file.write_text(doc_content)

    loader = TxtFileDocumentLoader(max_length=1000000)
    # Simulate marimo hot-reload: instance was created before __concat_sentences was added to __init__
    del loader._TxtFileDocumentLoader__concat_sentences

    # Class-level default (True) should be used; load_document must not raise AttributeError
    result = loader.load_document(doc_file)
    assert result == ["He helps me solve this problem. I enjoy reading books. "]


def test_coca_loader_falls_back_to_class_defaults_on_missing_attributes(tmp_path):
    doc_content = (
        "@@text_id_001 <p> He helps me solve this problem.\n"
        "@@text_id_002 <p> I enjoy reading books.\n"
    )
    doc_file = tmp_path / "coca_sample.txt"
    doc_file.write_text(doc_content)

    loader = COCATxtFileDocumentLoader(max_length=1000000)
    # Simulate marimo hot-reload: instance was created before these attributes were added to __init__
    del loader._COCATxtFileDocumentLoader__concat_sentences
    del loader._COCATxtFileDocumentLoader__simple_sentence_splitting

    # Class-level defaults (concat=True, simple_splitting=False) should be used without AttributeError
    result = loader.load_document(doc_file)
    assert result == ["He helps me solve this problem. I enjoy reading books. "]

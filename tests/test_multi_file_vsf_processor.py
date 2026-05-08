from abc import ABCMeta
from unittest.mock import MagicMock

import pandas as pd
import pytest

from vsf_freq_counter.pipeline import DeltaPCalculator
from vsf_freq_counter.pipeline.multi_file_vsf_processor import (
    BasicMultiFileVSFProcessor,
    BatchProcessingMultiFileVSFProcessor,
    MultiFileVSFProcessor,
)

# ---------------------------------------------------------------------------
# Task 5.1: 抽象クラスの構造検証テスト
# ---------------------------------------------------------------------------


def test_multi_file_vsf_processor_uses_abcmeta():
    """MultiFileVSFProcessor が ABCMeta を metaclass として使用していることを確認する"""
    assert isinstance(MultiFileVSFProcessor, ABCMeta)


def test_multi_file_vsf_processor_cannot_be_instantiated_directly():
    """MultiFileVSFProcessor を直接インスタンス化すると TypeError が発生することを確認する"""
    with pytest.raises(TypeError):
        MultiFileVSFProcessor()  # type: ignore[abstract]


def test_multi_file_vsf_processor_abstract_properties():
    """MultiFileVSFProcessor の依存プロパティが @abstractmethod として宣言されていることを確認する"""
    abstract_methods = MultiFileVSFProcessor.__abstractmethods__
    assert "document_loader" in abstract_methods
    assert "vsf_constructor" in abstract_methods
    assert "token_table_builder" in abstract_methods
    assert "freq_table_maker" in abstract_methods
    assert "freq_table_summarizer" in abstract_methods
    assert "association_calculator" in abstract_methods
    assert "process_folder" in abstract_methods
    assert "process_files" in abstract_methods


# ---------------------------------------------------------------------------
# ヘルパー: BasicMultiFileVSFProcessor のモック依存を構築する
# ---------------------------------------------------------------------------


def _make_token_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "verb": ["eat"],
            "construction": ["nsubj-v-obj"],
            "tokens": ["['I', 'eat', 'rice']"],
            "token_ids": ["[0, 1, 2]"],
            "sentence": ["I eat rice."],
            "sentence_tokens": ["['I', 'eat', 'rice']"],
            "sentence_token_ids": ["[0, 1, 2]"],
        }
    )


def _make_freq_df() -> pd.DataFrame:
    data = {"verb": ["eat"], "construction": ["nsubj-v-obj"]}
    return pd.DataFrame(data)


def _make_summarized_freq_df() -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "verb_frequency": [1],
            "construction_frequency": [1],
            "verb_construction_frequency": [1],
            "normalized_verb_frequency": [1.0],
            "normalized_construction_frequency": [1.0],
            "normalized_verb_construction_frequency": [1.0],
        },
        index=pd.MultiIndex.from_tuples(
            [("eat", "nsubj-v-obj", "eat_nsubj-v-obj")],
            names=["verb", "construction", "verb_construction"],
        ),
    )
    return df


def _build_processor(
    token_df: pd.DataFrame | None = None,
    freq_df: pd.DataFrame | None = None,
    *,
    empty_vsf: bool = False,
):
    """モック依存を持つ BasicMultiFileVSFProcessor を組み立てるヘルパー。

    empty_vsf=True: vsf_constructor が空リストを返す「動詞未検出」シナリオを構成する。
    """
    if token_df is None:
        token_df = _make_token_df()
    if freq_df is None:
        freq_df = _make_freq_df()

    document_loader = MagicMock()
    document_loader.load_document.return_value = ["I eat rice."]

    vsf_constructor = MagicMock()
    if empty_vsf:
        vsf_constructor.construct.return_value = ([], [])
    else:
        vsf_result_list = [("nsubj-v-obj", [MagicMock()])]
        vsf_constructor.construct.return_value = (["eat"], vsf_result_list)

    token_table_builder = MagicMock()
    if empty_vsf:
        token_table_builder.build_verb_construction_token_table.return_value = pd.DataFrame()
    else:
        token_table_builder.build_verb_construction_token_table.return_value = token_df

    freq_table_maker = MagicMock()
    if empty_vsf:
        freq_table_maker.make_vsf_frequency_table.return_value = pd.DataFrame()
    else:
        freq_table_maker.make_vsf_frequency_table.return_value = freq_df

    freq_table_summarizer = MagicMock()
    summarized_freq_df = _make_summarized_freq_df()
    freq_table_summarizer.summarize_vsf_frequency_table.return_value = summarized_freq_df

    association_calculator = MagicMock()
    association_calculator.calculate.return_value = summarized_freq_df

    processor = BasicMultiFileVSFProcessor(
        document_loader=document_loader,
        vsf_constructor=vsf_constructor,
        token_table_builder=token_table_builder,
        freq_table_maker=freq_table_maker,
        freq_table_summarizer=freq_table_summarizer,
        association_calculator=association_calculator,
    )
    return processor


# ---------------------------------------------------------------------------
# Task 5.2: 正常系テスト（複数ファイル処理）
# ---------------------------------------------------------------------------


def test_process_folder_returns_tuple_of_dataframes(tmp_path):
    """2件の .txt ファイルを処理し、返り値が tuple[pd.DataFrame, pd.DataFrame] であることを確認する"""
    (tmp_path / "file1.txt").write_text("I eat rice.")
    (tmp_path / "file2.txt").write_text("She drinks water.")

    processor = _build_processor()
    result = processor.process_folder(tmp_path)

    assert isinstance(result, tuple)
    assert len(result) == 2
    token_table, freq_table = result
    assert isinstance(token_table, pd.DataFrame)
    assert isinstance(freq_table, pd.DataFrame)


def test_process_folder_token_table_columns(tmp_path):
    """token_table が設計どおりの columns を持つことを確認する"""
    (tmp_path / "file1.txt").write_text("I eat rice.")

    processor = _build_processor()
    token_table, _ = processor.process_folder(tmp_path)

    expected_columns = [
        "verb",
        "construction",
        "tokens",
        "token_ids",
        "sentence",
        "sentence_tokens",
        "sentence_token_ids",
        "txt_file",
    ]
    assert list(token_table.columns) == expected_columns


def test_process_folder_token_table_has_txt_file_column_with_filename(tmp_path):
    """token_table の txt_file 列に処理したファイル名が含まれることを確認する"""
    (tmp_path / "file1.txt").write_text("I eat rice.")

    processor = _build_processor()
    token_table, _ = processor.process_folder(tmp_path)

    assert "txt_file" in token_table.columns
    assert (token_table["txt_file"] == "file1.txt").all()


def test_process_folder_freq_table_index_names(tmp_path):
    """freq_table の MultiIndex が設計どおりの names を持つことを確認する"""
    (tmp_path / "file1.txt").write_text("I eat rice.")

    processor = _build_processor()
    _, freq_table = processor.process_folder(tmp_path)

    assert list(freq_table.index.names) == ["verb", "construction", "verb_construction"]


def test_process_folder_accepts_str_path(tmp_path):
    """str 型の folder_path を渡しても正常に処理されることを確認する"""
    (tmp_path / "file1.txt").write_text("I eat rice.")

    processor = _build_processor()
    result = processor.process_folder(str(tmp_path))

    assert isinstance(result, tuple)


# ---------------------------------------------------------------------------
# Task 2.2: association_calculator.calculate が summarize の後に呼ばれることの検証
# ---------------------------------------------------------------------------


def _build_processor_with_mocks(token_df: pd.DataFrame | None = None):
    """association_calculator モックも返すヘルパー"""
    if token_df is None:
        token_df = _make_token_df()

    document_loader = MagicMock()
    document_loader.load_document.return_value = ["I eat rice."]

    vsf_constructor = MagicMock()
    vsf_constructor.construct.return_value = (["eat"], [("nsubj-v-obj", [MagicMock()])])

    token_table_builder = MagicMock()
    token_table_builder.build_verb_construction_token_table.return_value = token_df

    freq_table_maker = MagicMock()
    freq_table_maker.make_vsf_frequency_table.return_value = _make_freq_df()

    summarized_freq_df = _make_summarized_freq_df()
    freq_table_summarizer = MagicMock()
    freq_table_summarizer.summarize_vsf_frequency_table.return_value = summarized_freq_df

    delta_p_df = summarized_freq_df.copy()
    delta_p_df["delta_p"] = 0.5
    association_calculator = MagicMock()
    association_calculator.calculate.return_value = delta_p_df

    processor = BasicMultiFileVSFProcessor(
        document_loader=document_loader,
        vsf_constructor=vsf_constructor,
        token_table_builder=token_table_builder,
        freq_table_maker=freq_table_maker,
        freq_table_summarizer=freq_table_summarizer,
        association_calculator=association_calculator,
    )
    return processor, freq_table_summarizer, association_calculator, summarized_freq_df, delta_p_df


def test_process_folder_calls_calculate_after_summarize(tmp_path):
    """summarize_vsf_frequency_table の後に association_calculator.calculate が呼ばれる順序を確認する"""
    (tmp_path / "file1.txt").write_text("I eat rice.")

    processor, freq_table_summarizer, association_calculator, summarized_freq_df, _ = _build_processor_with_mocks()

    parent = MagicMock()
    parent.attach_mock(freq_table_summarizer, "summarizer")
    parent.attach_mock(association_calculator, "calculator")

    processor.process_folder(tmp_path)

    call_names = [str(c) for c in parent.mock_calls]
    summarize_idx = next(i for i, c in enumerate(call_names) if "summarize_vsf_frequency_table" in c)
    calculate_idx = next(i for i, c in enumerate(call_names) if ".calculate(" in c)
    assert summarize_idx < calculate_idx

    freq_table_summarizer.summarize_vsf_frequency_table.assert_called_once()
    association_calculator.calculate.assert_called_once_with(summarized_freq_df)


def test_process_folder_returns_calculate_result_as_freq_table(tmp_path):
    """process_folder の返り値 freq_table が association_calculator.calculate の結果であることを確認する"""
    (tmp_path / "file1.txt").write_text("I eat rice.")

    processor, _, _, _, delta_p_df = _build_processor_with_mocks()
    _, freq_table = processor.process_folder(tmp_path)

    assert "delta_p" in freq_table.columns
    pd.testing.assert_frame_equal(freq_table, delta_p_df)


def test_process_files_calls_calculate_after_summarize(tmp_path):
    """process_files でも summarize_vsf_frequency_table → calculate の順で呼ばれることを確認する"""
    f1 = tmp_path / "file1.txt"
    f1.write_text("I eat rice.")

    processor, freq_table_summarizer, association_calculator, summarized_freq_df, _ = _build_processor_with_mocks()

    parent = MagicMock()
    parent.attach_mock(freq_table_summarizer, "summarizer")
    parent.attach_mock(association_calculator, "calculator")

    processor.process_files([f1])

    call_names = [str(c) for c in parent.mock_calls]
    summarize_idx = next(i for i, c in enumerate(call_names) if "summarize_vsf_frequency_table" in c)
    calculate_idx = next(i for i, c in enumerate(call_names) if ".calculate(" in c)
    assert summarize_idx < calculate_idx

    freq_table_summarizer.summarize_vsf_frequency_table.assert_called_once()
    association_calculator.calculate.assert_called_once_with(summarized_freq_df)


# ---------------------------------------------------------------------------
# Task 5.3: エラー系テスト
# ---------------------------------------------------------------------------


def test_process_folder_raises_file_not_found_for_nonexistent_path(tmp_path):
    """存在しないパスを渡した場合に FileNotFoundError が発生することを確認する"""
    processor = _build_processor()
    with pytest.raises(FileNotFoundError):
        processor.process_folder(tmp_path / "nonexistent")


def test_process_folder_raises_file_not_found_for_empty_folder(tmp_path):
    """.txt ファイルを含まないフォルダを渡した場合に FileNotFoundError が発生することを確認する"""
    processor = _build_processor()
    with pytest.raises(FileNotFoundError):
        processor.process_folder(tmp_path)


def test_process_folder_raises_not_a_directory_for_file_path(tmp_path):
    """ファイルパスを渡した場合に NotADirectoryError が発生することを確認する"""
    txt_file = tmp_path / "file.txt"
    txt_file.write_text("I eat rice.")

    processor = _build_processor()
    with pytest.raises(NotADirectoryError):
        processor.process_folder(txt_file)


def test_process_folder_raises_value_error_when_no_verbs_detected(tmp_path):
    """すべてのモックが空の動詞リストを返す場合に ValueError が発生することを確認する"""
    (tmp_path / "file1.txt").write_text("I eat rice.")

    processor = _build_processor(empty_vsf=True)

    with pytest.raises(ValueError):
        processor.process_folder(tmp_path)


# ---------------------------------------------------------------------------
# Task 5.4: 進捗コールバックテスト
# ---------------------------------------------------------------------------


def test_process_folder_callback_called_correct_number_of_times(tmp_path):
    """2件の .txt ファイルを処理したときにコールバックがちょうど2回呼ばれることを確認する"""
    (tmp_path / "file1.txt").write_text("I eat rice.")
    (tmp_path / "file2.txt").write_text("She drinks water.")

    processor = _build_processor()
    callback = MagicMock()
    processor.process_folder(tmp_path, progress_callback=callback)

    assert callback.call_count == 2


def test_process_folder_callback_called_with_correct_args(tmp_path):
    """コールバックの引数が (1, 2, filename) と (2, 2, filename) の形式であることを確認する"""
    file1 = tmp_path / "aaa.txt"
    file2 = tmp_path / "bbb.txt"
    file1.write_text("I eat rice.")
    file2.write_text("She drinks water.")

    processor = _build_processor()
    callback = MagicMock()
    processor.process_folder(tmp_path, progress_callback=callback)

    # ファイル名リストは glob の順序に依存するため、引数を集めて検証する
    calls = callback.call_args_list
    indices = [c.args[0] for c in calls]
    totals = [c.args[1] for c in calls]
    filenames = [c.args[2] for c in calls]

    assert sorted(indices) == [1, 2]
    assert all(t == 2 for t in totals)
    assert set(filenames) == {"aaa.txt", "bbb.txt"}


def test_process_folder_callback_none_does_not_raise(tmp_path):
    """progress_callback=None で実行しても正常終了することを確認する"""
    (tmp_path / "file1.txt").write_text("I eat rice.")

    processor = _build_processor()
    result = processor.process_folder(tmp_path, progress_callback=None)

    assert isinstance(result, tuple)


# ---------------------------------------------------------------------------
# process_files: 正常系テスト
# ---------------------------------------------------------------------------


def test_process_files_returns_tuple_of_dataframes(tmp_path):
    """2件の .txt ファイルパスリストを処理し、tuple[pd.DataFrame, pd.DataFrame] を返すことを確認する"""
    f1 = tmp_path / "file1.txt"
    f2 = tmp_path / "file2.txt"
    f1.write_text("I eat rice.")
    f2.write_text("She drinks water.")

    processor = _build_processor()
    result = processor.process_files([f1, f2])

    assert isinstance(result, tuple)
    assert len(result) == 2
    token_table, freq_table = result
    assert isinstance(token_table, pd.DataFrame)
    assert isinstance(freq_table, pd.DataFrame)


def test_process_files_token_table_columns(tmp_path):
    """token_table が設計どおりの columns を持つことを確認する"""
    f1 = tmp_path / "file1.txt"
    f1.write_text("I eat rice.")

    processor = _build_processor()
    token_table, _ = processor.process_files([f1])

    expected_columns = [
        "verb", "construction", "tokens", "token_ids",
        "sentence", "sentence_tokens", "sentence_token_ids", "txt_file",
    ]
    assert list(token_table.columns) == expected_columns


def test_process_files_token_table_has_txt_file_column_with_filename(tmp_path):
    """token_table の txt_file 列に処理したファイル名が含まれることを確認する"""
    f1 = tmp_path / "file1.txt"
    f1.write_text("I eat rice.")

    processor = _build_processor()
    token_table, _ = processor.process_files([f1])

    assert "txt_file" in token_table.columns
    assert (token_table["txt_file"] == "file1.txt").all()


def test_process_files_freq_table_index_names(tmp_path):
    """freq_table の MultiIndex が設計どおりの names を持つことを確認する"""
    f1 = tmp_path / "file1.txt"
    f1.write_text("I eat rice.")

    processor = _build_processor()
    _, freq_table = processor.process_files([f1])

    assert list(freq_table.index.names) == ["verb", "construction", "verb_construction"]


def test_process_files_accepts_str_paths(tmp_path):
    """str 型のパスを含むリストを渡しても正常に処理されることを確認する"""
    f1 = tmp_path / "file1.txt"
    f1.write_text("I eat rice.")

    processor = _build_processor()
    result = processor.process_files([str(f1)])

    assert isinstance(result, tuple)


# ---------------------------------------------------------------------------
# process_files: エラー系テスト
# ---------------------------------------------------------------------------


def test_process_files_raises_value_error_for_empty_list():
    """空リストを渡した場合に ValueError が発生することを確認する"""
    processor = _build_processor()
    with pytest.raises(ValueError):
        processor.process_files([])


def test_process_files_raises_file_not_found_for_nonexistent_file(tmp_path):
    """存在しないファイルパスを渡した場合に FileNotFoundError が発生することを確認する"""
    processor = _build_processor()
    with pytest.raises(FileNotFoundError):
        processor.process_files([tmp_path / "nonexistent.txt"])


def test_process_files_raises_is_a_directory_error_for_directory_path(tmp_path):
    """ディレクトリパスを渡した場合に IsADirectoryError が発生することを確認する"""
    processor = _build_processor()
    with pytest.raises(IsADirectoryError):
        processor.process_files([tmp_path])


def test_process_files_raises_value_error_for_non_txt_file(tmp_path):
    """.txt 以外の拡張子のファイルを渡した場合に ValueError が発生することを確認する"""
    log_file = tmp_path / "file.log"
    log_file.write_text("I eat rice.")

    processor = _build_processor()
    with pytest.raises(ValueError):
        processor.process_files([log_file])


def test_process_files_raises_value_error_when_no_verbs_detected(tmp_path):
    """すべてのモックが空の動詞リストを返す場合に ValueError が発生することを確認する"""
    f1 = tmp_path / "file1.txt"
    f1.write_text("I eat rice.")

    processor = _build_processor(empty_vsf=True)

    with pytest.raises(ValueError):
        processor.process_files([f1])


# ---------------------------------------------------------------------------
# process_files: 進捗コールバックテスト
# ---------------------------------------------------------------------------


def test_process_files_callback_called_correct_number_of_times(tmp_path):
    """2件のファイルを処理したときにコールバックがちょうど2回呼ばれることを確認する"""
    f1 = tmp_path / "file1.txt"
    f2 = tmp_path / "file2.txt"
    f1.write_text("I eat rice.")
    f2.write_text("She drinks water.")

    processor = _build_processor()
    callback = MagicMock()
    processor.process_files([f1, f2], progress_callback=callback)

    assert callback.call_count == 2


def test_process_files_callback_called_with_correct_args(tmp_path):
    """コールバックの引数が (1, 2, filename) と (2, 2, filename) の形式であることを確認する"""
    f1 = tmp_path / "aaa.txt"
    f2 = tmp_path / "bbb.txt"
    f1.write_text("I eat rice.")
    f2.write_text("She drinks water.")

    processor = _build_processor()
    callback = MagicMock()
    processor.process_files([f1, f2], progress_callback=callback)

    calls = callback.call_args_list
    indices = [c.args[0] for c in calls]
    totals = [c.args[1] for c in calls]
    filenames = [c.args[2] for c in calls]

    assert indices == [1, 2]
    assert all(t == 2 for t in totals)
    assert filenames == ["aaa.txt", "bbb.txt"]


def test_process_files_callback_none_does_not_raise(tmp_path):
    """progress_callback=None で実行しても正常終了することを確認する"""
    f1 = tmp_path / "file1.txt"
    f1.write_text("I eat rice.")

    processor = _build_processor()
    result = processor.process_files([f1], progress_callback=None)

    assert isinstance(result, tuple)


# ---------------------------------------------------------------------------
# タスク 5.2: end-to-end 統合テスト（実 DeltaPCalculator を注入）
# ---------------------------------------------------------------------------


def _make_two_verb_summarized_freq_df() -> pd.DataFrame:
    """2動詞を含む summarized freq_df（DeltaPCalculator の実動作検証用）

    N=4, eat: delta_p=1.0, run: delta_p=0.5
    """
    return pd.DataFrame(
        {
            "verb_frequency": [3, 2],
            "construction_frequency": [3, 1],
            "verb_construction_frequency": [3, 1],
            "normalized_verb_frequency": [3.0, 2.0],
            "normalized_construction_frequency": [3.0, 1.0],
            "normalized_verb_construction_frequency": [3.0, 1.0],
        },
        index=pd.MultiIndex.from_tuples(
            [
                ("eat", "nsubj-v-obj", "eat_nsubj-v-obj"),
                ("run", "bare-v", "run_bare-v"),
            ],
            names=["verb", "construction", "verb_construction"],
        ),
    )


def _build_processor_with_real_delta_p(summarized_freq_df: pd.DataFrame) -> BasicMultiFileVSFProcessor:
    """実 DeltaPCalculator を注入した BasicMultiFileVSFProcessor を組み立てるヘルパー"""
    document_loader = MagicMock()
    document_loader.load_document.return_value = ["I eat rice."]
    vsf_constructor = MagicMock()
    vsf_constructor.construct.return_value = (["eat"], [("nsubj-v-obj", [MagicMock()])])
    token_table_builder = MagicMock()
    token_table_builder.build_verb_construction_token_table.return_value = _make_token_df()
    freq_table_maker = MagicMock()
    freq_table_maker.make_vsf_frequency_table.return_value = _make_freq_df()
    freq_table_summarizer = MagicMock()
    freq_table_summarizer.summarize_vsf_frequency_table.return_value = summarized_freq_df

    return BasicMultiFileVSFProcessor(
        document_loader=document_loader,
        vsf_constructor=vsf_constructor,
        token_table_builder=token_table_builder,
        freq_table_maker=freq_table_maker,
        freq_table_summarizer=freq_table_summarizer,
        association_calculator=DeltaPCalculator(),
    )


def test_process_folder_with_real_delta_p_calculator_adds_delta_p_column(tmp_path):
    """実 DeltaPCalculator を注入した場合、返り値の freq_table に delta_p 列が存在することを確認する"""
    (tmp_path / "file1.txt").write_text("I eat rice.")

    processor = _build_processor_with_real_delta_p(_make_two_verb_summarized_freq_df())
    _, freq_table = processor.process_folder(tmp_path)

    assert "delta_p" in freq_table.columns


def test_process_folder_with_real_delta_p_calculator_computes_correct_values(tmp_path):
    """実 DeltaPCalculator を注入した場合、delta_p が ΔP(c|v)=P(c|v)−P(c|¬v) で計算されることを確認する"""
    (tmp_path / "file1.txt").write_text("I eat rice.")

    processor = _build_processor_with_real_delta_p(_make_two_verb_summarized_freq_df())
    _, freq_table = processor.process_folder(tmp_path)

    # N=4; eat: P(c|v)=1.0, P(c|¬v)=0.0 → delta_p=1.0
    assert freq_table.loc[("eat", "nsubj-v-obj", "eat_nsubj-v-obj"), "delta_p"] == pytest.approx(1.0)
    # N=4; run: P(c|v)=0.5, P(c|¬v)=0.0 → delta_p=0.5
    assert freq_table.loc[("run", "bare-v", "run_bare-v"), "delta_p"] == pytest.approx(0.5)


def test_process_files_with_real_delta_p_calculator_adds_delta_p_column(tmp_path):
    """process_files でも実 DeltaPCalculator が delta_p 列を付与することを確認する"""
    f1 = tmp_path / "file1.txt"
    f1.write_text("I eat rice.")

    processor = _build_processor_with_real_delta_p(_make_two_verb_summarized_freq_df())
    _, freq_table = processor.process_files([f1])

    assert "delta_p" in freq_table.columns


# ---------------------------------------------------------------------------
# BatchProcessingMultiFileVSFProcessor ヘルパー
# ---------------------------------------------------------------------------


def _build_batch_processor(
    token_df: pd.DataFrame | None = None,
    freq_df: pd.DataFrame | None = None,
    *,
    empty_vsf: bool = False,
):
    """モック依存を持つ BatchProcessingMultiFileVSFProcessor を組み立てるヘルパー。

    empty_vsf=True: vsf_constructor が空リストを返す「動詞未検出」シナリオを構成する。
    """
    if token_df is None:
        token_df = _make_token_df()
    if freq_df is None:
        freq_df = _make_freq_df()

    document_loader = MagicMock()
    document_loader.load_document.return_value = ["I eat rice."]

    vsf_constructor = MagicMock()
    if empty_vsf:
        vsf_constructor.construct_batch.return_value = [([], [])]
    else:
        vsf_result_list = [("nsubj-v-obj", [MagicMock()])]
        vsf_constructor.construct_batch.return_value = [(["eat"], vsf_result_list)]

    token_table_builder = MagicMock()
    if empty_vsf:
        token_table_builder.build_verb_construction_token_table.return_value = pd.DataFrame()
    else:
        token_table_builder.build_verb_construction_token_table.return_value = token_df

    freq_table_maker = MagicMock()
    if empty_vsf:
        freq_table_maker.make_vsf_frequency_table.return_value = pd.DataFrame()
    else:
        freq_table_maker.make_vsf_frequency_table.return_value = freq_df

    freq_table_summarizer = MagicMock()
    summarized_freq_df = _make_summarized_freq_df()
    freq_table_summarizer.summarize_vsf_frequency_table.return_value = summarized_freq_df

    association_calculator = MagicMock()
    association_calculator.calculate.return_value = summarized_freq_df

    return BatchProcessingMultiFileVSFProcessor(
        document_loader=document_loader,
        vsf_constructor=vsf_constructor,
        token_table_builder=token_table_builder,
        freq_table_maker=freq_table_maker,
        freq_table_summarizer=freq_table_summarizer,
        association_calculator=association_calculator,
    )


def _build_batch_processor_with_mocks(token_df: pd.DataFrame | None = None):
    """association_calculator モックも返すヘルパー"""
    if token_df is None:
        token_df = _make_token_df()

    document_loader = MagicMock()
    document_loader.load_document.return_value = ["I eat rice."]

    vsf_constructor = MagicMock()
    vsf_constructor.construct_batch.return_value = [(["eat"], [("nsubj-v-obj", [MagicMock()])])]

    token_table_builder = MagicMock()
    token_table_builder.build_verb_construction_token_table.return_value = token_df

    freq_table_maker = MagicMock()
    freq_table_maker.make_vsf_frequency_table.return_value = _make_freq_df()

    summarized_freq_df = _make_summarized_freq_df()
    freq_table_summarizer = MagicMock()
    freq_table_summarizer.summarize_vsf_frequency_table.return_value = summarized_freq_df

    delta_p_df = summarized_freq_df.copy()
    delta_p_df["delta_p"] = 0.5
    association_calculator = MagicMock()
    association_calculator.calculate.return_value = delta_p_df

    processor = BatchProcessingMultiFileVSFProcessor(
        document_loader=document_loader,
        vsf_constructor=vsf_constructor,
        token_table_builder=token_table_builder,
        freq_table_maker=freq_table_maker,
        freq_table_summarizer=freq_table_summarizer,
        association_calculator=association_calculator,
    )
    return processor, freq_table_summarizer, association_calculator, summarized_freq_df, delta_p_df


def _build_batch_processor_with_real_delta_p(
    summarized_freq_df: pd.DataFrame,
) -> BatchProcessingMultiFileVSFProcessor:
    """実 DeltaPCalculator を注入した BatchProcessingMultiFileVSFProcessor を組み立てるヘルパー"""
    document_loader = MagicMock()
    document_loader.load_document.return_value = ["I eat rice."]
    vsf_constructor = MagicMock()
    vsf_constructor.construct_batch.return_value = [(["eat"], [("nsubj-v-obj", [MagicMock()])])]
    token_table_builder = MagicMock()
    token_table_builder.build_verb_construction_token_table.return_value = _make_token_df()
    freq_table_maker = MagicMock()
    freq_table_maker.make_vsf_frequency_table.return_value = _make_freq_df()
    freq_table_summarizer = MagicMock()
    freq_table_summarizer.summarize_vsf_frequency_table.return_value = summarized_freq_df

    return BatchProcessingMultiFileVSFProcessor(
        document_loader=document_loader,
        vsf_constructor=vsf_constructor,
        token_table_builder=token_table_builder,
        freq_table_maker=freq_table_maker,
        freq_table_summarizer=freq_table_summarizer,
        association_calculator=DeltaPCalculator(),
    )


# ---------------------------------------------------------------------------
# BatchProcessingMultiFileVSFProcessor: バッチ固有の振る舞い検証
# ---------------------------------------------------------------------------


def test_batch_process_folder_calls_construct_batch_once_per_file(tmp_path):
    """2件のファイルを処理したとき construct_batch がちょうど 2 回呼ばれることを確認する"""
    (tmp_path / "file1.txt").write_text("I eat rice.")
    (tmp_path / "file2.txt").write_text("She drinks water.")

    vsf_constructor = MagicMock()
    vsf_constructor.construct_batch.return_value = [(["eat"], [("nsubj-v-obj", [MagicMock()])])]

    document_loader = MagicMock()
    document_loader.load_document.return_value = ["I eat rice."]

    token_table_builder = MagicMock()
    token_table_builder.build_verb_construction_token_table.return_value = _make_token_df()

    freq_table_maker = MagicMock()
    freq_table_maker.make_vsf_frequency_table.return_value = _make_freq_df()

    summarized_freq_df = _make_summarized_freq_df()
    freq_table_summarizer = MagicMock()
    freq_table_summarizer.summarize_vsf_frequency_table.return_value = summarized_freq_df

    association_calculator = MagicMock()
    association_calculator.calculate.return_value = summarized_freq_df

    processor = BatchProcessingMultiFileVSFProcessor(
        document_loader=document_loader,
        vsf_constructor=vsf_constructor,
        token_table_builder=token_table_builder,
        freq_table_maker=freq_table_maker,
        freq_table_summarizer=freq_table_summarizer,
        association_calculator=association_calculator,
    )
    processor.process_folder(tmp_path)

    assert vsf_constructor.construct_batch.call_count == 2


def test_batch_process_folder_construct_batch_receives_doc_list_from_loader(tmp_path):
    """construct_batch が load_document の返り値をそのまま受け取ることを確認する"""
    (tmp_path / "file1.txt").write_text("I eat rice.")

    doc_list = ["I eat rice.", "She drinks water."]

    document_loader = MagicMock()
    document_loader.load_document.return_value = doc_list

    vsf_constructor = MagicMock()
    vsf_constructor.construct_batch.return_value = [
        (["eat"], [("nsubj-v-obj", [MagicMock()])]),
        (["drink"], [("nsubj-v-obj", [MagicMock()])]),
    ]

    token_table_builder = MagicMock()
    token_table_builder.build_verb_construction_token_table.return_value = _make_token_df()

    freq_table_maker = MagicMock()
    freq_table_maker.make_vsf_frequency_table.return_value = _make_freq_df()

    summarized_freq_df = _make_summarized_freq_df()
    freq_table_summarizer = MagicMock()
    freq_table_summarizer.summarize_vsf_frequency_table.return_value = summarized_freq_df

    association_calculator = MagicMock()
    association_calculator.calculate.return_value = summarized_freq_df

    processor = BatchProcessingMultiFileVSFProcessor(
        document_loader=document_loader,
        vsf_constructor=vsf_constructor,
        token_table_builder=token_table_builder,
        freq_table_maker=freq_table_maker,
        freq_table_summarizer=freq_table_summarizer,
        association_calculator=association_calculator,
    )
    processor.process_folder(tmp_path)

    vsf_constructor.construct_batch.assert_called_once_with(doc_list)


def test_batch_process_folder_handles_multiple_docs_per_file(tmp_path):
    """1 ファイルが複数ドキュメントを返すとき、全ドキュメントが個別に処理されることを確認する"""
    (tmp_path / "file1.txt").write_text("I eat rice. She drinks water.")

    token_df1 = _make_token_df()
    token_df2 = _make_token_df()

    document_loader = MagicMock()
    document_loader.load_document.return_value = ["I eat rice.", "She drinks water."]

    vsf_constructor = MagicMock()
    vsf_constructor.construct_batch.return_value = [
        (["eat"], [("nsubj-v-obj", [MagicMock()])]),
        (["drink"], [("nsubj-v-obj", [MagicMock()])]),
    ]

    token_table_builder = MagicMock()
    token_table_builder.build_verb_construction_token_table.side_effect = [token_df1, token_df2]

    freq_table_maker = MagicMock()
    freq_table_maker.make_vsf_frequency_table.return_value = _make_freq_df()

    summarized_freq_df = _make_summarized_freq_df()
    freq_table_summarizer = MagicMock()
    freq_table_summarizer.summarize_vsf_frequency_table.return_value = summarized_freq_df

    association_calculator = MagicMock()
    association_calculator.calculate.return_value = summarized_freq_df

    processor = BatchProcessingMultiFileVSFProcessor(
        document_loader=document_loader,
        vsf_constructor=vsf_constructor,
        token_table_builder=token_table_builder,
        freq_table_maker=freq_table_maker,
        freq_table_summarizer=freq_table_summarizer,
        association_calculator=association_calculator,
    )
    token_table, _ = processor.process_folder(tmp_path)

    assert token_table_builder.build_verb_construction_token_table.call_count == 2
    assert len(token_table) == 2


# ---------------------------------------------------------------------------
# BatchProcessingMultiFileVSFProcessor: 正常系テスト（process_folder）
# ---------------------------------------------------------------------------


def test_batch_process_folder_returns_tuple_of_dataframes(tmp_path):
    """2件の .txt ファイルを処理し、返り値が tuple[pd.DataFrame, pd.DataFrame] であることを確認する"""
    (tmp_path / "file1.txt").write_text("I eat rice.")
    (tmp_path / "file2.txt").write_text("She drinks water.")

    processor = _build_batch_processor()
    result = processor.process_folder(tmp_path)

    assert isinstance(result, tuple)
    assert len(result) == 2
    token_table, freq_table = result
    assert isinstance(token_table, pd.DataFrame)
    assert isinstance(freq_table, pd.DataFrame)


def test_batch_process_folder_token_table_columns(tmp_path):
    """token_table が設計どおりの columns を持つことを確認する"""
    (tmp_path / "file1.txt").write_text("I eat rice.")

    processor = _build_batch_processor()
    token_table, _ = processor.process_folder(tmp_path)

    expected_columns = [
        "verb", "construction", "tokens", "token_ids",
        "sentence", "sentence_tokens", "sentence_token_ids", "txt_file",
    ]
    assert list(token_table.columns) == expected_columns


def test_batch_process_folder_token_table_has_txt_file_column_with_filename(tmp_path):
    """token_table の txt_file 列に処理したファイル名が含まれることを確認する"""
    (tmp_path / "file1.txt").write_text("I eat rice.")

    processor = _build_batch_processor()
    token_table, _ = processor.process_folder(tmp_path)

    assert "txt_file" in token_table.columns
    assert (token_table["txt_file"] == "file1.txt").all()


def test_batch_process_folder_freq_table_index_names(tmp_path):
    """freq_table の MultiIndex が設計どおりの names を持つことを確認する"""
    (tmp_path / "file1.txt").write_text("I eat rice.")

    processor = _build_batch_processor()
    _, freq_table = processor.process_folder(tmp_path)

    assert list(freq_table.index.names) == ["verb", "construction", "verb_construction"]


def test_batch_process_folder_accepts_str_path(tmp_path):
    """str 型の folder_path を渡しても正常に処理されることを確認する"""
    (tmp_path / "file1.txt").write_text("I eat rice.")

    processor = _build_batch_processor()
    result = processor.process_folder(str(tmp_path))

    assert isinstance(result, tuple)


# ---------------------------------------------------------------------------
# BatchProcessingMultiFileVSFProcessor: association_calculator 呼び出し順序
# ---------------------------------------------------------------------------


def test_batch_process_folder_calls_calculate_after_summarize(tmp_path):
    """summarize_vsf_frequency_table の後に association_calculator.calculate が呼ばれる順序を確認する"""
    (tmp_path / "file1.txt").write_text("I eat rice.")

    processor, freq_table_summarizer, association_calculator, summarized_freq_df, _ = (
        _build_batch_processor_with_mocks()
    )

    parent = MagicMock()
    parent.attach_mock(freq_table_summarizer, "summarizer")
    parent.attach_mock(association_calculator, "calculator")

    processor.process_folder(tmp_path)

    call_names = [str(c) for c in parent.mock_calls]
    summarize_idx = next(i for i, c in enumerate(call_names) if "summarize_vsf_frequency_table" in c)
    calculate_idx = next(i for i, c in enumerate(call_names) if ".calculate(" in c)
    assert summarize_idx < calculate_idx

    freq_table_summarizer.summarize_vsf_frequency_table.assert_called_once()
    association_calculator.calculate.assert_called_once_with(summarized_freq_df)


def test_batch_process_folder_returns_calculate_result_as_freq_table(tmp_path):
    """process_folder の返り値 freq_table が association_calculator.calculate の結果であることを確認する"""
    (tmp_path / "file1.txt").write_text("I eat rice.")

    processor, _, _, _, delta_p_df = _build_batch_processor_with_mocks()
    _, freq_table = processor.process_folder(tmp_path)

    assert "delta_p" in freq_table.columns
    pd.testing.assert_frame_equal(freq_table, delta_p_df)


def test_batch_process_files_calls_calculate_after_summarize(tmp_path):
    """process_files でも summarize_vsf_frequency_table → calculate の順で呼ばれることを確認する"""
    f1 = tmp_path / "file1.txt"
    f1.write_text("I eat rice.")

    processor, freq_table_summarizer, association_calculator, summarized_freq_df, _ = (
        _build_batch_processor_with_mocks()
    )

    parent = MagicMock()
    parent.attach_mock(freq_table_summarizer, "summarizer")
    parent.attach_mock(association_calculator, "calculator")

    processor.process_files([f1])

    call_names = [str(c) for c in parent.mock_calls]
    summarize_idx = next(i for i, c in enumerate(call_names) if "summarize_vsf_frequency_table" in c)
    calculate_idx = next(i for i, c in enumerate(call_names) if ".calculate(" in c)
    assert summarize_idx < calculate_idx

    freq_table_summarizer.summarize_vsf_frequency_table.assert_called_once()
    association_calculator.calculate.assert_called_once_with(summarized_freq_df)


# ---------------------------------------------------------------------------
# BatchProcessingMultiFileVSFProcessor: エラー系テスト
# ---------------------------------------------------------------------------


def test_batch_process_folder_raises_file_not_found_for_nonexistent_path(tmp_path):
    """存在しないパスを渡した場合に FileNotFoundError が発生することを確認する"""
    processor = _build_batch_processor()
    with pytest.raises(FileNotFoundError):
        processor.process_folder(tmp_path / "nonexistent")


def test_batch_process_folder_raises_file_not_found_for_empty_folder(tmp_path):
    """.txt ファイルを含まないフォルダを渡した場合に FileNotFoundError が発生することを確認する"""
    processor = _build_batch_processor()
    with pytest.raises(FileNotFoundError):
        processor.process_folder(tmp_path)


def test_batch_process_folder_raises_not_a_directory_for_file_path(tmp_path):
    """ファイルパスを渡した場合に NotADirectoryError が発生することを確認する"""
    txt_file = tmp_path / "file.txt"
    txt_file.write_text("I eat rice.")

    processor = _build_batch_processor()
    with pytest.raises(NotADirectoryError):
        processor.process_folder(txt_file)


def test_batch_process_folder_raises_value_error_when_no_verbs_detected(tmp_path):
    """すべてのモックが空の動詞リストを返す場合に ValueError が発生することを確認する"""
    (tmp_path / "file1.txt").write_text("I eat rice.")

    processor = _build_batch_processor(empty_vsf=True)

    with pytest.raises(ValueError):
        processor.process_folder(tmp_path)


# ---------------------------------------------------------------------------
# BatchProcessingMultiFileVSFProcessor: 進捗コールバックテスト
# ---------------------------------------------------------------------------


def test_batch_process_folder_callback_called_correct_number_of_times(tmp_path):
    """2件の .txt ファイルを処理したときにコールバックがちょうど 2 回呼ばれることを確認する"""
    (tmp_path / "file1.txt").write_text("I eat rice.")
    (tmp_path / "file2.txt").write_text("She drinks water.")

    processor = _build_batch_processor()
    callback = MagicMock()
    processor.process_folder(tmp_path, progress_callback=callback)

    assert callback.call_count == 2


def test_batch_process_folder_callback_called_with_correct_args(tmp_path):
    """コールバックの引数が (1, 2, filename) と (2, 2, filename) の形式であることを確認する"""
    file1 = tmp_path / "aaa.txt"
    file2 = tmp_path / "bbb.txt"
    file1.write_text("I eat rice.")
    file2.write_text("She drinks water.")

    processor = _build_batch_processor()
    callback = MagicMock()
    processor.process_folder(tmp_path, progress_callback=callback)

    calls = callback.call_args_list
    indices = [c.args[0] for c in calls]
    totals = [c.args[1] for c in calls]
    filenames = [c.args[2] for c in calls]

    assert sorted(indices) == [1, 2]
    assert all(t == 2 for t in totals)
    assert set(filenames) == {"aaa.txt", "bbb.txt"}


def test_batch_process_folder_callback_none_does_not_raise(tmp_path):
    """progress_callback=None で実行しても正常終了することを確認する"""
    (tmp_path / "file1.txt").write_text("I eat rice.")

    processor = _build_batch_processor()
    result = processor.process_folder(tmp_path, progress_callback=None)

    assert isinstance(result, tuple)


# ---------------------------------------------------------------------------
# BatchProcessingMultiFileVSFProcessor: process_files 正常系テスト
# ---------------------------------------------------------------------------


def test_batch_process_files_returns_tuple_of_dataframes(tmp_path):
    """2件の .txt ファイルパスリストを処理し、tuple[pd.DataFrame, pd.DataFrame] を返すことを確認する"""
    f1 = tmp_path / "file1.txt"
    f2 = tmp_path / "file2.txt"
    f1.write_text("I eat rice.")
    f2.write_text("She drinks water.")

    processor = _build_batch_processor()
    result = processor.process_files([f1, f2])

    assert isinstance(result, tuple)
    assert len(result) == 2
    token_table, freq_table = result
    assert isinstance(token_table, pd.DataFrame)
    assert isinstance(freq_table, pd.DataFrame)


def test_batch_process_files_token_table_columns(tmp_path):
    """token_table が設計どおりの columns を持つことを確認する"""
    f1 = tmp_path / "file1.txt"
    f1.write_text("I eat rice.")

    processor = _build_batch_processor()
    token_table, _ = processor.process_files([f1])

    expected_columns = [
        "verb", "construction", "tokens", "token_ids",
        "sentence", "sentence_tokens", "sentence_token_ids", "txt_file",
    ]
    assert list(token_table.columns) == expected_columns


def test_batch_process_files_token_table_has_txt_file_column_with_filename(tmp_path):
    """token_table の txt_file 列に処理したファイル名が含まれることを確認する"""
    f1 = tmp_path / "file1.txt"
    f1.write_text("I eat rice.")

    processor = _build_batch_processor()
    token_table, _ = processor.process_files([f1])

    assert "txt_file" in token_table.columns
    assert (token_table["txt_file"] == "file1.txt").all()


def test_batch_process_files_freq_table_index_names(tmp_path):
    """freq_table の MultiIndex が設計どおりの names を持つことを確認する"""
    f1 = tmp_path / "file1.txt"
    f1.write_text("I eat rice.")

    processor = _build_batch_processor()
    _, freq_table = processor.process_files([f1])

    assert list(freq_table.index.names) == ["verb", "construction", "verb_construction"]


def test_batch_process_files_accepts_str_paths(tmp_path):
    """str 型のパスを含むリストを渡しても正常に処理されることを確認する"""
    f1 = tmp_path / "file1.txt"
    f1.write_text("I eat rice.")

    processor = _build_batch_processor()
    result = processor.process_files([str(f1)])

    assert isinstance(result, tuple)


# ---------------------------------------------------------------------------
# BatchProcessingMultiFileVSFProcessor: process_files エラー系テスト
# ---------------------------------------------------------------------------


def test_batch_process_files_raises_value_error_for_empty_list():
    """空リストを渡した場合に ValueError が発生することを確認する"""
    processor = _build_batch_processor()
    with pytest.raises(ValueError):
        processor.process_files([])


def test_batch_process_files_raises_file_not_found_for_nonexistent_file(tmp_path):
    """存在しないファイルパスを渡した場合に FileNotFoundError が発生することを確認する"""
    processor = _build_batch_processor()
    with pytest.raises(FileNotFoundError):
        processor.process_files([tmp_path / "nonexistent.txt"])


def test_batch_process_files_raises_is_a_directory_error_for_directory_path(tmp_path):
    """ディレクトリパスを渡した場合に IsADirectoryError が発生することを確認する"""
    processor = _build_batch_processor()
    with pytest.raises(IsADirectoryError):
        processor.process_files([tmp_path])


def test_batch_process_files_raises_value_error_for_non_txt_file(tmp_path):
    """.txt 以外の拡張子のファイルを渡した場合に ValueError が発生することを確認する"""
    log_file = tmp_path / "file.log"
    log_file.write_text("I eat rice.")

    processor = _build_batch_processor()
    with pytest.raises(ValueError):
        processor.process_files([log_file])


def test_batch_process_files_raises_value_error_when_no_verbs_detected(tmp_path):
    """すべてのモックが空の動詞リストを返す場合に ValueError が発生することを確認する"""
    f1 = tmp_path / "file1.txt"
    f1.write_text("I eat rice.")

    processor = _build_batch_processor(empty_vsf=True)

    with pytest.raises(ValueError):
        processor.process_files([f1])


# ---------------------------------------------------------------------------
# BatchProcessingMultiFileVSFProcessor: process_files 進捗コールバックテスト
# ---------------------------------------------------------------------------


def test_batch_process_files_callback_called_correct_number_of_times(tmp_path):
    """2件のファイルを処理したときにコールバックがちょうど 2 回呼ばれることを確認する"""
    f1 = tmp_path / "file1.txt"
    f2 = tmp_path / "file2.txt"
    f1.write_text("I eat rice.")
    f2.write_text("She drinks water.")

    processor = _build_batch_processor()
    callback = MagicMock()
    processor.process_files([f1, f2], progress_callback=callback)

    assert callback.call_count == 2


def test_batch_process_files_callback_called_with_correct_args(tmp_path):
    """コールバックの引数が (1, 2, filename) と (2, 2, filename) の形式であることを確認する"""
    f1 = tmp_path / "aaa.txt"
    f2 = tmp_path / "bbb.txt"
    f1.write_text("I eat rice.")
    f2.write_text("She drinks water.")

    processor = _build_batch_processor()
    callback = MagicMock()
    processor.process_files([f1, f2], progress_callback=callback)

    calls = callback.call_args_list
    indices = [c.args[0] for c in calls]
    totals = [c.args[1] for c in calls]
    filenames = [c.args[2] for c in calls]

    assert indices == [1, 2]
    assert all(t == 2 for t in totals)
    assert filenames == ["aaa.txt", "bbb.txt"]


def test_batch_process_files_callback_none_does_not_raise(tmp_path):
    """progress_callback=None で実行しても正常終了することを確認する"""
    f1 = tmp_path / "file1.txt"
    f1.write_text("I eat rice.")

    processor = _build_batch_processor()
    result = processor.process_files([f1], progress_callback=None)

    assert isinstance(result, tuple)


# ---------------------------------------------------------------------------
# BatchProcessingMultiFileVSFProcessor: 統合テスト（実 DeltaPCalculator を注入）
# ---------------------------------------------------------------------------


def test_batch_process_folder_with_real_delta_p_calculator_adds_delta_p_column(tmp_path):
    """実 DeltaPCalculator を注入した場合、返り値の freq_table に delta_p 列が存在することを確認する"""
    (tmp_path / "file1.txt").write_text("I eat rice.")

    processor = _build_batch_processor_with_real_delta_p(_make_two_verb_summarized_freq_df())
    _, freq_table = processor.process_folder(tmp_path)

    assert "delta_p" in freq_table.columns


def test_batch_process_folder_with_real_delta_p_calculator_computes_correct_values(tmp_path):
    """実 DeltaPCalculator を注入した場合、delta_p が ΔP(c|v)=P(c|v)−P(c|¬v) で計算されることを確認する"""
    (tmp_path / "file1.txt").write_text("I eat rice.")

    processor = _build_batch_processor_with_real_delta_p(_make_two_verb_summarized_freq_df())
    _, freq_table = processor.process_folder(tmp_path)

    assert freq_table.loc[("eat", "nsubj-v-obj", "eat_nsubj-v-obj"), "delta_p"] == pytest.approx(1.0)
    assert freq_table.loc[("run", "bare-v", "run_bare-v"), "delta_p"] == pytest.approx(0.5)


def test_batch_process_files_with_real_delta_p_calculator_adds_delta_p_column(tmp_path):
    """process_files でも実 DeltaPCalculator が delta_p 列を付与することを確認する"""
    f1 = tmp_path / "file1.txt"
    f1.write_text("I eat rice.")

    processor = _build_batch_processor_with_real_delta_p(_make_two_verb_summarized_freq_df())
    _, freq_table = processor.process_files([f1])

    assert "delta_p" in freq_table.columns

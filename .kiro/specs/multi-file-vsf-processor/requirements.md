# Requirements Document

## Introduction

VSF Freq Counter の GUI アプリ化（plan.md / issue #26）に向けて、複数の `.txt` ファイルをまとめて処理し、頻度テーブルとトークンテーブルを返す `MultiFileVSFProcessor` を実装する。本プロジェクトの他のパイプラインコンポーネントと同様に、ABCMeta を用いた抽象クラス（`MultiFileVSFProcessor`）と具体クラス（`BasicMultiFileVSFProcessor`）の2層構造で設計する。

## Requirements

### Requirement 1: 抽象クラス `MultiFileVSFProcessor` の定義

**Objective:** プロジェクトの設計方針として、パイプラインの各ステージは抽象基底クラスで定義されるため、`MultiFileVSFProcessor` 抽象クラスを提供し、将来的な拡張（異なる処理アルゴリズムや出力形式）に対応できる設計にする。

#### Acceptance Criteria

1. The `MultiFileVSFProcessor` shall be defined using `ABCMeta` as a metaclass with `process_folder` as an `@abstractmethod`.
2. The `MultiFileVSFProcessor` shall declare the signature of `process_folder(self, folder_path: str | Path, ...) -> tuple[pd.DataFrame, pd.DataFrame]`.
3. The `MultiFileVSFProcessor` shall declare the following five dependencies as `@property @abstractmethod`, using the corresponding abstract types as return type annotations:
   - `document_loader` → `DocumentLoader`
   - `vsf_constructor` → `VSFConstructor`
   - `token_table_builder` → `VerbConstructionTokenTableBuilder`
   - `freq_table_maker` → `VSFFrequencyTableMaker`
   - `freq_table_summarizer` → `VSFFrequencyTableSummarizer`
4. The `MultiFileVSFProcessor` shall be defined in the same file as the concrete class (`src/vsf_freq_counter/pipeline/multi_file_vsf_processor.py`), following the project's code organization principle of placing the abstract class first.

---

### Requirement 2: 具体クラス `BasicMultiFileVSFProcessor` の実装

**Objective:** 抽象クラス `MultiFileVSFProcessor` を継承した具体クラス `BasicMultiFileVSFProcessor` を実装し、既存の5つのパイプラインコンポーネントを依存注入で受け取り、フォルダ内の全 `.txt` ファイルを処理できるようにする。

#### Acceptance Criteria

1. The `BasicMultiFileVSFProcessor` shall accept the following dependencies via `__init__`: `DocumentLoader`, `VSFConstructor`, `VerbConstructionTokenTableBuilder`, `VSFFrequencyTableMaker`, `VSFFrequencyTableSummarizer`.
2. The `BasicMultiFileVSFProcessor` shall implement each abstract property declared in `MultiFileVSFProcessor` as a read-only `@property` returning the corresponding stored dependency.
3. When `process_folder` is called, the `BasicMultiFileVSFProcessor` shall scan the specified `folder_path` and collect all files with the `.txt` extension.
4. When `process_folder` is called, the `BasicMultiFileVSFProcessor` shall call `document_loader.load_document(txt_path)` for each `.txt` file, receiving a `list[str]` of document chunks.
5. When each document chunk is processed, the `BasicMultiFileVSFProcessor` shall call `vsf_constructor.construct(doc)` and immediately pass the returned `Token` objects and VSF data to `token_table_builder` before any Doc object goes out of scope.
6. When each document chunk is processed, the `BasicMultiFileVSFProcessor` shall call `freq_table_maker.make_vsf_frequency_table(verb_list, vsf_string)` and append the result to an internal list.
7. When all files have been processed, the `BasicMultiFileVSFProcessor` shall combine all token DataFrames using `pd.concat(..., ignore_index=True)` and all frequency DataFrames using `freq_table_summarizer.summarize_vsf_frequency_table(freq_dfs)`.
8. The `BasicMultiFileVSFProcessor` shall return `(token_table, freq_table)` as a `tuple[pd.DataFrame, pd.DataFrame]` where the first element is the token table and the second is the summarized frequency table.

---

### Requirement 3: 進捗コールバックのサポート

**Objective:** GUI アプリ（marimo）からの呼び出しを想定し、ファイル処理の進捗状況をリアルタイムで通知できる仕組みを提供する。

#### Acceptance Criteria

1. The `process_folder` method shall accept an optional `progress_callback: Callable[[int, int, str], None] | None = None` parameter.
2. Where `progress_callback` is provided, the `BasicMultiFileVSFProcessor` shall call `progress_callback(current_index, total_files, current_filename)` after completing processing of each `.txt` file.
3. If `progress_callback` is `None`, the `BasicMultiFileVSFProcessor` shall process all files without any callback invocation.

---

### Requirement 4: エラーハンドリング

**Objective:** 無効な入力（存在しないフォルダ、`.txt` ファイルが存在しないフォルダ）に対して明確なエラーを発生させ、利用者がデバッグしやすくする。

#### Acceptance Criteria

1. If the specified `folder_path` does not exist, the `BasicMultiFileVSFProcessor` shall raise `FileNotFoundError` with a descriptive message including the path.
2. If the specified `folder_path` exists but contains no `.txt` files, the `BasicMultiFileVSFProcessor` shall raise `FileNotFoundError` with a descriptive message indicating no `.txt` files were found.
3. The `BasicMultiFileVSFProcessor` shall accept `folder_path` as either `str` or `pathlib.Path` and internally convert it to `Path` before processing.
4. If the specified `folder_path` exists but is not a directory, the `BasicMultiFileVSFProcessor` shall raise `NotADirectoryError` with a descriptive message including the path.
5. If all `.txt` files are processed but no verb constructions are detected (resulting in an empty accumulation list), the `BasicMultiFileVSFProcessor` shall raise `ValueError` before calling `pd.concat`, with a descriptive message indicating the path.

---

### Requirement 5: テスト

**Objective:** `BasicMultiFileVSFProcessor` の各動作を独立して検証できる単体テストを提供し、回帰を防ぐ。

#### Acceptance Criteria

1. The `BasicMultiFileVSFProcessor` shall have a corresponding test file at `tests/test_multi_file_vsf_processor.py`.
2. When the processor is called with a valid folder containing multiple `.txt` files, the test shall verify that the returned `token_table` and `freq_table` have the expected shape and column names.
3. When the processor is called with a non-existent path, the test shall verify that `FileNotFoundError` is raised.
4. When the processor is called with a folder containing no `.txt` files, the test shall verify that `FileNotFoundError` is raised.
5. When `progress_callback` is provided, the test shall verify that it is called once per `.txt` file with the correct `(current_index, total_files, filename)` arguments.

# Implementation Plan

## タスク一覧

- [x] 1. 抽象クラスと具体クラスの骨格を定義する
- [x] 1.1 `MultiFileVSFProcessor` 抽象クラスを定義する
  - ABCMeta をメタクラスとして使用し、新規ファイルに抽象クラスを定義する
  - `document_loader`、`vsf_constructor`、`token_table_builder`、`freq_table_maker`、`freq_table_summarizer` の5つをそれぞれ対応する抽象型の返り値を持つ `@property @abstractmethod` として宣言する
  - `process_folder(self, folder_path: str | Path, progress_callback: Callable[[int, int, str], None] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]` を `@abstractmethod` として宣言する
  - 必要なインポートはすべて絶対パスで記述する
  - _Requirements: 1.1, 1.2, 1.3, 1.4_

- [x] 1.2 `BasicMultiFileVSFProcessor` の依存注入と抽象プロパティを実装する
  - 同一ファイルの抽象クラス定義の直後に具体クラスを定義する
  - `__init__` で5つの依存をそれぞれの抽象型として受け取り、プライベート属性に格納する
  - 5つの抽象プロパティを読み取り専用 `@property` として実装し、対応するプライベート属性を返す
  - _Requirements: 2.1, 2.2_

- [x] 2. `process_folder` のコア処理ロジックを実装する
- [x] 2.1 フォルダスキャンとファイルループを実装する
  - `process_folder` メソッドのシグネチャを実装し、`folder_path` を内部で `Path` に変換する
  - `Path.glob("*.txt")` でフォルダ内の `.txt` ファイル一覧を取得し、合計件数を記録する
  - 各 `.txt` ファイルに対して `document_loader.load_document()` を呼び出し、`list[str]` のドキュメントチャンクを受け取るファイルループを実装する
  - _Requirements: 2.3, 2.4_

- [x] 2.2 doc チャンクループで VSF 構築・トークンテーブル・頻度テーブルを蓄積する
  - 各 doc チャンクに対して `vsf_constructor.construct()` を呼び出し、`verb_list` と `vsf_result_list` を取得する
  - Token のライフタイム保証のため、同一イテレーション内で即座に `vsf_result_list` から VSF 文字列とトークンリストを抽出し、`token_table_builder.build_verb_construction_token_table()` を呼び出して `token_df` を蓄積リストに追加する（コードコメントで不変条件を明示する）
  - 同一イテレーション内で `freq_table_maker.make_vsf_frequency_table()` を呼び出し、per-doc 頻度テーブルを別のリストに追加する
  - _Requirements: 2.5, 2.6_

- [x] 2.3 蓄積した DataFrame を集約して結果を返す
  - ファイルループ完了後、全 `token_df` を `pd.concat(..., ignore_index=True)` で結合して `token_table` を作成する
  - `freq_table_summarizer.summarize_vsf_frequency_table()` に全 `freq_df` リストを渡して集約済み `freq_table` を得る
  - `(token_table, freq_table)` を返す
  - _Requirements: 2.7, 2.8_

- [x] 3. エラーハンドリングと進捗コールバックを追加する
- [x] 3.1 `process_folder` 冒頭にフォルダ入力バリデーションを実装する
  - `folder_path` を `Path` へ変換した後に `.exists()` で存在確認し、存在しない場合はパスを含む説明的なメッセージで `FileNotFoundError` を raise する
  - `.is_dir()` でディレクトリ判定を行い、ディレクトリでない場合は `NotADirectoryError` を raise する
  - `list(folder.glob("*.txt"))` が空の場合は `.txt` ファイルが見つからない旨のメッセージで `FileNotFoundError` を raise する
  - _Requirements: 4.1, 4.2, 4.3, 4.4_

- [x] 3.2 concat 後に動詞ゼロ検出チェックを追加する
  - `pd.concat(token_dfs, ignore_index=True)` の実行後、結果の `token_table.empty` が `True` であれば `ValueError` を raise する（`summarize_vsf_frequency_table` 呼び出しより前）
  - エラーメッセージには対象フォルダパスを含め、動詞構文が検出されなかった旨を明示する
  - _Requirements: 4.5_

- [x] 3.3 進捗コールバックを追加する
  - `process_folder` のシグネチャに `progress_callback: Callable[[int, int, str], None] | None = None` を追加する
  - 各 `.txt` ファイルの処理（doc チャンクループ）完了後に `progress_callback(current_index, total_files, filename)` を呼び出す（`current_index` は 1-origin）
  - `progress_callback` が `None` の場合はコールバック呼び出しをスキップする
  - _Requirements: 3.1, 3.2, 3.3_

- [x] 4. (P) `pipeline/__init__.py` に新クラスをエクスポートする
  - `multi_file_vsf_processor` モジュールから `MultiFileVSFProcessor` と `BasicMultiFileVSFProcessor` をインポートする
  - `__all__` に両クラスを追加する
  - ※ タスク 1 完了後、タスク 2・3 と並行して実施可能
  - _Requirements: 1.4_

- [x] 5. 単体テストを実装する
- [x] 5.1 抽象クラスの構造検証テストを実装する
  - `MultiFileVSFProcessor` が `ABCMeta` インスタンスであることを確認するテストを実装する
  - `MultiFileVSFProcessor` を直接インスタンス化しようとすると `TypeError` が発生することを確認するテストを実装する
  - 5つの依存プロパティがすべて `@abstractmethod` として宣言されていることを確認するテストを実装する
  - _Requirements: 1.1, 1.3_

- [x] 5.2 正常系テスト（複数ファイル処理）を実装する
  - `pytest` の `tmp_path` フィクスチャを使い、2件以上の `.txt` ファイルを持つ一時フォルダを作成する
  - 5つの依存を `MagicMock` でモックし、`BasicMultiFileVSFProcessor` をインスタンス化する
  - `process_folder` の戻り値が `tuple[pd.DataFrame, pd.DataFrame]` であること、`token_table` の columns と `freq_table` の構造が設計のスキーマと一致することを検証する
  - `str` 型の `folder_path` を渡しても正常に処理されることを検証する
  - _Requirements: 2.3, 2.4, 2.5, 2.6, 2.7, 2.8, 4.3, 5.1, 5.2_

- [x] 5.3 エラー系テストを実装する
  - 存在しないパスを渡した場合に `FileNotFoundError` が発生することを検証するテストを実装する
  - `.txt` ファイルを含まないフォルダを渡した場合に `FileNotFoundError` が発生することを検証するテストを実装する
  - ファイルパス（ディレクトリでないパス）を渡した場合に `NotADirectoryError` が発生することを検証するテストを実装する
  - すべてのモックが空の動詞リストを返す設定で、`ValueError` が発生することを検証するテストを実装する
  - _Requirements: 4.1, 4.2, 4.4, 4.5, 5.3, 5.4_

- [x] 5.4 進捗コールバックテストを実装する
  - `progress_callback` を `MagicMock` として渡し、2件の `.txt` ファイルを処理したときにちょうど2回呼ばれることを検証する
  - 各呼び出しの引数が `(1, 2, filename)` と `(2, 2, filename)` の形式であることを `call_args_list` で検証する
  - `progress_callback=None` で実行しても正常終了することを検証する
  - _Requirements: 3.1, 3.2, 3.3, 5.5_

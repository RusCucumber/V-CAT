# 実装計画

## タスク一覧

- [x] 1. VSFStringConstructor 抽象クラスの返り値型を更新する
  - `construct_vsf_string()` の返り値型を `tuple[str, list[Token]] | tuple[None, None]` として定義する
  - `construct_vsf_string_from_list()` の返り値型を `list[tuple[str, list[Token]] | tuple[None, None]]` として定義する
  - `__call__()` の返り値型を `construct_vsf_string_from_list()` と一致させる
  - 内部変数名 `vsf_label_list`（`list[str]`）は変更しない
  - _Requirements: 1.1, 1.2, 1.3, 1.4, 1.5, 1.6_

- [ ] 2. 具体クラスに vsf_token_list 構築ロジックを実装する

- [x] 2.1 RefinedTAASSCVACStringConstructor の construct_vsf_string を新返り値フォーマットに対応させる
  - `vsf_label_list` 構築ループ内で `vsf_token_list` を並行して構築する
  - `is_auxiliary_token()` が True のトークンは `vsf_token_list` に追加しない（`continue` で両方スキップ）
  - 動詞本体（`verb`）は `vsf_token_list` に必ず追加する
  - 条件を満たす場合は `tuple[str, list[Token]]`、満たさない場合は `tuple[None, None]` を返す
  - `construct_vsf_string_from_list()` は各ペアに対して `construct_vsf_string()` を呼び出してリストとして返す
  - 既存のVSF文字列構築ロジック（auxiliary スキップ、ncomp 分類、補語動詞タグ付け）は変更しない
  - _Requirements: 2.1, 2.2, 2.3, 2.4_

- [ ] 2.2 VerbTypeTaggedVSFStringConstuctor の construct_vsf_string を新返り値フォーマットに対応させる
  - `vsf_label_list` 構築ループ内で `vsf_token_list` を並行して構築する
  - `is_auxiliary_token()` または `is_adverbial()` が True のトークンは `vsf_token_list` に追加しない
  - 動詞本体（`verb`）は `vsf_token_list` に必ず追加する
  - 条件を満たす場合は `tuple[str, list[Token]]`、満たさない場合は `tuple[None, None]` を返す
  - `construct_vsf_string_from_list()` は各ペアに対して `construct_vsf_string()` を呼び出してリストとして返す
  - 既存のVSF文字列構築ロジック（adverbial フィルタリング、bare-infinitive 分類等）は変更しない
  - _Requirements: 3.1, 3.2, 3.3, 3.4_

- [ ] 3. VSFConstructor 層の返り値型を更新する
  - `VSFConstructor` 抽象クラスの `construct()` 返り値型を `tuple[list[Token], list[tuple[str, list[Token]] | tuple[None, None]]]` として定義する
  - `RefinedTAASSCVACConstructor.construct()` の返り値型注釈を更新し、`vsf_string_constructor` の新しい出力をそのまま返す
  - `VerbTypeTaggedVSFConstructor.construct()` の返り値型注釈を更新し、同様に対応する
  - 返り値変数名は `vsf_result_list` で統一する（意味的に正確な命名）
  - _Requirements: 4.1, 4.2, 4.3_

- [ ] 4. VSFFrequencyCorpusBuilder 系クラスの新返り値アンパック処理を実装する
  - `RefinedTAASSCVACFrequencyCorpusBuilder.create_vsf_frequency_corpus()` で `construct()` の返り値をアンパックし、VSF文字列リスト（`list[str | None]`）を抽出して `vsf_frequency_table_maker` に渡す
  - `VerbTypeTaggedVSFFrequencyCorpusBuilder.create_vsf_frequency_corpus()` でも同様の抽出ロジックを実装する
  - `create_vsf_frequency_corpus()` の返り値（`pd.DataFrame`）は変更しない
  - `VSFFrequencyTableMaker.make_vsf_frequency_table()` のインターフェースは変更しない
  - _Requirements: 5.1, 5.2, 5.3_

- [ ] 5. テストを新しい返り値フォーマットに対応させる

- [x] 5.1 (P) RefinedTAASSCVAC のテストを新返り値フォーマットに対応させる
  - `test_vac_string_constructor.py` の `construct_vsf_string()` 返り値アサーションをタプル形式（`result[0]`）に更新する
  - `construct_vsf_string()` が VSF構築条件を満たす場合に `tuple[str, list[Token]]` を返すことを検証するテストを追加する
  - `construct_vsf_string()` が条件を満たさない場合に `tuple[None, None]` を返すことを検証するテストを追加する
  - 既知の入力に対して `vsf_token_list` に期待されるトークンが含まれ、スキップ対象トークンが含まれないことを検証するテストを追加する
  - _Requirements: 2.1, 2.2, 6.3, 6.4_

- [ ] 5.2 (P) VerbTypeTagged のテストを新返り値フォーマットに対応させる
  - `test_vsf_string_constructor.py` に `construct_vsf_string()` の返り値フォーマット検証テストを実装する
  - `construct_vsf_string()` が VSF構築条件を満たす場合に `tuple[str, list[Token]]` を返すことを検証するテストを追加する
  - `construct_vsf_string()` が条件を満たさない場合に `tuple[None, None]` を返すことを検証するテストを追加する
  - 既知の入力に対して `vsf_token_list` に期待されるトークンが含まれ、adverbial 等スキップ対象が含まれないことを検証するテストを追加する
  - _Requirements: 3.1, 3.2, 6.3, 6.4_

- [ ] 5.3 VSFConstructor のテストを新返り値フォーマットに対応させる
  - `test_vsf_constructor.py` の `vsf_string_list_expect` の型を `list[tuple]` 形式に更新する
  - `construct()` の返り値比較ロジックをタプルフォーマットに対応させる
  - _Requirements: 4.2, 4.3, 6.3_

- [ ] 6. mypy 型チェックで全変更箇所の型整合性を確認する
  - `uv run mypy src/` を実行し、変更対象ファイル（`vsf_string_constructor.py`、`vsf_constructor.py`、`vsf_frequency_corpus_builder.py`）で型エラーがゼロであることを確認する
  - `item[0]` の型推論が `str | None` として正しく解決されない場合は型ガードを追加する
  - `uv run pytest` を実行してリグレッションがないことを確認する（`test_vsf_frequency_corpus_builder.py` の `pd.DataFrame` 返り値が維持されていることを含む）
  - _Requirements: 6.1, 6.2, 6.3_

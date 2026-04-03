# Implementation Plan

- [x] 1. 抽象クラス VerbConstructionTokenTableBuilder の実装
  - `ABCMeta` をメタクラスとして持つ抽象クラスを定義する
  - `build_verb_construction_token_table` を唯一の抽象メソッドとして、`verb_list`・`vsf_string`・`vsf_token_list` の 3 引数と `pd.DataFrame` 戻り値型を宣言する
  - `__call__` を `build_verb_construction_token_table` のエイリアスとして実装する（callable 設計）
  - 全引数・戻り値に型ヒントを付与し、mypy チェックを通過させる
  - _Requirements: 1.1, 1.2, 1.3, 1.4, 5.1, 5.2, 5.3, 5.4_

- [x] 2. BasicVerbConstructionTokenTableBuilder の実装
- [x] 2.1 入力バリデーションと None 行の除外ロジックを実装する
  - `VerbConstructionTokenTableBuilder` を継承した具体クラスを定義する
  - メソッド冒頭で `validate_all_lengths_same` を呼び出し、入力長不一致の場合に `ValueError` を送出させる
  - 処理ループ内で `vsf_string[i] is None` を条件分岐として評価し、該当行をスキップする
  - None 行はスキップするが例外は送出しないことを確認する
  - _Requirements: 2.1, 2.2, 2.4, 4.1, 4.2_

- [x] 2.2 5 カラム DataFrame の構築ロジックを実装する
  - `verb` カラムに `verb_list[i].lemma_` を格納する
  - `construction` カラムに `vsf_string[i]` を格納する
  - `tokens` カラムに `vsf_token_list[i]` の各トークンを `str(list)` 形式で格納する（verb トークンは `lemma_`、それ以外は `text` を使用）
  - `token_ids` カラムに `vsf_token_list[i]` 各トークンの `token.i` を `str(list)` 形式で格納する
  - `sentence` カラムに `verb_list[i].sent.text` を格納する
  - `pd.DataFrame(rows, columns=[...])` に明示的なカラム名を渡し、全行スキップ時も 5 カラム構造を保証する
  - _Requirements: 2.3, 3.1, 3.2, 3.3, 3.4, 3.5_

- [x] 3. pipeline/__init__.py への統合
  - `VerbConstructionTokenTableBuilder` と `BasicVerbConstructionTokenTableBuilder` を `pipeline/__init__.py` の `__all__` に追加する
  - 絶対インポートパスで新モジュールをインポートする
  - _Requirements: 5.1, 5.2, 5.4_

- [x] 4. 単体テストの実装
- [x] 4.1 正常系テストを実装する
  - 全 `vsf_string` が非 None のケースで 5 カラム DataFrame が返ること、各カラムの値・型が仕様どおりであることを検証する
  - `vsf_string[i] = None` の行が出力 DataFrame に含まれないことを検証する
  - 全行が None の場合に空 DataFrame（5 カラム）が返ることを検証する
  - `tokens` カラムが `str(list)` 形式（verb lemma + 他 token text）であることを検証する
  - `token_ids` カラムが `str(list)` 形式（`Token.i` の整数リスト）であることを検証する
  - spaCy `Token` のモックは `PropertyMock` で `lemma_`・`text`・`i`・`sent.text` を設定する
  - _Requirements: 2.3, 3.1, 3.2, 3.3, 3.4, 3.5, 4.2_

- [x] 4.2 異常系・境界値テストを実装する
  - `verb_list` と `vsf_string` の長さが異なる場合に `ValueError` が送出されることを検証する
  - `verb_list` と `vsf_token_list` の長さが異なる場合に `ValueError` が送出されることを検証する
  - 全引数が空リストの場合に空 DataFrame（5 カラム）が返ることを検証する
  - _Requirements: 2.4, 4.1_

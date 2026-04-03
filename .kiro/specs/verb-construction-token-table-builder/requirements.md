# Requirements Document

## Introduction

本仕様は、Issue #17「[Feat] Implement Verb Construction Tokens Sentence table builder」に基づき、`VerbConstructionTokenTableBuilder` クラス群を実装するための要件を定義する。

このモジュールは、VSFパイプラインにおいて動詞・構文・トークン・文情報を一元管理する `pd.DataFrame` を構築するコンポーネントである。入力として動詞トークンリスト・VSF文字列リスト・VSFトークンリストを受け取り、分析・可視化に使用可能な5カラムのテーブルを返す。

---

## Requirements

### Requirement 1: 抽象クラスインターフェースの定義

**Objective:** NLP研究者として、VerbConstructionTokenTableBuilderの統一インターフェースを持ちたい。将来的に異なるアルゴリズムの具体クラスを追加できるよう、拡張可能な設計にしたい。

#### Acceptance Criteria

1. The VerbConstructionTokenTableBuilder shall ABCMeta を基底メタクラスとして定義される
2. The VerbConstructionTokenTableBuilder shall `build_verb_construction_token_table` という抽象メソッドを1つ持つ
3. When `build_verb_construction_token_table` が呼び出されたとき, the VerbConstructionTokenTableBuilder shall `verb_list: list[Token]`、`vsf_string: list[str]`、`vsf_token_list: list[list[Token]]` の3引数を受け取る
4. The VerbConstructionTokenTableBuilder shall 戻り値の型として `pd.DataFrame` を宣言する

---

### Requirement 2: 具体クラス BasicVerbConstructionTokenTableBuilder の実装

**Objective:** NLP研究者として、標準的なアルゴリズムに基づく具体的な実装クラスを利用したい。動詞・構文・トークン・文の情報を含む DataFrame を取得できるようにしたい。

#### Acceptance Criteria

1. The BasicVerbConstructionTokenTableBuilder shall `VerbConstructionTokenTableBuilder` を継承する
2. The BasicVerbConstructionTokenTableBuilder shall `build_verb_construction_token_table` メソッドを具体実装として提供する
3. When `build_verb_construction_token_table` が呼び出されたとき, the BasicVerbConstructionTokenTableBuilder shall `verb`、`construction`、`tokens`、`token_ids`、`sentence` の5カラムを持つ `pd.DataFrame` を返す
4. The BasicVerbConstructionTokenTableBuilder shall 入力リストの長さが一致しない場合に例外を発生させる

---

### Requirement 3: DataFrame カラム仕様

**Objective:** NLP研究者として、返される DataFrame の各カラムの意味と形式を明確に把握したい。分析・可視化・CSVエクスポートに利用できるよう、適切なデータ型で格納されることを期待する。

#### Acceptance Criteria

1. The BasicVerbConstructionTokenTableBuilder shall `verb` カラムとして、動詞トークン（`verb_list` の各要素）の lemma 文字列を格納する（例: `"have"`）
2. The BasicVerbConstructionTokenTableBuilder shall `construction` カラムとして、対応する VSF 文字列（`vsf_string` の各要素）を格納する（例: `"v-obj"`）
3. The BasicVerbConstructionTokenTableBuilder shall `tokens` カラムとして、動詞の lemma と構文トークンの text を結合した文字列のリスト表現を格納する（例: `"['have', 'book']"`）
4. The BasicVerbConstructionTokenTableBuilder shall `token_ids` カラムとして、動詞と構文トークンの `token.i`（文内インデックス）を結合した整数リストの文字列表現を格納する（例: `"[1, 3]"`）
5. The BasicVerbConstructionTokenTableBuilder shall `sentence` カラムとして、動詞トークンの `Token.sent` プロパティから取得した元文のテキストを格納する（例: `"I have a book."`）

---

### Requirement 4: 入力バリデーション

**Objective:** NLP研究者として、入力データの不整合による誤った結果の生成を防ぎたい。長さ不一致などの入力エラーが早期に検出されることを期待する。

#### Acceptance Criteria

1. When `verb_list`、`vsf_string`、`vsf_token_list` の長さが一致しないとき, the BasicVerbConstructionTokenTableBuilder shall 既存の `validate_all_lengths_same` ユーティリティを用いて例外を発生させる
2. If `vsf_string` の要素に `None` が含まれるとき, the BasicVerbConstructionTokenTableBuilder shall 当該行を DataFrame から除外する

---

### Requirement 5: ファイル配置と命名規則

**Objective:** NLP研究者として、新モジュールがプロジェクトの構造・命名規則に準拠していることを確認したい。一貫した設計により保守性を維持したい。

#### Acceptance Criteria

1. The VerbConstructionTokenTableBuilder shall `src/vsf_freq_counter/pipeline/verb_construction_token_table_builder.py` に実装される
2. The VerbConstructionTokenTableBuilder shall 既存パイプラインモジュール（`vsf_frequency_table_maker.py` 等）と同じ ABCMeta + 具体クラスの構成パターンに従う
3. The VerbConstructionTokenTableBuilder shall 絶対インポートパス（`from vsf_freq_counter.pipeline.xxx import ...`）を使用する
4. The VerbConstructionTokenTableBuilder shall 全メソッドに型ヒントを付与し、mypy による型チェックを通過する

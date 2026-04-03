# Research & Design Decisions

---
**Purpose**: 設計フェーズにおける発見・調査・設計判断の根拠を記録する。

---

## Summary

- **Feature**: `verb-construction-token-table-builder`
- **Discovery Scope**: Extension（既存パイプラインへの新規モジュール追加）
- **Key Findings**:
  - 既存パターン（ABCMeta + 具体クラス + `validate_all_lengths_same`）を完全再利用可能。外部依存の追加なし。
  - `VSFStringConstructor` の出力 `list[tuple[str, list[Token]] | tuple[None, None]]` を展開した際、`vsf_string[i]` と `vsf_token_list[i]` は常に同時に `None` になる。型シグネチャはこの連動を反映すべき。
  - `tokens` / `token_ids` カラムの文字列表現は `str(list)` で統一し、Issue #17 の例示と一致させる。

---

## Research Log

### 上流データ構造の確認

- **Context**: `build_verb_construction_token_table` の引数型を決定するため、上流 `VSFStringConstructor` の出力構造を調査。
- **Sources Consulted**: `src/vsf_freq_counter/pipeline/vsf_constructor_modules/vsf_string_constructor.py`
- **Findings**:
  - `construct_vsf_string` の戻り値: `tuple[str, list[Token]] | tuple[None, None]`
  - VSF 構築不適格時は `(None, None)` を返す（vsf_string と vsf_token_list が同時に None）
  - `vsf_token_list` の各要素は verb 自身を含む（`vsf_token_list.append(token)` when `token == verb`）
- **Implications**:
  - `vsf_string: list[str | None]`、`vsf_token_list: list[list[Token] | None]` が正確な型
  - `None` ペアを行除外の条件として使用できる

### `tokens` カラム構築ロジック

- **Context**: `tokens` カラムに格納する値の構築方法を決定するため、`vsf_token_list` の内容を分析。
- **Sources Consulted**: Issue #17、`vsf_string_constructor.py` の `construct_vsf_string` 実装
- **Findings**:
  - `vsf_token_list` には verb 自身が先頭に含まれる
  - Issue #17 の仕様: `tokens` = "list of verb lemma and construction tokens"（例: `"['have', 'book']"`）
  - verb は `lemma_`、それ以外は `text` を使用する
- **Implications**:
  - ループ内で `token == verb` の判定を行い、verb は `token.lemma_`、他は `token.text` を採用
  - 結果リストを `str()` で文字列化し格納

### `sentence` カラムの取得方法

- **Context**: 元の文テキストを取得するための API を確認。
- **Sources Consulted**: spaCy 公式 API（Issue #17 の Additional Notes: "Token.sent"）
- **Findings**:
  - `Token.sent` は `Span` オブジェクトを返す
  - `Span.text` で文テキスト（文字列）を取得
- **Implications**:
  - `sentence = verb.sent.text` で取得。追加依存なし。

### `None` 行の除外戦略

- **Context**: `vsf_string[i]` が `None` の場合の行除外をどのレイヤーで行うか決定。
- **Sources Consulted**: `vsf_frequency_table_maker.py`（`.dropna()` を使用）
- **Findings**:
  - `VSFFrequencyTableMaker` は `None` を含む `list[str|None]` を受け入れ、内部で `.dropna()` を呼ぶ
  - 同一の設計方針を採用することで API の一貫性が保たれる
- **Implications**:
  - `BasicVerbConstructionTokenTableBuilder` が内部で `None` ペアを除外（呼び出し側の責務にしない）

---

## Architecture Pattern Evaluation

| Option | Description | Strengths | Risks / Limitations | Notes |
|--------|-------------|-----------|---------------------|-------|
| Option A: 既存ファイル拡張 | `vsf_frequency_table_maker.py` に追記 | 新規ファイル不要 | 責務混在・SRP 違反 | 不採用 |
| Option B: 新規ファイル作成 | `verb_construction_token_table_builder.py` を新設 | 責務明確・Issue #17 パス一致・テスト独立 | `__init__.py` 更新が必要 | **採用** |

---

## Design Decisions

### Decision: `vsf_string` / `vsf_token_list` の型シグネチャ

- **Context**: Issue #17 は `vsf_string: list[str]` と定義するが、実際の上流出力には `None` が含まれる
- **Alternatives Considered**:
  1. `list[str]` — Issue 仕様どおりだが `None` 処理を呼び出し側に委ねる
  2. `list[str | None]` — 上流との整合性を保ち、内部で除外
- **Selected Approach**: `list[str | None]`、`list[list[Token] | None]` を採用
- **Rationale**: `VSFFrequencyTableMaker` と同じ方針。上流出力を変換せずそのまま受け渡しできる
- **Trade-offs**: 型シグネチャが少し広くなるが、実用上の堅牢性が高い
- **Follow-up**: テスト時に `None` を含む入力ケースを必ず検証する

### Decision: `tokens` / `token_ids` の文字列表現形式

- **Context**: リストを DataFrame 列に格納する形式を統一する
- **Alternatives Considered**:
  1. Python の `str(list)` — 例: `"['have', 'book']"`, `"[1, 3]"`
  2. JSON 文字列 — 例: `'["have", "book"]'`, `'[1, 3]'`
- **Selected Approach**: `str(list)` を採用
- **Rationale**: Issue #17 の例示が `str(list)` の出力と一致。追加依存なし。
- **Trade-offs**: シングルクォートとダブルクォートが混在する可能性があるが、研究用途では許容範囲
- **Follow-up**: 下流で再パースする必要が生じた場合は `ast.literal_eval` を推奨

---

## Risks & Mitigations

- `Token.sent` は spaCy の依存構造解析が必要なため、未解析 `Doc` では機能しない — テスト時は適切に解析済みの `Doc` を使用する
- `vsf_token_list` に verb が含まれない場合（上流の変更等）、`tokens` カラムが verb lemma を含まない — 実装時に verb 含有を `assert` で検証することを推奨

---

## References

- spaCy Token API: `Token.sent`（`Span` を返す）、`Token.i`（文内インデックス）、`Token.lemma_`
- Issue #17: [Feat] Implement Verb Construction Tokens Sentence table builder

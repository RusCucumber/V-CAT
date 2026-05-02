# Research & Design Decisions

---
**Purpose**: ギャップ分析・設計フェーズの調査記録と設計上の判断根拠を記録する。

---

## Summary

- **Feature**: `ollama-verb-error-correction`
- **Discovery Scope**: Extension（既存パイプラインへの新規コンポーネント追加）
- **Key Findings**:
  - `evaluate_llm.py` に Ollama バッチ呼び出し・CSV パース・リトライのリファレンス実装が存在し、設計の参考にできる
  - `common/eval.py` の `str_safe_literal_list_eval` / `int_safe_literal_list_eval` で tokens/token_ids 列のパースが可能
  - `MultiFileVSFProcessor` の ABCMeta + `@property` + `__call__` パターンをオーケストレーターに踏襲する
  - `compound:prt` タグはコロンを含むため、構文構造文字列のパースにはブラケット深度トラッキングが必要

## Research Log

### Ollama REST API 呼び出しパターン

- **Context**: LLM 検出・訂正モジュールが Ollama REST API を呼び出す必要がある
- **Sources Consulted**: `scripts/val_eval_dataset_for_llm_cleaning/evaluate_llm.py`
- **Findings**:
  - エンドポイント: `POST {ollama_url}/api/chat`
  - ペイロード: `{"model": "qwen3.5:9b", "messages": [...], "think": false, "stream": false, "options": {...}}`
  - タイムアウト: `httpx.post(..., timeout=300.0)`
  - `resp.json().get("message", {}).get("content", "")` でコンテンツ取得
- **Implications**: 本設計でも同一パターンを踏襲。`options` に temperature/top_p 等を設定する

### construction 文字列パーサーの設計

- **Context**: 要件3のルールベース検出でconstruction列をパースして構文要素を抽出する必要がある
- **Sources Consulted**: `src/prompts/annotation_system_prompt.md`, `data/processed/llm_training/val_input.csv`
- **Findings**:
  - construction 列は syntactic structure のみを格納する（`{verb}_` prefix は含まない）。verb は別列 `verb` に存在する
  - 実際の値例: `v-comp[to-inf]`, `v-obj-obl[w]`, `v-obl[after]`（`annotation_system_prompt.md` の `{verb}_{syntactic_structure}` 表記とは異なる）
  - syntactic structure の要素は `-` で区切られるが、`[bare-inf]`・`[to-inf]` は内部に `-` を含む
  - `compound:prt` はコロンを含む単一要素
  - aux タグは `[...]` で囲まれる
  - 例: `v-compound:prt[up]`, `v-obj-comp[bare-inf]`, `v-obl[to]-obl[for]`
- **Implications**: construction 列の値をそのままパース対象とする（`_` split は不要）。単純な `-` split では不十分。ブラケット深度をトラッキングして `-` のみで分割する必要がある

**選択したパーサーアルゴリズム**:
```
1. construction 列の値（syntactic structure のみ）をそのままパース対象とする
   （verb は別列のため '_' 分割は不要）
2. construction 値をブラケット深度トラッキングで '-' 分割
   - '[' → depth++ 、']' → depth--
   - depth == 0 のときの '-' のみを区切りとして使用
3. 各要素から '[...]' を取り除いて base_element を抽出
4. base_element をホワイトリストと照合
```

### LLM 検出レスポンス形式の選択

- **Context**: 要件4では LLM が各行の is_correct (0/1) のみを返す必要がある。形式を設計する
- **Alternatives Considered**:
  1. JSON 形式: `{"results": [1, 0, 1, 1, 0]}`
  2. 改行区切り数値: `1\n0\n1\n1\n0`
  3. 単列 CSV: `is_correct\n1\n0\n1`
- **Selected**: JSON 形式 (`{"results": [...]}`)
- **Rationale**: `json.loads()` で堅牢にパース可能。バッチ全体を1つの JSON オブジェクトに収め、行数検証が容易
- **Implications**: `_parse_json_results()` が JSON ブロック抽出 → `json.loads()` → 長さ/値域検証の順で実行する

### LLM 訂正レスポンス形式の選択

- **Context**: 要件5では LLM が construction/tokens/token_ids の訂正済み値を返す。indexed_token 形式を使用する
- **Alternatives Considered**:
  1. CSV with `construction`, `indexed_token` 列
  2. CSV with `construction`, `tokens`, `token_ids` 列（元の列形式）
  3. JSON 形式
- **Selected**: CSV with `construction`, `indexed_token` 列
- **Rationale**: indexed_token 形式（`{token_id: token, ...}`）は LLM へのプロンプトと同形式であり、LLM がそのまま返しやすい。evaluate_llm.py の CSV パースロジックを再利用可能
- **復元**: `tokens = list(dict.values())`, `token_ids = list(dict.keys())`（Python 3.7+ は挿入順保持）

### バッチエラーハンドリング戦略

- **Context**: LLM レスポンスのパースに失敗した場合のフォールバックを決定する
- **Alternatives Considered**:
  1. バッチ全体リトライ → 全行フォールバック
  2. 行単位でフォールバック（正確だが実装複雑）
  3. バッチを縮小して再試行
- **Selected**: バッチ全体リトライ（最大 max_retries 回）→ 全行フォールバック
  - 検出モジュール: is_correct=0（保守的 = すべて訂正対象とみなす）
  - 訂正モジュール: 元の値を保持し is_fixed=0
- **Rationale**: evaluate_llm.py と同じ戦略。実装がシンプルかつ安全

### indexed_token / indexed_sentence_token の生成・復元

- **Context**: 要件2の内部データ表現の実装方法
- **Findings**:
  - tokens: list[str] + token_ids: list[int] → indexed_token: dict[int, str]
  - `dict(zip(token_ids, tokens))` で生成
  - `str_safe_literal_list_eval` / `int_safe_literal_list_eval` でCSV文字列からパース可能
  - 復元: `list(indexed.values())` → tokens, `list(indexed.keys())` → token_ids
- **Implications**: オーケストレーターの前処理・後処理ステップとして実装

## Architecture Pattern Evaluation

| オプション | 説明 | 強み | リスク | 備考 |
|----------|------|------|--------|------|
| Option A: evaluate_llm.py 拡張 | 既存スクリプトを拡張してルールベース・LLM 検出・訂正を追加 | 最小変更 | scripts/ 配下でパッケージ外、テスト困難 | 要件6不適合のため却下 |
| Option B: 新規コンポーネント群（採用） | src/vsf_freq_counter/pipeline/ に独立モジュールを新規作成 | 要件6準拠、ABCMeta パターン適用可能、テスト容易 | 新規ファイル数5〜6 | 推奨 |
| Option C: ハイブリッド | Ollama クライアントを common/ に切り出して共有 | 重複排除 | evaluate_llm.py のリファクタリングが伴い、スコープ外変更が発生 | 現時点では保留 |

## Design Decisions

### Decision: LLM 検出レスポンスを JSON 形式に統一

- **Context**: 要件4: LLM は is_correct (0/1) のみを返す。形式の選択が必要
- **Alternatives Considered**:
  1. `{"results": [1, 0, 1]}` — JSON
  2. `1\n0\n1` — 改行区切り
- **Selected Approach**: JSON 形式。`re.search(r'```json\s*(.*?)```', raw, re.DOTALL)` でブロック抽出 → `json.loads()` でパース → `data["results"]` で整数リスト取得
- **Rationale**: パースが堅牢。行数・値域の検証が容易
- **Trade-offs**: プロンプトで JSON 形式を明示指示する必要がある
- **Follow-up**: 実装時にプロンプトの JSON フォーマット指示の精度を検証する

### Decision: LLM 訂正レスポンスを construction + indexed_token の CSV 形式に

- **Context**: 要件5: LLM が construction/tokens/token_ids を訂正して返す
- **Alternatives Considered**:
  1. `construction, indexed_token` 列の CSV — indexed 形式
  2. `construction, tokens, token_ids` 列の CSV — 元の列形式
- **Selected Approach**: `construction, indexed_token` 列の CSV
- **Rationale**: indexed_token はプロンプトと同形式で LLM が返しやすい。evaluate_llm.py の CSV パースロジックを再利用可能。復元時は `dict(sorted(indexed.items()))` → values/keys
- **Trade-offs**: tokens/token_ids への復元変換が必要
- **Follow-up**: LLM が辞書形式を安定して返せるかプロンプトで検証する

### Decision: ブラケット深度トラッキングによる construction パーサー

- **Context**: 要件3: construction 文字列から構文要素を分割して検証する
- **Alternatives Considered**:
  1. 正規表現による一括マッチ
  2. ブラケット深度トラッキングによる文字単位パース
- **Selected Approach**: ブラケット深度トラッキング。`[` で depth++、`]` で depth--、depth==0 の `-` のみを区切り文字として扱う
- **Rationale**: `[bare-inf]`・`[to-inf]` 内の `-` と要素区切りの `-` を確実に区別できる。`compound:prt` のコロンも自然に処理可能
- **Trade-offs**: 正規表現より実装量がやや多いが、正確性が高い
- **Follow-up**: エッジケース（不正な bracket 入れ子、空文字列）のユニットテストを必ず書く

### Decision: バッチエラーのフォールバック戦略

- **Context**: LLM レスポンスが max_retries 回失敗した場合の挙動
- **Alternatives Considered**:
  1. 検出: is_correct=0 (保守的) / 訂正: is_fixed=0 (元の値保持)
  2. 検出: is_correct=1 (楽観的) / 訂正: is_fixed=0
  3. バッチサイズを縮小して再試行
- **Selected Approach**: 検出は is_correct=0（すべて訂正対象）、訂正は is_fixed=0（元の値保持）
- **Rationale**: 検出の保守的フォールバックはデータ品質リスクを最小化（見逃しより過検出を優先）。訂正のフォールバックはデータ破損を防ぐ
- **Trade-offs**: 誤検出が増える可能性があるが、手動レビューで対処可能
- **Follow-up**: parse_error フラグをログ出力し、後からエラー行を特定できるようにする

## Risks & Mitigations

- **LLM が JSON 形式を返さないリスク**: プロンプトに出力形式例を明示 + `re.search` でコードブロック抽出 + リトライ
- **compound:prt を含む construction のパースエラー**: ブラケット深度トラッキングにより構造的に安全 + エッジケーステスト
- **indexed_token の辞書順が保証されないリスク**: Python 3.7+ は挿入順を保証。また `dict(sorted(...))` で明示的にソートして復元の安定性を保証
- **Ollama モデルバージョン依存**: `qwen3.5:9b` と `think: false` オプションは evaluate_llm.py で動作確認済み

## References

- `scripts/val_eval_dataset_for_llm_cleaning/evaluate_llm.py` — Ollama バッチ呼び出し・CSV パース・リトライのリファレンス実装
- `src/vsf_freq_counter/common/eval.py` — tokens/token_ids 列の安全パース
- `src/vsf_freq_counter/pipeline/multi_file_vsf_processor.py` — ABCMeta オーケストレーターパターン
- `src/prompts/annotation_system_prompt.md` — 有効な構文タグ定義・補助タグ一覧
- `.kiro/specs/ollama-verb-error-correction/gap-analysis.md` — ギャップ分析レポート（実装アプローチ比較を含む）

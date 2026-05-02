# 技術設計書: ollama-verb-error-correction

## 概要

本パイプラインは、VSF 抽出結果を含む CSV を入力として、(a) ルールベースのエラー検出、(b) LLM ベースのエラー検出、(c) LLM ベースのエラー訂正の 3 段階を順次実行し、`is_correct` / `is_fixed` ラベルと訂正済み構文タグを付与した CSV を出力する。NLP 研究者が既存データパイプラインと統合コストを最小化しつつ、動詞構文タグのデータ品質を向上させることを目的とする。

**対象ユーザー**: SLA（第二言語習得）研究者。既存の VSF 抽出 CSV を入力として与え、手動確認コストを削減したいユーザー。  
**影響範囲**: `src/vsf_freq_counter/pipeline/` に新規モジュールを追加する。既存コンポーネントへの変更は行わない。

### 目標

- `is_correct` / `is_fixed` ラベルと訂正済み列を付与した CSV を出力する
- Ollama Qwen3.5:9b の呼び出し回数をルールベース検出で削減する
- 既存パイプラインの ABCMeta + `@property` パターンに準拠した、交換・拡張容易な設計を実現する

### 非目標

- `evaluate_llm.py` のリファクタリングや `common/` への Ollama クライアント切り出し（スコープ外）
- 訂正結果の精度評価・メトリクス計算（`evaluate_llm.py` の役割）
- GUI / marimo ノートブックとの統合

---

## 要件トレーサビリティ

| 要件 | 概要 | コンポーネント | インターフェース | フロー |
|------|------|----------------|-----------------|--------|
| 1.1–1.6 | CSV 入出力・列バリデーション・行順保持 | VerbConstructionCorrector | `correct()` | Load → Validate → Save |
| 2.1–2.4 | indexed カラム生成・LLM プロンプト利用・復元 | VerbConstructionCorrector | `_build_indexed_columns()`, `_restore_columns()` | Preprocessing → Postprocessing |
| 3.1–3.5 | ホワイトリスト・引数カウント・補助タグ検証 | RuleBasedDetector | `detect()` | Rule detection step |
| 4.1–4.9 | LLM is_correct 判定・バッチ処理・リトライ | LLMErrorDetector | `detect()` | LLM detection step |
| 5.1–5.8 | LLM construction/indexed_token 更新・バッチ処理（tokens/token_ids 復元はオーケストレーター） | LLMErrorCorrector | `correct()` | LLM correction step |
| 6.1–6.5 | オーケストレーター配置・逐次実行・CLI 引数・進捗出力 | VerbConstructionCorrector（全体） | `correct()`, `main()` | 全フロー |

---

## アーキテクチャ

### 既存アーキテクチャとの統合

本機能は `MultiFileVSFProcessor` と同一の ABCMeta パターンを採用する。

- 抽象クラスで各モジュールの契約（インターフェース）を定義し、具体クラスが実装を提供する
- オーケストレーターが `@property` 経由でサブコンポーネントを保持する
- `vsf_constructor_modules/` と同様に `verb_construction_correction_modules/` サブディレクトリへ配置する
- 絶対インポート: `from vsf_freq_counter.pipeline.verb_construction_correction_modules.xxx import ...`

### Architecture Pattern & Boundary Map

```mermaid
graph TB
    CLI[CLI main]
    Orch[VerbConstructionCorrector]
    RBD[RuleBasedDetector]
    LED[LLMErrorDetector]
    LEC[LLMErrorCorrector]
    Ollama[Ollama REST API]
    CSV_IN[Input CSV]
    CSV_OUT[Output CSV]

    CLI --> Orch
    Orch --> CSV_IN
    Orch --> RBD
    RBD --> Orch
    Orch --> LED
    LED --> Ollama
    LED --> Orch
    Orch --> LEC
    LEC --> Ollama
    LEC --> Orch
    Orch --> CSV_OUT
```

- **選択パターン**: Pipeline Orchestrator with ABCMeta sub-components
- **ドメイン境界**: ルールベース検出（ローカル処理）と LLM 呼び出し（外部 I/O）を別モジュールに分離
- **既存パターン踏襲**: ABCMeta、`@property`、`__call__` エイリアス
- **新規コンポーネント**: `verb_construction_corrector.py`（オーケストレーター）+ `verb_construction_correction_modules/`（3 モジュール）+ `error_detection_system_prompt.md`

### Technology Stack

| レイヤー | ライブラリ/ツール | 本機能での役割 | 備考 |
|---------|-----------------|--------------|------|
| Data | pandas | CSV 読み書き・DataFrame 操作 | 既存依存 |
| HTTP | httpx | Ollama REST API 呼び出し | 既存依存 |
| Type parsing | `common/eval.py` | tokens/token_ids 列のパース | 既存実装を直接再利用 |
| LLM | Ollama Qwen3.5:9b | エラー検出・訂正推論 | `evaluate_llm.py` で動作確認済み |
| Abstract class | Python ABCMeta | モジュール境界・契約定義 | 既存パターン |
| JSON | Python json | LLM 検出レスポンスのパース | 標準ライブラリ |

---

## システムフロー

### パイプライン全体のシーケンス

```mermaid
sequenceDiagram
    participant CLI
    participant Orch as VerbConstructionCorrector
    participant RBD as RuleBasedDetector
    participant LED as LLMErrorDetector
    participant LEC as LLMErrorCorrector
    participant Ollama as Ollama REST API

    CLI->>Orch: correct(input_path, output_path)
    Orch->>Orch: load CSV, validate columns
    Orch->>Orch: _build_indexed_columns()
    Orch->>RBD: detect(df)
    RBD-->>Orch: df + _is_rule_error column
    Orch->>LED: detect(df)
    loop BATCH_SIZE 行ごと（ルール有効行のみ）
        LED->>Ollama: POST /api/chat (detection prompt)
        Ollama-->>LED: JSON results
    end
    LED-->>Orch: df + is_correct column
    Orch->>LEC: correct(df)
    loop BATCH_SIZE 行ごと（is_correct=0 行のみ）
        LEC->>Ollama: POST /api/chat (correction prompt)
        Ollama-->>LEC: CSV construction + indexed_token
    end
    LEC-->>Orch: df + is_fixed column, updated columns
    Orch->>Orch: _restore_columns(), drop internal columns
    Orch->>Orch: save output CSV
    Orch-->>CLI: output DataFrame
```

### 処理フロー（エラーハンドリング含む）

```mermaid
flowchart TD
    A[CSV 読み込み] --> B{必須列が揃っているか}
    B -- No --> BX[ValueError: 処理中断]
    B -- Yes --> C[indexed_token / indexed_sentence_token 生成]
    C --> D[RuleBasedDetector.detect]
    D --> E{ルール有効?}
    E -- No --> F[_is_rule_error=True]
    E -- Yes --> G[_is_rule_error=False]
    F --> H[is_correct=0 自動設定 LLM 呼び出しなし]
    G --> I[LLMErrorDetector: バッチ LLM 呼び出し]
    I --> J{JSON パース成功?}
    J -- No, リトライ --> I
    J -- No, max_retries 超過 --> K[is_correct=0 保守的フォールバック]
    J -- Yes --> L[is_correct を LLM 結果で設定]
    H --> M[LLMErrorCorrector]
    K --> M
    L --> M
    M --> N{is_correct=0?}
    N -- No --> S[is_fixed=0 スキップ]
    N -- Yes --> O[LLM 訂正バッチ呼び出し]
    O --> P{CSV パース成功?}
    P -- No, リトライ --> O
    P -- No, max_retries 超過 --> Q[元の値を保持 is_fixed=0]
    P -- Yes --> R[construction / indexed_token 更新 is_fixed=1]
    Q --> T[後処理: 内部列を削除して出力 CSV 保存]
    R --> T
    S --> T
```

---

## コンポーネントとインターフェース

### コンポーネント一覧

| コンポーネント | レイヤー | 意図 | 要件カバレッジ | 主要依存 | 契約 |
|---------------|---------|------|----------------|---------|------|
| VerbConstructionCorrector | Pipeline / Orchestrator | 3 モジュールの逐次実行と CSV I/O を管理 | 1, 2, 6 | RuleBasedDetector (P0), LLMErrorDetector (P0), LLMErrorCorrector (P0), pandas (P0) | Service, Batch |
| RuleBasedDetector | Detection | ホワイトリスト・引数カウント・補助タグ形式によるローカル検出 | 3 | — | Service |
| LLMErrorDetector | Detection | Ollama Qwen3.5:9b への is_correct 二値判定クエリ | 4 | httpx (P0), Ollama API (P0) | Service, Batch |
| LLMErrorCorrector | Correction | Ollama Qwen3.5:9b への construction/indexed_token 更新クエリ（tokens/token_ids 復元はオーケストレーターの _restore_columns() が担う） | 5 | httpx (P0), Ollama API (P0) | Service, Batch |

---

### Pipeline / Orchestrator レイヤー

#### VerbConstructionCorrector

| フィールド | 詳細 |
|----------|------|
| Intent | 3 モジュールの逐次実行と CSV 入出力・indexed 列の生成/復元を管理する |
| Requirements | 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 2.1, 2.2, 2.3, 2.4, 6.1, 6.2, 6.3, 6.4, 6.5 |

**Responsibilities & Constraints**

- 入力 CSV の必須列（8 列）を検証し、不足時は `ValueError` を発生させる（1.5）
- indexed_token / indexed_sentence_token の生成（前処理）と tokens/token_ids の復元（後処理）を担う（2.1–2.4）
- 3 モジュールを `rule_based_detector → llm_error_detector → llm_error_corrector` の順に実行する（6.1）
- 処理の各ステップで進捗情報を `print()` で標準出力に出力する（6.5）
- 内部作業列（`indexed_token`, `indexed_sentence_token`, `_is_rule_error`）は出力 CSV に含めない
- 出力 CSV の列順は `verb, construction, tokens, token_ids, sentence, sentence_tokens, sentence_token_ids, txt_file, is_correct, is_fixed`（1.2, 1.6）

**Dependencies**

- Inbound: CLI（main 関数）— `input_path`, `output_path` を渡す (P0)
- Outbound: RuleBasedDetector — ルールベース検出 (P0)
- Outbound: LLMErrorDetector — LLM 検出 (P0)
- Outbound: LLMErrorCorrector — LLM 訂正 (P0)
- External: pandas — CSV 読み書き・DataFrame 操作 (P0)
- External: `common/eval.py` — str_safe_literal_list_eval / int_safe_literal_list_eval (P1)

**Contracts**: Service [x] / Batch [x]

##### Service Interface

```python
class VerbConstructionCorrector(metaclass=ABCMeta):
    @property
    @abstractmethod
    def rule_based_detector(self) -> "RuleBasedDetector": ...

    @property
    @abstractmethod
    def llm_error_detector(self) -> "LLMErrorDetector": ...

    @property
    @abstractmethod
    def llm_error_corrector(self) -> "LLMErrorCorrector": ...

    @abstractmethod
    def correct(self, input_path: Path, output_path: Path) -> pd.DataFrame:
        """入力 CSV を処理して出力 CSV を保存し、出力 DataFrame を返す。

        Raises:
            FileNotFoundError: input_path が存在しない場合
            ValueError: 必須列が不足している場合
        """
        ...

    def __call__(self, input_path: Path, output_path: Path) -> pd.DataFrame:
        return self.correct(input_path, output_path)
```

##### Batch / Job Contract

- **Trigger**: CLI 実行 (`python -m vsf_freq_counter.pipeline.verb_construction_corrector --input ... --output ...`)
- **Input**: 8 列 CSV（verb, construction, tokens, token_ids, sentence, sentence_tokens, sentence_token_ids, txt_file）
- **Output**: 10 列 CSV（入力 8 列 + is_correct, is_fixed）
- **Idempotency**: 同一入力に対して同一出力を保証しない（LLM は確率的）。ただし入力行順は出力でも保持する

**Implementation Notes**

- `_build_indexed_columns(df)`: `str_safe_literal_list_eval` / `int_safe_literal_list_eval` で各行の tokens/token_ids を解析し `dict(zip(token_ids, tokens))` で indexed 辞書を生成
- `_restore_columns(df)`: `indexed_token` 列（LEC により更新済み、または前処理時のまま）から `list(d.values())` を `tokens`、`list(d.keys())` を `token_ids` として復元する。`tokens`/`token_ids` の更新はこのメソッドのみが行う唯一の箇所であり、LEC は `tokens`/`token_ids` を直接変更しない

---

### Detection レイヤー

#### RuleBasedDetector

| フィールド | 詳細 |
|----------|------|
| Intent | construction 列をパースして、ホワイトリスト・引数カウント・補助タグ形式を検証し `_is_rule_error` フラグを付与する |
| Requirements | 3.1, 3.2, 3.3, 3.4, 3.5 |

**Responsibilities & Constraints**

- construction 列の値（syntactic structure のみ。例: `v-obj-comp[bare-inf]`）をブラケット深度トラッキングにより要素単位に分割する（詳細は データモデル / construction パーサー）
- base_element が `{v, vcop, obj, comp, obl, compound:prt}` 以外の場合は `_is_rule_error=True`（3.1）
- `compound:prt` を除いた動詞引数要素（`obj`, `obl`, `comp`）の数が 3 以上の場合は `_is_rule_error=True`（3.2）
- `comp` に `{bare-inf, -ing, -ed, to-inf, that}` 以外の補助タグが付く場合は `_is_rule_error=True`（3.5）
- `obl` / `compound:prt` に前置詞以外（英小文字単語でない文字列、または COMP 補助タグ）が付く場合は `_is_rule_error=True`（3.5）
- 外部 I/O なし。すべてローカル文字列処理

**Dependencies**

- Inbound: VerbConstructionCorrector — `detect(df)` を呼び出す (P0)

**Contracts**: Service [x]

##### Service Interface

```python
class RuleBasedDetector(metaclass=ABCMeta):
    @abstractmethod
    def detect(self, df: pd.DataFrame) -> pd.DataFrame:
        """各行を検証し '_is_rule_error' 列（bool）を追加した DataFrame を返す。

        Preconditions:
            df に 'construction' 列が存在すること
        Postconditions:
            '_is_rule_error' 列が追加される
            元の行順・行数が保持される
        """
        ...

    def __call__(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.detect(df)
```

**Implementation Notes**

- 具体クラス `WhitelistRuleBasedDetector` は `_is_invalid(construction: str) -> bool` メソッドを実装し、`detect()` で `df["construction"].apply(self._is_invalid)` を呼び出す
- construction パーサーは `_split_syntax_elements(syntax_part: str) -> list[str]` としてモジュールレベル関数で実装する（テスト容易性のため）

---

#### LLMErrorDetector

| フィールド | 詳細 |
|----------|------|
| Intent | ルール有効行を Ollama Qwen3.5:9b にバッチ問い合わせし、各行の `is_correct`（0/1）を取得する |
| Requirements | 4.1, 4.2, 4.3, 4.4, 4.5, 4.6, 4.7, 4.8, 4.9 |

**Responsibilities & Constraints**

- `_is_rule_error=True` の行は LLM を呼ばず `is_correct=0` を自動設定する（4.4）
- LLM へのプロンプトは `indexed_token`, `indexed_sentence_token`, `construction`, `sentence`, `verb` を含む（2.3）
- LLM は `{"results": [0, 1, ...]}` 形式の JSON を返す（設計決定: research.md 参照）
- `BATCH_SIZE` 行ごとにバッチ処理する（4.6）
- モデル: `qwen3.5:9b`、think: false（4.7）
- オプション: temperature=0.7, top_p=0.8, top_k=20, min_p=0.0, presence_penalty=1.5, repetition_penalty=1.0（4.8）
- JSON パース失敗時: リトライ後に `is_correct=0`（保守的フォールバック）（4.9）

**Dependencies**

- Inbound: VerbConstructionCorrector — `detect(df)` を呼び出す (P0)
- External: httpx — Ollama REST API POST リクエスト (P0)
- External: Ollama API (`/api/chat`) — LLM 推論 (P0)
- External: `src/prompts/error_detection_system_prompt.md` — 検出プロンプト (P0)

**Contracts**: Service [x] / Batch [x]

##### Service Interface

```python
class LLMErrorDetector(metaclass=ABCMeta):
    @abstractmethod
    def detect(self, df: pd.DataFrame) -> pd.DataFrame:
        """各行に 'is_correct' 列（int: 0 or 1）を追加した DataFrame を返す。

        Preconditions:
            df に '_is_rule_error', 'construction', 'indexed_token',
            'indexed_sentence_token', 'sentence', 'verb' 列が存在すること
        Postconditions:
            'is_correct' 列が追加される
            '_is_rule_error=True' の行は LLM を呼ばず is_correct=0 が設定される
        """
        ...

    def __call__(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.detect(df)
```

##### Batch / Job Contract

- **Trigger**: VerbConstructionCorrector から `detect(df)` が呼ばれたとき
- **Input**: `_is_rule_error=False` 行の DataFrame スライス（BATCH_SIZE 行）
- **Output**: `{"results": [int, ...]}` JSON。要素数 = バッチ行数、各値は 0 または 1
- **Idempotency**: LLM は確率的。同一入力に対して同一出力は保証しない
- **Recovery**: パース失敗時は最大 `max_retries` 回リトライ。超過時はバッチ全行を `is_correct=0` とする

**Implementation Notes**

- `OllamaDetectionConfig` データクラス（url, model, temperature, top_p, top_k, min_p, presence_penalty, repetition_penalty, max_retries, timeout, batch_size, system_prompt_path）を受け取る具体クラス `OllamaLLMErrorDetector` として実装
- `_parse_json_results(raw: str, n_expected: int) -> list[int] | None`: `re.search(r'```json\s*(.*?)```', raw, re.DOTALL)` でブロック抽出を試みた後、`json.loads()` でパース。長さ・値域（0 or 1）を検証
- Risks: LLM が JSON 形式以外を返す場合のフォールバックを必ずテストする

---

#### LLMErrorCorrector

| フィールド | 詳細 |
|----------|------|
| Intent | `is_correct=0` 行を Ollama Qwen3.5:9b にバッチ問い合わせし、`construction` および `indexed_token` を更新する（`tokens`/`token_ids` への列復元はオーケストレーターの `_restore_columns()` が担う） |
| Requirements | 5.1, 5.2, 5.3, 5.4, 5.5, 5.6, 5.7, 5.8 |

**Responsibilities & Constraints**

- `is_correct=1` の行は LLM を呼ばず `is_fixed=0` を設定してスキップする（5.3）
- `is_correct=0` の行を BATCH_SIZE 行ごとにバッチ処理し、訂正後に `is_fixed=1` を設定する（5.1, 5.2）
- LLM へのプロンプトは `indexed_token`, `indexed_sentence_token`, `construction`, `sentence`, `verb` を含む（2.3）
- LLM の訂正レスポンスは `row_id, construction, indexed_token` の 3 列 CSV 形式（設計決定: research.md 参照）
- LLM から受け取った `indexed_token` 文字列を `dict[int, str]` に変換し DataFrame の `indexed_token` 列に格納する。`tokens`/`token_ids` への列復元はこのモジュールでは行わない（2.4 はオーケストレーターが担当）
- LLM パラメータはエラー検出モジュールと同一（5.6, 5.7）
- CSV パース失敗時: リトライ後に元の値を保持し `is_fixed=0`（5.8）

**Dependencies**

- Inbound: VerbConstructionCorrector — `correct(df)` を呼び出す (P0)
- External: httpx — Ollama REST API POST リクエスト (P0)
- External: Ollama API (`/api/chat`) — LLM 推論 (P0)
- External: `src/prompts/annotation_system_prompt.md` — 訂正プロンプト（流用）(P0)

**Contracts**: Service [x] / Batch [x]

##### Service Interface

```python
class LLMErrorCorrector(metaclass=ABCMeta):
    @abstractmethod
    def correct(self, df: pd.DataFrame) -> pd.DataFrame:
        """is_correct=0 の行を訂正し 'is_fixed' 列（int: 0 or 1）を追加した DataFrame を返す。

        Preconditions:
            df に 'is_correct', 'construction', 'indexed_token',
            'indexed_sentence_token', 'sentence', 'verb' 列が存在すること
        Postconditions:
            'is_fixed' 列が追加される
            is_correct=0 行の construction / indexed_token が更新される（成功時）
            tokens / token_ids への復元はオーケストレーターの _restore_columns() が唯一の担当
            is_correct=1 行は unchanged のまま is_fixed=0 が設定される
        """
        ...

    def __call__(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.correct(df)
```

##### Batch / Job Contract

- **Trigger**: VerbConstructionCorrector から `correct(df)` が呼ばれたとき
- **Input**: `is_correct=0` 行の DataFrame スライス（BATCH_SIZE 行）。各行に 0-based の `row_id`（0, 1, ..., N-1）を付与してプロンプトに含める
- **Output**: `row_id, construction, indexed_token` の 3 列 CSV
  - `row_id`: バッチ内 0-based 連番（0, 1, ..., N-1）。行対応の検証に使用する
  - `construction`: 訂正済み構文タグ文字列
  - `indexed_token`: `{token_id: token, ...}` 形式の Python 辞書表現（例: `{1: 'see', 2: 'him', 3: 'break'}`）
- **Row Mapping**: LLM は受信した行を `row_id` 付きで返す。実装側は `row_id` をキーにソートして positional mapping を行い、元の DataFrame インデックスと対応付ける。`row_id` が連番でない・欠損・重複している場合はパース失敗として扱う
- **Idempotency**: LLM は確率的。同一入力に対して同一出力は保証しない
- **Recovery**: CSV パース失敗または `row_id` 不整合時は最大 `max_retries` 回リトライ。超過時はバッチ全行の元の値を保持し `is_fixed=0` とする

**Implementation Notes**

- `OllamaCorrectionConfig` データクラス（url, model, temperature, top_p, top_k, min_p, presence_penalty, repetition_penalty, max_retries, timeout, batch_size, system_prompt_path）を受け取る具体クラス `OllamaLLMErrorCorrector` として実装
- `_parse_correction_csv(raw: str, n_expected: int) -> pd.DataFrame | None`: `_parse_csv_output` パターン（evaluate_llm.py 参照）を踏襲。必須列 `{"row_id", "construction", "indexed_token"}` と行数を検証する。さらに `row_id` が `list(range(n_expected))` と一致するか確認し、不一致の場合は `None` を返す。一致時は `row_id` でソートしてから DataFrame を返すことで、LLM が行を並べ替えて返した場合にも正しい positional mapping を保証する
- `indexed_token` の dict パース: LLM が返した文字列を `ast.literal_eval(row["indexed_token"])` で `dict[int, str]` に変換し DataFrame の `indexed_token` 列に格納する。これは LEC の責務であり、`tokens`/`token_ids` への列復元は行わない。変換失敗時はその行を `is_fixed=0` フォールバックとする
- Risks: LLM が indexed_token を Python 辞書でなく JSON 形式（`{"1": "see"}`）で返した場合、キーが文字列になる。`{int(k): v for k, v in d.items()}` で正規化する

---

## データモデル

### 内部 DataFrame スキーマ

各処理ステップで DataFrame に追加される列を示す。

| 列名 | 型 | 追加タイミング | 出力に含まれるか |
|------|----|--------------|----------------|
| verb | str | 入力 | Yes |
| construction | str | 入力（訂正で上書き可能） | Yes |
| tokens | str (CSV 表現) | 入力（訂正で上書き可能） | Yes |
| token_ids | str (CSV 表現) | 入力（訂正で上書き可能） | Yes |
| sentence | str | 入力 | Yes |
| sentence_tokens | str (CSV 表現) | 入力 | Yes |
| sentence_token_ids | str (CSV 表現) | 入力 | Yes |
| txt_file | str | 入力 | Yes |
| indexed_token | dict[int, str] | 前処理 | **No**（内部のみ） |
| indexed_sentence_token | dict[int, str] | 前処理 | **No**（内部のみ） |
| _is_rule_error | bool | RuleBasedDetector | **No**（内部のみ） |
| is_correct | int (0 or 1) | LLMErrorDetector | Yes |
| is_fixed | int (0 or 1) | LLMErrorCorrector | Yes |

### construction パーサーのドメインモデル

**有効な base_element の集合**:

```
VALID_BASE_ELEMENTS = {"v", "vcop", "obj", "comp", "obl", "compound:prt"}
VERB_TYPE_ELEMENTS = {"v", "vcop"}        # syntactic_structure の先頭要素
VERB_ARG_ELEMENTS  = {"obj", "comp", "obl"}  # 引数カウント対象（compound:prt を除く）
COMP_AUX_TAGS      = {"bare-inf", "-ing", "-ed", "to-inf", "that"}
```

**入力形式**: construction 列は syntactic structure のみを格納する（`{verb}_` prefix は含まない）。verb は別列 `verb` に存在する。

**分割アルゴリズム**: ブラケット深度トラッキング（詳細は research.md）。construction 列の値を直接パース対象とする。

```
入力: "v-obj-comp[bare-inf]"
出力: ["v", "obj", "comp[bare-inf]"]

入力: "v-compound:prt[up]"
出力: ["v", "compound:prt[up]"]

入力: "v-obl[to]-obl[for]"
出力: ["v", "obl[to]", "obl[for]"]
```

**無効判定ルール**:

| チェック | 条件 | 対応要件 |
|---------|------|---------|
| 先頭要素 | base_element ∉ `{v, vcop}` | 3.1 |
| 引数要素 | base_element ∉ `VALID_BASE_ELEMENTS` | 3.1 |
| 引数数 | `VERB_ARG_ELEMENTS` に属する要素の数 ≥ 3 | 3.2 |
| comp 補助タグ | `comp` の aux_tag ∉ `COMP_AUX_TAGS`（aux_tag が存在する場合） | 3.5 |
| obl/compound:prt 補助タグ | aux_tag が `COMP_AUX_TAGS` に含まれる、または `^[a-z]+$` に非マッチ | 3.5 |

### LLM レスポンス形式

**検出モジュール（LLMErrorDetector）**:

```json
{"results": [1, 0, 1, 1, 0]}
```

- `results`: バッチ行数と同一長の整数リスト（0 または 1 のみ）

**訂正モジュール（LLMErrorCorrector）**:

```csv
row_id,construction,indexed_token
0,v-obj-comp[bare-inf],"{1: 'see', 2: 'him', 3: 'break'}"
1,v-obl[to],"{1: 'talk', 2: 'to'}"
```

- `row_id`: バッチ内 0-based 連番（0, 1, ..., N-1）。行対応の検証・並べ替えに使用する
- `construction`: 訂正済み構文タグ文字列
- `indexed_token`: Python 辞書リテラル形式（`ast.literal_eval` でパース可能）

---

## エラーハンドリング

### エラー戦略

**Fail Fast（入力バリデーション）**: 必須列の不足は処理開始前に `ValueError` で即座に中断する（1.5）。

**Graceful Degradation（LLM 呼び出し失敗）**: リトライ後も失敗したバッチは、データ破損を防ぐ保守的フォールバックを適用する。

### エラーカテゴリと対応

| エラー種別 | 条件 | 対応 |
|----------|------|------|
| 入力 CSV の列不足 | 必須列が存在しない | `ValueError` で処理中断（1.5） |
| LLM 検出パース失敗（全リトライ消費） | JSON 形式が不正、長さ/値域エラー | バッチ全行を `is_correct=0`（保守的） |
| LLM 訂正パース失敗（全リトライ消費） | CSV 形式が不正、列不足、行数不一致 | バッチ全行を `is_fixed=0`（元の値保持） |
| `row_id` 不整合 | 連番でない・欠損・重複・範囲外（0〜N-1 以外） | パース失敗として扱いリトライ。超過時はバッチ全行を `is_fixed=0` |
| `indexed_token` の `ast.literal_eval` 失敗 | LLM が JSON 形式で返した場合など | キーを `int()` キャスト後に再試行、失敗時は行単位で `is_fixed=0` |
| Ollama 接続エラー | httpx 例外 | 例外をそのまま上位に伝播（`raise_for_status()` 使用） |

### 進捗ログ

各ステップで標準出力に進捗情報を出力する（6.5）:

```
[1/3] Rule-based detection: 12 errors detected out of 150 rows
[2/3] LLM error detection: processing batch 1/28...
[2/3] LLM error detection: 45 out of 138 rows marked as is_correct=0
[3/3] LLM error correction: processing batch 1/12...
[3/3] LLM error correction: 57 rows corrected. Skipped: 0 rows (parse error)
Done: 150 rows saved to output.csv
```

---

## テスト戦略

### ユニットテスト

- **construction パーサー**: `_split_syntax_elements()` の正常系・エッジケース（`[bare-inf]`, `[to-inf]`, `compound:prt[up]`, 不正 bracket）
- **ルールベース検出ロジック**: `WhitelistRuleBasedDetector._is_invalid()` の各無効判定ルール（ホワイトリスト違反、引数カウント、補助タグ形式）
- **indexed_token 生成・復元**: `_build_indexed_columns()` / `_restore_columns()` の round-trip テスト
- **LLM レスポンスパーサー**: `_parse_json_results()` / `_parse_correction_csv()` の正常形式・コードブロック形式・不正形式

### インテグレーションテスト

- **RuleBasedDetector**: サンプル DataFrame を入力し、`_is_rule_error` 列の値とルール適用結果を検証
- **LLMErrorDetector（httpx モック使用）**: モック Ollama が正常 JSON / 不正 JSON を返す各ケースで `is_correct` 列の値を検証
- **LLMErrorCorrector（httpx モック使用）**: モック Ollama が正常 CSV / 不正 CSV を返す各ケースで `construction`, `tokens`, `token_ids`, `is_fixed` の値を検証
- **VerbConstructionCorrector E2E**: サンプル CSV を入力として実行し、出力 CSV の列構成・行数・is_correct / is_fixed 値を検証（Ollama 呼び出しはモック）

### パフォーマンス

- バッチ処理: 1 バッチあたり `BATCH_SIZE`（デフォルト 5）行。大規模 CSV（1000 行超）での処理時間は Ollama 推論速度に依存するため、BATCH_SIZE の調整でスループットを制御できる
- リトライ上限: `max_retries` でリトライ数を制御し、無限ループを防止する

---

## ファイル配置

```
src/vsf_freq_counter/pipeline/
├── verb_construction_corrector.py          ← VerbConstructionCorrector（抽象 + 具体 + main）
└── verb_construction_correction_modules/
    ├── __init__.py
    ├── rule_based_detector.py              ← RuleBasedDetector（抽象 + 具体）
    ├── llm_error_detector.py               ← LLMErrorDetector（抽象 + 具体）, OllamaDetectionConfig
    └── llm_error_corrector.py              ← LLMErrorCorrector（抽象 + 具体）, OllamaCorrectionConfig

src/prompts/
└── error_detection_system_prompt.md       ← LLMErrorDetector 専用プロンプト（新規）
    # annotation_system_prompt.md は LLMErrorCorrector で流用
```

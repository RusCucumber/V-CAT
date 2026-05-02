# 実装ギャップ分析: ollama-verb-error-correction

## 1. 現状調査

### 既存資産

#### 再利用可能なコンポーネント

| コンポーネント | 場所 | 本機能への貢献 |
|---|---|---|
| `httpx` | `pyproject.toml` 依存関係 + `evaluate_llm.py` | Ollama REST API 呼び出しの実装例として利用可能 |
| `pandas` | `pyproject.toml` 依存関係 | CSV 読み書き・DataFrame 操作 |
| `int_safe_literal_list_eval` / `str_safe_literal_list_eval` | `src/vsf_freq_counter/common/eval.py` | CSV の `tokens`（list[str]）・`token_ids`（list[int]）列のパースに直接利用可能 |
| `annotation_system_prompt.md` | `src/prompts/` | 訂正モジュールのシステムプロンプトとして流用可能（エラー検出専用プロンプトは新規作成が必要） |
| `evaluate_llm.py` | `scripts/val_eval_dataset_for_llm_cleaning/` | Ollama バッチ呼び出し・CSV パース・リトライロジックのリファレンス実装 |

#### アーキテクチャパターン

- **抽象クラス + 具体クラス**（ABCMeta）: `MultiFileVSFProcessor`、`VSFStringConstructor` 等で確立済み
- **`@property` によるコンポーネントアクセス**: オーケストレーター（`BasicMultiFileVSFProcessor`）がサブコンポーネントを `@property` 経由で保持する設計
- **サブモジュールディレクトリ**: `vsf_constructor_modules/` が先例。新機能の `verb_construction_correction_modules/` も同パターンで配置
- **絶対インポート**: `from vsf_freq_counter.pipeline.xxx import ...`
- **`__call__` エイリアス**: 主要メソッドを `__call__` でラップするcallable設計

### 統合インターフェース

- **Ollama API**: `httpx.post(f"{ollama_url}/api/chat", json=payload, timeout=300.0)` で呼び出し（`evaluate_llm.py` 参照）
- **CSV フォーマット**: `pandas.read_csv` / `DataFrame.to_csv` で処理。`tokens` / `token_ids` 列は文字列リスト表現（`"['tok1', 'tok2']"`）のため `common/eval.py` で安全評価

---

## 2. 要件フィージビリティ分析

### 技術的ニーズ一覧

| 要件 | 技術的ニーズ | 現状 | ギャップ |
|---|---|---|---|
| 要件1: CSV 入出力 | pandas CSV 読み書き・列バリデーション | pandas 導入済み | **なし**（パターン確立） |
| 要件2: indexed カラム生成 | tokens+token_ids → dict 変換、復元 | `eval.py` でリストパース可能 | **軽微**: dict変換ロジックの新規実装が必要 |
| 要件3: ルールベース検出 | construction 文字列パース・ホワイトリスト照合・引数カウント | 既存ロジックなし | **Missing**: 新規実装が必要 |
| 要件4: LLM エラー検出 | Ollama バッチ呼び出し・is_correct のみ返却・プロンプト管理 | `evaluate_llm.py` に近似実装あり | **Missing**: 検出専用プロンプトと binary-only レスポンスパーサーが未存在 |
| 要件5: LLM エラー訂正 | Ollama バッチ呼び出し・CSV形式レスポンスパース | `evaluate_llm.py` に近似実装あり | **Partial**: 既存実装を参考に新規モジュールとして作成 |
| 要件6: モジュール配置 | `verb_construction_correction_modules/` ディレクトリ | `vsf_constructor_modules/` が先例 | **なし**（パターン確立） |

### 複雑性シグナル

- **ルールベース検出**（要件3）: 文字列パースのアルゴリズムロジック。construction タグの文法が明確に定義されているため難易度は低い
- **LLM エラー検出**（要件4）: binary レスポンス（0/1 のみ）のパースは CSV 全体より単純だが、バッチ単位でのレスポンス対応（行数と結果の整合性）に注意が必要
- **LLM エラー訂正**（要件5）: `evaluate_llm.py` の CSV パースロジックを参考にできるが、indexed カラムを使ったプロンプト構築と、レスポンスからの tokens/token_ids 復元が新規
- **indexed カラム**（要件2）: 訂正後の LLM レスポンス（indexed 形式）を元の列形式（list[str], list[int]）へ復元する変換が必要

### 注意すべき制約

- `compound:prt` は construction 文字列内でコロンを含む（`compound:prt[up]` のように）。ホワイトリスト照合では単純な `-` 区切りでは不十分であり、`:` を含む要素のパースが必要。**（要件3実装時に要注意）**
- Ollama API の `think: false` オプションは Qwen3.5:9b で有効（`evaluate_llm.py` で確認済み）

---

## 3. 実装アプローチの選択肢

### Option A: 既存コンポーネントの拡張

`evaluate_llm.py` を直接拡張してルールベース検出・LLM 検出・訂正をスクリプト内に追加する。

**Trade-offs**:
- ✅ 既存実装を流用、最小変更
- ❌ `scripts/` 配下はメインパッケージ外であり、要件6の配置（`src/vsf_freq_counter/pipeline/`）を満たさない
- ❌ テスト・型チェックの適用範囲が限定される

**→ 要件を満たさないため不採用**

---

### Option B: 新規コンポーネント群の作成（推奨）

要件6で指定されたディレクトリに新規ファイルを作成。`evaluate_llm.py` のロジックを参考にしつつ、既存パッケージパターン（ABCMeta、`@property`）に準拠した独立コンポーネントとして実装する。

**新規作成対象**:

```
src/vsf_freq_counter/pipeline/
├── verb_construction_corrector.py         ← オーケストレーター
└── verb_construction_correction_modules/
    ├── __init__.py
    ├── rule_based_detector.py              ← 要件3
    ├── llm_error_detector.py               ← 要件4
    └── llm_error_corrector.py              ← 要件5

src/prompts/
└── error_detection_system_prompt.md       ← 要件4専用プロンプト（新規）
    # annotation_system_prompt.md は要件5の訂正モジュールで流用
```

**既存資産の流用**:
- `common/eval.py`: `str_safe_literal_list_eval` / `int_safe_literal_list_eval` で tokens/token_ids をパース
- `httpx`: Ollama API 呼び出し
- `annotation_system_prompt.md`: 訂正モジュール（要件5）のシステムプロンプト

**Trade-offs**:
- ✅ 要件6の配置仕様を完全に満たす
- ✅ ABCMeta パターンに準拠し、テスト・型チェック適用が容易
- ✅ `evaluate_llm.py` の知見を参考にしつつ独立して設計可能
- ❌ 新規ファイル数が多い（5〜6ファイル）

---

### Option C: ハイブリッドアプローチ

`evaluate_llm.py` から共通 Ollama クライアントロジックを `common/` に切り出し、新規モジュールが利用する。

**Trade-offs**:
- ✅ Ollama 呼び出しの重複排除
- ❌ `evaluate_llm.py` のリファクタリングが伴い、スコープ外の変更が発生
- ❌ `evaluate_llm.py` は `scripts/` のスタンドアローン設計のためリファクタリングコストが大きい

**→ スコープ拡大リスクのため現時点では保留**

---

## 4. 実装複雑性とリスク

| 項目 | 評価 | 根拠 |
|---|---|---|
| **工数** | **M（3〜7日）** | ルールベース(S)・LLM検出(S-M)・LLM訂正(M)・オーケストレーター(S)の合算 |
| **リスク** | **低〜中** | httpx/pandas/パターンは確立済み。不確実性はLLMレスポンスのパース堅牢性（特に検出モジュールの binary レスポンス）と indexed カラム復元ロジック |

---

## 5. 設計フェーズへの推奨事項

### 推奨アプローチ
**Option B（新規コンポーネント群の作成）** を採用。

### 設計フェーズで決定すべき事項

1. **エラー検出プロンプトの設計**: 要件4では LLM に is_correct（0/1）のみを返させる。JSON 形式（`{"results": [1, 0, 1, ...]}`）か行番号付きリストか、バッチ対応しやすい出力形式の設計が必要
2. **indexed カラム復元ロジック**: 訂正モジュール（要件5）では LLM が indexed 形式で返したトークン情報を、元の `tokens`（list[str]）/ `token_ids`（list[int]）列へ変換する方法の設計が必要
3. **construction 文字列パーサーの設計**: `compound:prt[prep]` を含む construction タグを正確にパースするためのトークナイズロジック（要件3）
4. **バッチ境界のエラーハンドリング**: バッチ内の一部行でパースエラーが発生した場合の挙動（バッチ全体リトライ vs 行単位フォールバック）

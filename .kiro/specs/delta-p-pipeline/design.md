# テクニカルデザイン: delta-p-pipeline

## 概要

本フィーチャーは VSF Freq Counter パイプラインに **Delta P（ΔP）連想強度計算モジュール**を追加するものである。`VerbConstructionAssociationMeasureCalculator` 抽象クラスと、その具体実装 `DeltaPCalculator` を新規ファイル `verb_construction_association_calculator.py` に定義し、`BasicMultiFileVSFProcessor` がフォルダ処理・ファイル処理を完了した時点で自動的に freq_table へ `delta_p` 列を付与する。

**対象ユーザー**: 第二言語習得（SLA）研究者。`BasicMultiFileVSFProcessor.process_folder` / `process_files` を呼ぶだけで、動詞と verb construction の間の連想強度（ΔP）が付与された freq_table を直接利用できる。

**変更範囲**: 新規モジュール1ファイルの追加と、既存5ファイル（`multi_file_vsf_processor.py`, `pipeline/__init__.py`, `notebook.py`, `01_build_token_table.py`, `test_multi_file_vsf_processor.py`）の限定的な修正。外部依存・インフラ変更なし。

---

### Goals

- `VerbConstructionAssociationMeasureCalculator` 抽象インターフェースを ABCMeta パターンで定義する。
- TAALES（Kyle et al. 2018）準拠の `ΔP(c|v)` を `DeltaPCalculator` として実装する。
- `BasicMultiFileVSFProcessor` を `association_calculator` 必須引数で拡張し、パイプライン末尾で自動適用する。
- 全呼び出し元（`notebook.py`, `scripts`, `tests`）を更新して既存機能を維持する。

### Non-Goals

- `ΔP(v|c)`（construction → verb 方向）の計算は本フィーチャーのスコープ外。
- marimo GUI での `delta_p` 列の専用 UI 表示は対象外。
- `delta_p` 列の正規化・スケーリングは行わない。

---

## 要件トレーサビリティ

| 要件 | サマリー | コンポーネント | インターフェース | フロー |
|------|----------|----------------|-----------------|--------|
| 1.1 | `calculate(df) -> df` 抽象メソッド | VerbConstructionAssociationMeasureCalculator | Service Interface | — |
| 1.2 | ABCMeta 使用 | VerbConstructionAssociationMeasureCalculator | — | — |
| 1.3 | ファイルパス: `pipeline/verb_construction_association_calculator.py` | VerbConstructionAssociationMeasureCalculator | — | — |
| 1.4 | `__call__` エイリアス公開 | VerbConstructionAssociationMeasureCalculator | Service Interface | — |
| 2.1 | 必要列を含む DataFrame を受け取り `delta_p` 列付きで返す | DeltaPCalculator | Service Interface | ΔP 計算フロー |
| 2.2 | `ΔP(c|v) = P(c|v) − P(c|¬v)` の計算式 | DeltaPCalculator | Service Interface | ΔP 計算フロー |
| 2.3 | `delta_p` 値域 `[-1.0, 1.0]` | DeltaPCalculator | — | — |
| 2.4 | ゼロ除算 → `NaN` 代入 | DeltaPCalculator | — | ΔP 計算フロー |
| 2.5 | `VerbConstructionAssociationMeasureCalculator` の具体サブクラス | DeltaPCalculator | — | — |
| 2.6 | 入力 DataFrame を変更しない | DeltaPCalculator | — | — |
| 3.1 | `MultiFileVSFProcessor` に `association_calculator` 抽象プロパティ追加 | MultiFileVSFProcessor | Service Interface | — |
| 3.2 | `BasicMultiFileVSFProcessor.__init__` に `association_calculator` 必須引数 | BasicMultiFileVSFProcessor | Service Interface | — |
| 3.3 | `process_folder` / `process_files` で `association_calculator.calculate` を自動適用 | BasicMultiFileVSFProcessor | — | パイプライン統合フロー |
| 3.4 | `freq_table_summarizer.summarize` 完了後に適用 | BasicMultiFileVSFProcessor | — | パイプライン統合フロー |
| 3.5 | 例外をラップせず伝播 | BasicMultiFileVSFProcessor | — | — |
| 4.1 | `__init__.py` の `__all__` に追記 | pipeline/__init__.py | — | — |
| 4.2 | `__init__.py` のインポート追加 | pipeline/__init__.py | — | — |
| 4.3 | `notebook.py` の `BasicMultiFileVSFProcessor` 呼び出しを更新 | notebook.py | — | — |
| 4.4 | `01_build_token_table.py` の呼び出しを更新 | 01_build_token_table.py | — | — |
| 4.5 | テストの `_build_processor` ヘルパーを更新 | test_multi_file_vsf_processor.py | — | — |
| 5.1 | 全関数・メソッドに型ヒント（mypy 準拠） | verb_construction_association_calculator.py | — | — |
| 5.2 | ruff check / format 通過 | verb_construction_association_calculator.py | — | — |
| 5.3 | 必要列欠損時に `KeyError` または `ValueError` を発生 | DeltaPCalculator | — | — |

---

## アーキテクチャ

### 既存アーキテクチャ分析

`BasicMultiFileVSFProcessor` は ABCMeta ベースの抽象クラス `MultiFileVSFProcessor` の具体実装であり、5つの依存コンポーネント（`DocumentLoader`, `VSFConstructor`, `VerbConstructionTokenTableBuilder`, `VSFFrequencyTableMaker`, `VSFFrequencyTableSummarizer`）をコンストラクタインジェクションで受け取る。パイプライン処理は `_process_txt_files` 内部メソッドに集約されており、`freq_table_summarizer.summarize_vsf_frequency_table` の返り値が最終的な `freq_table` として呼び出し元に返される。

本フィーチャーはこの構造を変えず、summarizer 呼び出しの直後に `association_calculator.calculate` を適用する点のみを変更する。

### アーキテクチャパターン & 境界マップ

```mermaid
graph TB
    subgraph pipeline_module[pipeline モジュール]
        MFVPAbs[MultiFileVSFProcessor 抽象]
        BMFVP[BasicMultiFileVSFProcessor 具体]
        CalcAbs[VerbConstructionAssociationMeasureCalculator 抽象]
        DeltaP[DeltaPCalculator 具体]
    end

    subgraph callers[呼び出し元]
        Notebook[notebook.py]
        Script[01_build_token_table.py]
        Tests[test_multi_file_vsf_processor.py]
    end

    BMFVP -->|継承| MFVPAbs
    DeltaP -->|継承| CalcAbs
    MFVPAbs -->|抽象プロパティ association_calculator| CalcAbs
    BMFVP -->|コンストラクタインジェクション| CalcAbs
    Notebook -->|DeltaPCalculator を注入| BMFVP
    Script -->|DeltaPCalculator を注入| BMFVP
    Tests -->|MagicMock を注入| BMFVP
```

**アーキテクチャ統合**:
- 採用パターン: 既存 ABCMeta ベース抽象クラス駆動設計（プロジェクト標準）
- 責務分離: 連想強度計算を独立した `VerbConstructionAssociationMeasureCalculator` 境界に閉じ込め、将来的な指標（MI, t-score 等）への差し替えを保証
- 既存パターン維持: コンストラクタインジェクション、`@property @abstractmethod`、`__call__` エイリアス
- ステアリング準拠: 抽象クラスを同一ファイルに先行定義し、具体実装を同ファイルに並置

### テクノロジースタック

| レイヤー | 選択 / バージョン | 本フィーチャーでの役割 | 備考 |
|----------|-------------------|-----------------------|------|
| バックエンド | Python 3.11.9 | 型ヒント、ABCMeta | .python-version でピン留め済み |
| データ処理 | pandas 2.3+ | freq_table の列演算・コピー | 既存依存 |
| コード品質 | Ruff (line-length=119, py311) | lint + format | 既存 CI 設定に準拠 |
| 型チェック | mypy 1.16+ (ignore_missing_imports=true) | 型安全性検証 | 既存設定に準拠 |

---

## システムフロー

### ΔP 計算フロー（`DeltaPCalculator.calculate` 内部）

```mermaid
flowchart TD
    A[calculate 呼び出し] --> B{必要列が存在するか}
    B -->|No| C[KeyError / ValueError を発生]
    B -->|Yes| D[N = sum of verb_construction_frequency を計算]
    D --> E[P_cv = verb_construction_frequency / verb_frequency を計算]
    E --> F{N == verb_frequency の行があるか}
    F -->|Yes の行| G[P_cnv = NaN を代入]
    F -->|No の行| H[P_cnv = construction_frequency - verb_construction_frequency / N - verb_frequency を計算]
    G --> I[delta_p = P_cv - P_cnv を計算 NaN 行は NaN のまま]
    H --> I
    I --> J[入力 DataFrame のコピーに delta_p 列を追加して返す]
```

### パイプライン統合フロー

```mermaid
sequenceDiagram
    participant Client as 呼び出し元
    participant BMFVP as BasicMultiFileVSFProcessor
    participant Summarizer as freq_table_summarizer
    participant Calc as association_calculator

    Client->>BMFVP: process_folder / process_files
    Note over BMFVP: ファイルループ・token_table 構築
    BMFVP->>Summarizer: summarize_vsf_frequency_table(freq_dfs)
    Summarizer-->>BMFVP: freq_table（verb_frequency 等含む）
    BMFVP->>Calc: calculate(freq_table)
    Calc-->>BMFVP: freq_table_with_delta_p
    BMFVP-->>Client: (token_table, freq_table_with_delta_p)
```

---

## コンポーネントとインターフェース

### コンポーネントサマリー

| コンポーネント | レイヤー | 概要 | 要件カバレッジ | 主要依存 (優先度) | 契約種別 |
|----------------|----------|------|----------------|-------------------|----------|
| VerbConstructionAssociationMeasureCalculator | pipeline (abstract) | 連想強度計算の抽象インターフェース | 1.1, 1.2, 1.3, 1.4 | — | Service |
| DeltaPCalculator | pipeline (concrete) | TAALES 準拠 ΔP(c\|v) の具体実装 | 2.1–2.6, 5.1–5.3 | pandas (P0) | Service |
| MultiFileVSFProcessor (変更) | pipeline (abstract) | `association_calculator` 抽象プロパティ追加 | 3.1 | VerbConstructionAssociationMeasureCalculator (P0) | Service |
| BasicMultiFileVSFProcessor (変更) | pipeline (concrete) | `association_calculator` 引数追加 + 自動適用 | 3.2–3.5 | DeltaPCalculator (P0) | Service |

---

### Pipeline 抽象レイヤー

#### VerbConstructionAssociationMeasureCalculator

| フィールド | 詳細 |
|-----------|------|
| Intent | 動詞と verb construction の連想強度計算の抽象インターフェースを定義する |
| Requirements | 1.1, 1.2, 1.3, 1.4 |

**責務 & 制約**
- `calculate` 抽象メソッドを通じて、freq_table を受け取り `delta_p`（またはその他の連想強度指標）列を追加した DataFrame を返す契約を定義する。
- `__call__` を `calculate` のエイリアスとして公開する（非抽象メソッドとして実装）。
- ABCMeta により直接インスタンス化を禁止する。

**依存関係**
- 外部: pandas 2.3+ — DataFrame 型のアノテーションに使用 (P1)

**契約**: Service [x]

##### サービスインターフェース
```python
class VerbConstructionAssociationMeasureCalculator(metaclass=ABCMeta):
    @abstractmethod
    def calculate(self, freq_table: pd.DataFrame) -> pd.DataFrame:
        raise NotImplementedError

    def __call__(self, freq_table: pd.DataFrame) -> pd.DataFrame:
        return self.calculate(freq_table)
```

- **事前条件**: `freq_table` は `pd.DataFrame` 型であること。
- **事後条件**: 返り値は `pd.DataFrame` であり、連想強度指標列が1列以上追加されていること。入力 `freq_table` は変更されないこと。
- **不変条件**: 抽象メソッドが実装されない限り、具体クラスのインスタンス化は TypeError で失敗する。

---

#### DeltaPCalculator

| フィールド | 詳細 |
|-----------|------|
| Intent | TAALES (Kyle et al. 2018) 準拠の ΔP(c\|v) を計算し `delta_p` 列を返す |
| Requirements | 2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 5.1, 5.2, 5.3 |

**責務 & 制約**
- `freq_table` の `verb_construction_frequency`, `verb_frequency`, `construction_frequency` 列から `delta_p` を計算する。
- 入力 DataFrame を変更せず、コピーまたは新規 DataFrame として `delta_p` 列を付加して返す。
- `verb_frequency == N` となる行は `delta_p = NaN` とし、例外を発生させない。
- 必要列が欠損している場合は `KeyError` または `ValueError` を発生させる。

**依存関係**
- 継承: VerbConstructionAssociationMeasureCalculator (P0)
- 外部: pandas 2.3+ — ベクトル演算・`where` による NaN 代入 (P0)

**契約**: Service [x]

##### サービスインターフェース
```python
class DeltaPCalculator(VerbConstructionAssociationMeasureCalculator):
    def calculate(self, freq_table: pd.DataFrame) -> pd.DataFrame:
        ...
```

> **注**: `__call__` は基底クラス `VerbConstructionAssociationMeasureCalculator` が非抽象メソッドとして提供するため、具体サブクラスでの再宣言は不要（既存の `BasicVerbConstructionTokenTableBuilder` 等と同じパターン）。

- **事前条件**:
  - `freq_table` に `verb_construction_frequency`, `verb_frequency`, `construction_frequency` 列が存在すること。
- **事後条件**:
  - 返り値に `delta_p: float` 列が追加されていること。
  - `delta_p` の値域は `[-1.0, 1.0]` または `NaN`（ゼロ除算行のみ）。
  - 入力 `freq_table` の既存列・MultiIndex は変更されない。
- **不変条件**: `N = sum(verb_construction_frequency)` は `calculate` の呼び出し全体を通じて一定。

**実装ノート**
- 統合: `BasicMultiFileVSFProcessor._process_txt_files` から `association_calculator.calculate(freq_table)` として呼ばれる。
- バリデーション: `calculate` の先頭で必要列の存在確認を行い、欠損時は `ValueError` を発生させる。
- リスク: pandas の `where` を使った NaN 代入では、float 列の dtype が `float64` に変換される点に注意。既存のテストで `dtype` を厳密検証していないため影響は軽微。

---

### Pipeline 具体レイヤー

#### MultiFileVSFProcessor（変更: 抽象プロパティ追加）

**変更内容**:
- `association_calculator` を `@property @abstractmethod` として追加する。

```python
@property
@abstractmethod
def association_calculator(self) -> VerbConstructionAssociationMeasureCalculator:
    raise NotImplementedError
```

- 既存の5プロパティ（`document_loader`, `vsf_constructor`, `token_table_builder`, `freq_table_maker`, `freq_table_summarizer`）と同じパターンに従う。

#### BasicMultiFileVSFProcessor（変更: 引数追加 + 適用）

**`__init__` シグネチャ変更**:
```python
def __init__(
    self,
    document_loader: DocumentLoader,
    vsf_constructor: VSFConstructor,
    token_table_builder: VerbConstructionTokenTableBuilder,
    freq_table_maker: VSFFrequencyTableMaker,
    freq_table_summarizer: VSFFrequencyTableSummarizer,
    association_calculator: VerbConstructionAssociationMeasureCalculator,
) -> None:
```

**`@property association_calculator` 追加**:

既存の5プロパティ（`document_loader` 等）と同じパターンで、抽象プロパティを具体実装する。

```python
@property
def association_calculator(self) -> VerbConstructionAssociationMeasureCalculator:
    return self._association_calculator
```

**`_process_txt_files` 変更箇所**:

変更前（現状の末尾2行）:
```python
freq_table = self._freq_table_summarizer.summarize_vsf_frequency_table(freq_dfs)
return token_table, freq_table
```

変更後:
```python
freq_table = self._freq_table_summarizer.summarize_vsf_frequency_table(freq_dfs)
freq_table = self._association_calculator.calculate(freq_table)
return token_table, freq_table
```

**実装ノート**
- 統合: `association_calculator.calculate` の呼び出しは summarizer 完了の直後、`return` の直前に配置する（要件3.4）。
- バリデーション: 例外はラップせず上位へ伝播する（要件3.5）。
- リスク: `association_calculator` が `None` になるケースはなし（型安全、必須引数のため）。

---

### 呼び出し元の更新（変更ファイル一覧）

以下のファイルは `BasicMultiFileVSFProcessor` の新しい `association_calculator` 必須引数への対応として変更が必要。

| ファイル | 変更内容 |
|----------|----------|
| `src/vsf_freq_counter/pipeline/__init__.py` | `VerbConstructionAssociationMeasureCalculator`, `DeltaPCalculator` のインポートと `__all__` 追記 (要件4.1, 4.2) |
| `src/notebook.py` | `load_pipeline()` 内の `BasicMultiFileVSFProcessor(...)` に `association_calculator=DeltaPCalculator()` を追加 (要件4.3) |
| `scripts/build_llm_dataset/01_build_token_table.py` | `BasicMultiFileVSFProcessor(...)` に `association_calculator=DeltaPCalculator()` を追加 (要件4.4) |
| `tests/test_multi_file_vsf_processor.py` | `_build_processor()` ヘルパーに `association_calculator=MagicMock()` を追加。2箇所のインライン実装も `_build_processor()` に統合。抽象メソッド検証テストに `association_calculator` を追加 (要件4.5) |

---

## データモデル

### 入力 freq_table スキーマ（`DeltaPCalculator.calculate` への入力）

`BasicVSFFrequencyTableSummarizer.summarize_vsf_frequency_table` の出力 DataFrame:

| 属性 | 型 | 説明 |
|------|----|------|
| MultiIndex[0]: verb | str | 動詞原形 |
| MultiIndex[1]: construction | str | verb construction 文字列 |
| MultiIndex[2]: verb_construction | str | `{verb}_{construction}` 形式の複合キー |
| verb_frequency | int | 当該動詞の全テーブル内出現総数 |
| construction_frequency | int | 当該 construction の全テーブル内出現総数 |
| verb_construction_frequency | int | (verb, construction) ペアの出現総数 |
| normalized_verb_frequency | float | verb_frequency の正規化値 |
| normalized_construction_frequency | float | construction_frequency の正規化値 |
| normalized_verb_construction_frequency | float | verb_construction_frequency の正規化値 |

### 出力 freq_table スキーマ（`DeltaPCalculator.calculate` の返り値）

入力と同一の MultiIndex + 全列を保持し、以下の1列を追加:

| 属性 | 型 | 値域 | 説明 |
|------|-----|------|------|
| delta_p | float | `[-1.0, 1.0]` または `NaN` | `ΔP(c\|v) = P(c\|v) − P(c\|¬v)` |

### Delta P 計算式

```
N   = sum(verb_construction_frequency)  # テーブル全体
P(c|v)  = verb_construction_frequency / verb_frequency
P(c|¬v) = (construction_frequency − verb_construction_frequency) / (N − verb_frequency)
          = NaN  (if N == verb_frequency)
ΔP(c|v) = P(c|v) − P(c|¬v)
```

---

## エラーハンドリング

### エラー戦略

本モジュールは「フェイルファスト」戦略を採用する。入力 DataFrame が契約（必要列の存在）を満たさない場合は即座に例外を発生させ、計算中のゼロ除算は `NaN` で安全に処理する。

### エラー種別と対応

| エラー種別 | 発生条件 | 対応 |
|------------|----------|------|
| `ValueError` | `calculate` に必要列（`verb_construction_frequency`, `verb_frequency`, `construction_frequency`）が欠損 | 欠損列名を含む説明的なメッセージで発生 |
| `NaN` 代入 | `verb_frequency == N` となる行（P(c\|¬v) 分母がゼロ） | 例外を発生させず `delta_p = NaN` を代入 |
| 任意の例外 | `association_calculator.calculate` 内のその他例外 | `BasicMultiFileVSFProcessor` はラップせず伝播（要件3.5） |

---

## テスト戦略

### 新規テストファイル: `tests/test_verb_construction_association_calculator.py`

**単体テスト（VerbConstructionAssociationMeasureCalculator）**:
- ABCMeta を metaclass として使用していることを確認
- 直接インスタンス化で `TypeError` が発生することを確認
- `calculate` が `__abstractmethods__` に含まれることを確認

**単体テスト（DeltaPCalculator）**:
- 正常入力で `delta_p` 列が追加された DataFrame が返されることを確認
- 計算値が `ΔP(c|v) = P(c|v) − P(c|¬v)` の式に従うことを確認（具体的な数値で検証）
- `verb_frequency == N` の行で `delta_p` が `NaN` であることを確認
- 入力 DataFrame が変更されないことを確認
- 必要列が欠損する場合に `ValueError` または `KeyError` が発生することを確認
- `__call__` が `calculate` と同じ結果を返すことを確認
- `VerbConstructionAssociationMeasureCalculator` のサブクラスであることを確認

### 既存テストファイル変更: `tests/test_multi_file_vsf_processor.py`

**修正テスト（MultiFileVSFProcessor 抽象メソッド検証）**:
- `test_multi_file_vsf_processor_abstract_properties`: `association_calculator` が `__abstractmethods__` に含まれることを追加検証

**修正ヘルパー（`_build_processor`）**:
- `association_calculator=MagicMock()` を追加
- `MagicMock().calculate.return_value` を summarized freq_df と同一 DataFrame に設定
- テスト中の2箇所のインライン `BasicMultiFileVSFProcessor` 実装を `_build_processor()` に統合

**統合テスト（BasicMultiFileVSFProcessor + DeltaPCalculator）**:
- `association_calculator.calculate` が `freq_table_summarizer.summarize` の後に呼ばれることを確認（`MagicMock` の呼び出し順検証）
- 実 `DeltaPCalculator` を注入した場合、`process_folder`（または `process_files`）の返り値 freq_table に `delta_p` 列が存在することを確認（end-to-end 出力値検証）

# ギャップ分析レポート: delta-p-pipeline

## 1. 現状調査

### 1-1. 既存ファイル・モジュール

| ファイル | 状態 | 備考 |
|---|---|---|
| `src/vsf_freq_counter/pipeline/verb_construction_association_calculator.py` | **空ファイル (1行)** | プレースホルダーとして存在。実装ゼロ |
| `src/vsf_freq_counter/pipeline/multi_file_vsf_processor.py` | 実装済み | `MultiFileVSFProcessor` (抽象) + `BasicMultiFileVSFProcessor` (具体) |
| `src/vsf_freq_counter/pipeline/__init__.py` | 実装済み | 現在5クラスペア をエクスポート |
| `tests/test_multi_file_vsf_processor.py` | 実装済み | 29テスト。`BasicMultiFileVSFProcessor` を3箇所で直接インスタンス化 |
| `tests/test_verb_construction_association_calculator.py` | **存在しない** | 新規作成が必要 |
| `src/notebook.py` | 実装済み | `load_pipeline()` 内でインスタンス化 (line 197) |
| `scripts/build_llm_dataset/01_build_token_table.py` | 実装済み | `main()` 内でインスタンス化 (line 29) |

### 1-2. freq_table の構造（統合の前提）

`BasicVSFFrequencyTableSummarizer.summarize_vsf_frequency_table` の出力:
- **MultiIndex**: `["verb", "construction", "verb_construction"]`
- **列**: `verb_frequency`, `construction_frequency`, `verb_construction_frequency`, `normalized_verb_frequency`, `normalized_construction_frequency`, `normalized_verb_construction_frequency`

Delta P 計算に必要な列はすべて存在する。

### 1-3. 既存アーキテクチャパターン

```python
# 抽象クラスパターン（プロジェクト標準）
class FooAbstract(metaclass=ABCMeta):
    @property
    @abstractmethod
    def dependency(self) -> DependencyType:
        raise NotImplementedError

    @abstractmethod
    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        raise NotImplementedError

class FooConcrete(FooAbstract):
    def __init__(self, dependency: DependencyType) -> None:
        self._dependency = dependency

    @property
    def dependency(self) -> DependencyType:
        return self._dependency

    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        ...

    def __call__(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.calculate(df)
```

---

## 2. 要件実現可能性分析

### 2-1. 要件 → 技術ニーズのマッピング

| 要件 | 必要な技術要素 | 状態 |
|---|---|---|
| 要件1: 抽象クラス `VerbConstructionAssociationMeasureCalculator` | ABCMeta + `@abstractmethod calculate` + `__call__` | **Missing** |
| 要件2: `DeltaPCalculator` (TAALES準拠 ΔP 計算) | pandas 演算 + ゼロ除算 NaN 処理 | **Missing** |
| 要件3: `MultiFileVSFProcessor.association_calculator` 抽象プロパティ追加 | 既存抽象クラスへのプロパティ追加 | **Missing** → 破壊的変更 |
| 要件3: `BasicMultiFileVSFProcessor` に `association_calculator` 統合 | `__init__` シグネチャ変更 + `_process_txt_files` 修正 | **Missing** → 破壊的変更 |
| 要件4: `__init__.py` エクスポート更新 | import 文 + `__all__` 追記 | **Missing** |
| 要件4: `notebook.py` 更新 | `DeltaPCalculator()` を `load_pipeline` に追加 | **Missing** |
| 要件4: `01_build_token_table.py` 更新 | `association_calculator` 引数追加 | **Missing** |
| 要件4: テスト更新 (3箇所のインスタンス化) | `_build_processor` + 2つのインライン箇所 | **Missing** |
| 要件5: 型安全性 / ruff 準拠 | mypy + ruff チェック | **Unknown** (空ファイルなので確認不可) |

### 2-2. 破壊的変更の影響範囲

`BasicMultiFileVSFProcessor.__init__` に `association_calculator` を追加することは **ポジションシフトを伴う破壊的変更** である。影響箇所：

```
tests/test_multi_file_vsf_processor.py
  - L105: _build_processor() 内のインスタンス化
  - L233: test_process_folder_raises_value_error_when_no_verbs_detected 内
  - L420: test_process_files_raises_value_error_when_no_verbs_detected 内

src/notebook.py
  - L197: load_pipeline() 内

scripts/build_llm_dataset/01_build_token_table.py
  - L29: main() 内

tests/test_multi_file_vsf_processor.py (抽象メソッドテスト)
  - L30-37: `MultiFileVSFProcessor.__abstractmethods__` を検証するテストに
            `association_calculator` を追加する必要がある
```

### 2-3. Delta P 計算式の確認

TAALES (Kyle et al. 2018) の Delta P は言語学で確立された指標：

```
ΔP(construction | verb) = P(c|v) − P(c|¬v)

  P(c|v)  = verb_construction_frequency / verb_frequency
  P(c|¬v) = (construction_frequency − verb_construction_frequency)
             / (N − verb_frequency)
  N       = verb_construction_frequency.sum() (テーブル全体の総頻度)
```

結果値域: `[−1.0, 1.0]`。ゼロ除算は `verb_frequency == N` のとき発生 → `NaN` で処理。

**Research Needed**: TAALES が ΔP(c|v)（verb→construction 方向）のみを使うか、ΔP(v|c)（construction→verb 方向）も使うかを PDF で確認すること。現要件は `delta_p` という単一列を指定しており、ひとまず verb→construction 方向として設計フェーズで確定させる。

---

## 3. 実装アプローチ選択肢

### Option A: `association_calculator` を必須引数として追加

`BasicMultiFileVSFProcessor.__init__` に `association_calculator` を **必須キーワード引数** として追加する。

- **変更ファイル**:
  - `verb_construction_association_calculator.py` (新規実装)
  - `multi_file_vsf_processor.py` (抽象 + 具体クラス)
  - `pipeline/__init__.py`
  - `notebook.py`、`01_build_token_table.py`
  - `tests/test_multi_file_vsf_processor.py` (3箇所のインスタンス化を全修正)
  - `tests/test_verb_construction_association_calculator.py` (新規)

- **Trade-offs**:
  - ✅ 要件と完全に一致
  - ✅ 型安全（省略不可）
  - ✅ 抽象クラスの契約が明確
  - ❌ 全インポーター箇所を必ず修正しなければならない

### Option B: `association_calculator` をオプション引数として追加 (デフォルト `None`)

`association_calculator: VerbConstructionAssociationMeasureCalculator | None = None` とし、`None` のときは Delta P 計算をスキップ（freq_table をそのまま返す）。

- **変更ファイル**: Option A と同じだが、既存テストの失敗を防げる

- **Trade-offs**:
  - ✅ 後方互換性：既存テストへの影響が軽微
  - ✅ スクリプトを段階的に移行できる
  - ❌ 要件3に「`BasicMultiFileVSFProcessor` は必ず `association_calculator` を受け取る」と明示されており、要件との乖離が生じる
  - ❌ None チェックが内部実装を複雑にする

### Option C: ハイブリッド（必須引数 + テスト用ファクトリ関数の共通化）

Option A の必須引数化を採用しつつ、テスト内の `BasicMultiFileVSFProcessor` インスタンス化を `_build_processor()` ヘルパーに一本化する。現在 2 箇所にあるインライン実装も `_build_processor()` に統合してテスト修正コストを最小化する。

- **Trade-offs**:
  - ✅ 要件との完全整合
  - ✅ テスト保守性の向上（将来の引数追加にも強い）
  - ✅ 実装コスト：テストの重複を解消しつつ修正箇所を削減
  - ❌ テスト側の小規模リファクタリングが発生する

**推奨**: **Option C** — 要件の意図に合致しつつ、テスト修正のコストを最小化できる。

---

## 4. 実装複雑度・リスク評価

| 軸 | 評価 | 根拠 |
|---|---|---|
| **Effort** | **S（1〜3日）** | Delta P は純 pandas 演算。既存パターンの踏襲なので設計判断が少ない。影響ファイル数は多いが変更量は小さい |
| **Risk** | **Low** | 既存パターンの延長。破壊的変更はあるが全影響箇所が明確。外部ライブラリ・インフラ変更なし |

---

## 5. 設計フェーズへの引き継ぎ事項

### 確定が必要な設計判断
1. **Delta P の方向**: `ΔP(c|v)` のみか、`ΔP(v|c)` も追加列として出力するか。PDF 参照で確定させること。
2. **`_process_txt_files` での適用タイミング**: `freq_table_summarizer` 完了直後に `association_calculator.calculate(freq_table)` を呼ぶ（要件3-4に準拠）。
3. **テスト `_build_processor` のリファクタリング方針**: インライン 2 箇所を共通ヘルパーへ統合するか、個別に `MagicMock` を追加するか。

### Research Needed
- TAALES 論文 PDF の Delta P 定義箇所（計算方向の確認）
- `association_calculator.calculate` が空 DataFrame を受け取った場合の期待動作（要件5-3 の拡張として）

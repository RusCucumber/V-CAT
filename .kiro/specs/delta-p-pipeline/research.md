# リサーチ & 設計判断ログ: delta-p-pipeline

---

## サマリー

- **フィーチャー**: `delta-p-pipeline`
- **ディスカバリースコープ**: Extension（既存パイプラインへの統合拡張）
- **主要な知見**:
  - `BasicVSFFrequencyTableSummarizer` の出力列（`verb_frequency`, `construction_frequency`, `verb_construction_frequency`）はすべて Delta P 計算に必要な情報を含んでおり、追加の前処理は不要。
  - `BasicMultiFileVSFProcessor.__init__` への `association_calculator` 追加は **破壊的変更** であり、全呼び出し元（`notebook.py`, `01_build_token_table.py`, テスト3箇所）の修正が必須。
  - Delta P の計算方向は `ΔP(c|v)`（verb → construction）のみ。ゼロ除算（`N == verb_frequency`）は `NaN` 代入で対処。

---

## リサーチログ

### トピック1: 既存アーキテクチャパターンの確認

- **コンテキスト**: 新モジュールが既存の ABCMeta ベースの設計パターンに適合するか確認が必要。
- **調査先**: `src/vsf_freq_counter/pipeline/multi_file_vsf_processor.py`, `vsf_frequency_table_summarizer.py`, `gap-analysis.md`
- **知見**:
  - 抽象クラスは `metaclass=ABCMeta` + `@property @abstractmethod` で定義される。
  - `__call__` を対応メソッド（`calculate`, `construct` 等）のエイリアスとして実装するパターンが統一されている。
  - `BasicMultiFileVSFProcessor` はコンストラクタインジェクションで全依存を受け取る。
- **示唆**: `VerbConstructionAssociationMeasureCalculator` も同一パターンで実装できる。追加コンポーネントのみに影響が限定される。

### トピック2: freq_table スキーマの確認

- **コンテキスト**: `DeltaPCalculator.calculate` の入力となる DataFrame の列を確定する必要がある。
- **調査先**: `vsf_frequency_table_summarizer.py`, `gap-analysis.md`
- **知見**:
  - `BasicVSFFrequencyTableSummarizer.summarize_vsf_frequency_table` の出力:
    - MultiIndex: `["verb", "construction", "verb_construction"]`
    - 列: `verb_frequency`, `construction_frequency`, `verb_construction_frequency`, `normalized_verb_frequency`, `normalized_construction_frequency`, `normalized_verb_construction_frequency`
  - Delta P に必要な3列（`verb_frequency`, `construction_frequency`, `verb_construction_frequency`）はすべて存在する。
- **示唆**: 入力バリデーションでこれら3列の存在確認を行えば十分。前処理ステップは不要。

### トピック3: Delta P 計算式の確定（TAALES 準拠）

- **コンテキスト**: 要件2.2 で定義された式の実装方針を確定する。
- **調査先**: gap-analysis.md §2-3、要件ドキュメント要件2
- **知見**:
  - `ΔP(c|v) = P(c|v) − P(c|¬v)`
  - `P(c|v) = verb_construction_frequency / verb_frequency`
  - `P(c|¬v) = (construction_frequency − verb_construction_frequency) / (N − verb_frequency)`
  - `N = sum(verb_construction_frequency)` （テーブル全体の合計）
  - 値域: `[-1.0, 1.0]`
  - ゼロ除算ケース: `verb_frequency == N` のとき分母がゼロ → `NaN` 代入
- **示唆**: pandas の `DataFrame.assign` + `numpy.where` または `pandas.where` でベクトル化実装が可能。入力 DataFrame を直接変更せず、コピーまたは新規列追加で返す。

### トピック4: 破壊的変更の影響範囲特定

- **コンテキスト**: `BasicMultiFileVSFProcessor.__init__` のシグネチャ変更により、既存コードが壊れる。
- **調査先**: `notebook.py`, `01_build_token_table.py`, `tests/test_multi_file_vsf_processor.py`
- **知見**:
  - `notebook.py` L197: `BasicMultiFileVSFProcessor(...)` に `association_calculator` 引数追加が必要。
  - `01_build_token_table.py` L29: 同上。
  - `tests/test_multi_file_vsf_processor.py`:
    - L105: `_build_processor()` ヘルパー内のインスタンス化
    - L233: `test_process_folder_raises_value_error_when_no_verbs_detected` 内のインライン実装
    - L420: `test_process_files_raises_value_error_when_no_verbs_detected` 内のインライン実装
    - L30-37: `MultiFileVSFProcessor.__abstractmethods__` 検証テストへの `association_calculator` 追加
- **示唆**: テストの2箇所のインライン実装を `_build_processor()` に統合すれば保守性が向上し、将来の引数変更にも強くなる（Option C 採用）。

---

## アーキテクチャパターン評価

| オプション | 説明 | 強み | リスク | 評価 |
|------------|------|------|--------|------|
| A: 必須引数追加 | `association_calculator` をコンストラクタの必須引数として追加 | 要件に完全準拠、型安全 | 全呼び出し元の修正が必須 | 採用（ベース） |
| B: オプション引数（デフォルト None）| `None` 時はスキップ | 後方互換性が高い | 要件3との乖離、内部実装が複雑化 | 不採用 |
| C: Option A + テストリファクタリング | Option A + インライン実装を `_build_processor()` に統合 | 要件準拠 + テスト保守性向上 | テスト側の小規模リファクタリングが発生 | **採用** |

---

## 設計判断

### 判断1: `association_calculator` を必須引数とする（Option C 採用）

- **コンテキスト**: 要件3は「`BasicMultiFileVSFProcessor` は必ず `association_calculator` を受け取る」と明示している。
- **検討した代替案**:
  1. Option B（オプション引数）— 後方互換性は高いが要件との乖離が生じる
  2. Option C（必須引数 + テストリファクタリング）— 要件準拠かつテスト保守性が向上
- **採用アプローチ**: Option C。全呼び出し元を修正し、テストの重複インライン実装を `_build_processor()` に統合する。
- **根拠**: 要件の意図（将来的な差し替えを意識した設計）に完全に合致し、かつコードの重複を排除できる。
- **トレードオフ**: 修正ファイル数が多いが、変更量は小さく、インフラ変更なし。
- **フォローアップ**: テスト更新後に既存テストが全件パスすることを確認。

### 判断2: `__call__` の実装場所を抽象クラスか具体クラスか

- **コンテキスト**: 既存コードベースでは `__call__` は具体クラスに実装されるケースが多い。一方、抽象クラスに `__call__` を実装して全具体クラスで自動継承させる設計も可能。
- **採用アプローチ**: 要件1.4 の通り「`VerbConstructionAssociationMeasureCalculator` shall expose a `__call__` method」とあるため、抽象クラスに非抽象メソッドとして実装し、`DeltaPCalculator` で `__call__` を別途定義する。
- **根拠**: 要件が抽象クラスでの公開を明示。ただし具体クラスにも `__call__` を持たせることで、型チェッカーや IDEが明示的に認識できる。

### 判断3: Delta P 計算方向を `ΔP(c|v)` のみとする

- **コンテキスト**: gap-analysis.md §2-3 で「ΔP(v|c) 方向も出力するか」が論点として挙げられていた。
- **採用アプローチ**: 要件2が `delta_p` という単一列を指定しており、`ΔP(c|v)` のみを出力列とする。
- **根拠**: 現要件に明示された formula が `ΔP(c|v)` のみ。将来 `ΔP(v|c)` が必要な場合は新たな `VerbConstructionAssociationMeasureCalculator` 具体クラスを追加すればよい。

---

## リスクと対策

- **破壊的変更によるテスト失敗**: 全3箇所のインスタンス化を `_build_processor()` に統合し、一括修正で対応。
- **NaN 伝播**: `delta_p` に `NaN` が混入した場合、下流の集計・可視化で予期しない動作が起きる可能性がある。要件範囲外だが、marimo GUI での表示は `reset_index()` 後に行われるため現時点では問題なし。
- **型チェック失敗**: `mypy` が pandas の型推論を苦手とするケースがある。`ignore_missing_imports = true` の設定内で、`pd.DataFrame` の型アノテーションのみで対応可能。

---

## 参考資料

- Kyle, K., Crossley, S. A., & Berger, C. (2018). The tool for the automatic analysis of lexical sophistication (TAALES): version 2.0. *Behavior Research Methods*, 50(3), 1030–1046. — Delta P の計算式定義の出典。
- Gap Analysis Report: `.kiro/specs/delta-p-pipeline/gap-analysis.md` — 影響範囲・オプション評価の詳細。

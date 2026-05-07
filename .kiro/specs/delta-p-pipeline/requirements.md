# 要件ドキュメント

## はじめに

VSF Freq Counter プロジェクトにおいて、`VSFFrequencyTableMaker` または `VSFFrequencyTableSummarizer` が生成する verb construction frequency table を入力として受け取り、動詞と verb construction の間の連想強度指標である **Delta P** を計算する pipeline モジュールを実装する。

本モジュールは `src/vsf_freq_counter/pipeline/verb_construction_association_calculator.py` に実装し、既存の抽象クラス駆動設計パターンに従う。計算式は Kyle et al. (2018) TAALES 論文に基づく。実装完了後、`BasicMultiFileVSFProcessor` に統合し、freq_table の出力に `delta_p` 列が自動付与されるようにする。

---

## 要件

### 要件 1: VerbConstructionAssociationMeasureCalculator 抽象クラス

**Objective:** 研究者として、連想強度計算の抽象インターフェースを定義したい。将来的に異なる連想強度指標（MI, t-score 等）を同一インターフェースで差し替え可能にするため。

#### 受け入れ基準

1. The `VerbConstructionAssociationMeasureCalculator` shall provide an abstract method `calculate` that accepts a `pd.DataFrame` (verb construction frequency table) and returns a `pd.DataFrame` with an association measure column added.
2. The `VerbConstructionAssociationMeasureCalculator` shall be defined using `ABCMeta` metaclass, consistent with the existing abstract class pattern in this codebase.
3. The `VerbConstructionAssociationMeasureCalculator` shall be located in `src/vsf_freq_counter/pipeline/verb_construction_association_calculator.py`.
4. The `VerbConstructionAssociationMeasureCalculator` shall expose a `__call__` method as an alias for `calculate`, consistent with the callable design pattern used throughout this codebase.

---

### 要件 2: DeltaPCalculator 具体クラスの実装

**Objective:** 研究者として、TAALES (Kyle et al. 2018) の定義に基づく Delta P を計算したい。動詞と verb construction の関連性の強さを定量化するため。

#### 受け入れ基準

1. When `DeltaPCalculator.calculate` is called with a freq_table containing `verb`, `construction`, `verb_frequency`, `construction_frequency`, and `verb_construction_frequency` columns (or these values in a MultiIndex), the `DeltaPCalculator` shall return the same DataFrame with a `delta_p` column added.
2. The `DeltaPCalculator` shall compute Delta P as the directional conditional probability difference: `ΔP(c|v) = P(c|v) − P(c|¬v)`, where `P(c|v) = verb_construction_frequency / verb_frequency` and `P(c|¬v) = (construction_frequency − verb_construction_frequency) / (N − verb_frequency)`, and `N` is the sum of all `verb_construction_frequency` values in the table.
3. The `DeltaPCalculator` shall produce `delta_p` values in the range `[−1.0, 1.0]` for all rows.
4. If `verb_frequency` equals `N` for any row (denominator of `P(c|¬v)` would be zero), the `DeltaPCalculator` shall assign `NaN` to the `delta_p` value for that row rather than raising an exception.
5. The `DeltaPCalculator` shall be a concrete subclass of `VerbConstructionAssociationMeasureCalculator`.
6. The `DeltaPCalculator` shall not mutate the input DataFrame; it shall return a new or copied DataFrame with the `delta_p` column appended.

---

### 要件 3: BasicMultiFileVSFProcessor への統合

**Objective:** 研究者として、`process_folder` または `process_files` を呼び出すだけで Delta P が付与された freq_table を得たい。パイプラインを手動で組み合わせる手間を省くため。

#### 受け入れ基準

1. The `MultiFileVSFProcessor` abstract class shall define an abstract property `association_calculator` that returns `VerbConstructionAssociationMeasureCalculator`.
2. The `BasicMultiFileVSFProcessor.__init__` shall accept an `association_calculator: VerbConstructionAssociationMeasureCalculator` parameter.
3. When `BasicMultiFileVSFProcessor.process_folder` or `process_files` is called, the `BasicMultiFileVSFProcessor` shall apply `association_calculator.calculate` to the `freq_table` produced by `freq_table_summarizer`, and return the result as the second element of the returned tuple.
4. The `BasicMultiFileVSFProcessor` shall apply the association calculator after `freq_table_summarizer.summarize_vsf_frequency_table` completes, ensuring that all frequency columns (`verb_frequency`, `construction_frequency`, `verb_construction_frequency`) are present before Delta P is computed.
5. While `association_calculator.calculate` raises an exception, the `BasicMultiFileVSFProcessor` shall propagate the exception without wrapping it.

---

### 要件 4: 既存インポーターの更新

**Objective:** 研究者として、既存の `notebook.py` から引き続き `BasicMultiFileVSFProcessor` を利用できる状態を維持したい。インターフェース変更によって既存の GUI が壊れないようにするため。

#### 受け入れ基準

1. The `src/vsf_freq_counter/pipeline/__init__.py` shall export `VerbConstructionAssociationMeasureCalculator` and `DeltaPCalculator` in its `__all__` list.
2. The `src/vsf_freq_counter/pipeline/__init__.py` shall import `VerbConstructionAssociationMeasureCalculator` and `DeltaPCalculator` from `verb_construction_association_calculator`.
3. When `src/notebook.py` instantiates `BasicMultiFileVSFProcessor`, the `notebook.py` shall pass a `DeltaPCalculator` instance as the `association_calculator` argument.
4. When `scripts/build_llm_dataset/01_build_token_table.py` instantiates `BasicMultiFileVSFProcessor`, the script shall pass a `DeltaPCalculator` instance as the `association_calculator` argument.
5. When `tests/test_multi_file_vsf_processor.py` builds `BasicMultiFileVSFProcessor` via the `_build_processor` helper, the helper shall pass a mock or real `association_calculator` (e.g., a `MagicMock` or `DeltaPCalculator` instance) as the `association_calculator` argument so that existing tests continue to pass.

---

### 要件 5: 型安全性とコード品質

**Objective:** 開発者として、新モジュールがプロジェクトの型チェック・コード品質基準を満たすことを保証したい。CI/CD の品質ゲートを通過するため。

#### 受け入れ基準

1. The `verb_construction_association_calculator` module shall include full type hints on all functions and methods, consistent with the project's mypy configuration (`ignore_missing_imports = true`, Python 3.11).
2. The `verb_construction_association_calculator` module shall pass `ruff check` and `ruff format` with the project's settings (line-length=119, `py311` target, rules `E, W, F, I, C90`).
3. If `calculate` receives a DataFrame that does not contain the required columns (`verb_construction_frequency`, `verb_frequency`, `construction_frequency`), the `DeltaPCalculator` shall raise a `KeyError` or `ValueError` with a descriptive message.

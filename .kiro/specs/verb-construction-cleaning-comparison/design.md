# Design Document

## Overview
**Purpose**: 本機能は、verb–construction の post-hoc cleaning 手法（PMI / LLM / VerbNet・FrameNet / BERT SRL）を、同一の評価データ・GT・後処理・指標で評価し、手法ごとの holistic な性能差を記述的に比較する基盤を研究者に提供する。

**Users**: V–CAT の開発者（研究者）が、BERT SRL 採用の根拠を論文で示すため、また将来の手法差し替え判断のために利用する。

**Impact**: `VerbPrepositionMutualInformationCalculator` の PMI 定義を真の PMI(v,p) に修正する（`PMIBasedOblRemover` の閾値の意味が変わる）。訂正モジュールに PMI / VerbNet・FrameNet の corrector を追加し、評価用サブパッケージと比較スクリプト群を新設する。

### Goals
- PMI(v,p) を construction の稀少性に依存しない定義で算出する
- 4手法を `BasicVerbConstructionCorrector` の構成差のみで実行し、後段 `OvertaggedElementRemover` を共通適用する
- PMI 閾値を val のみで選択し、全手法を eval（held-out）で accuracy / weighted P/R/F1 により比較する
- 行単位予測・指標・実行条件を保存し、手法ごとに再実行可能にする

### Non-Goals
- LLM プロンプトの再調整、BERT SRL の再学習、VerbNet/FrameNet 判定規則の改良
- GT の修正、val/eval の再分割
- 手法間の統計的検定
- 本番抽出パイプライン（`scripts/extract_verb_construction_from_coca/`）の手法変更

## Boundary Commitments

### This Spec Owns
- PMI(v,p) の定義と `VerbPrepositionMutualInformationCalculator` の出力契約（(verb, preposition) テーブルと `pmi_i` 列）
- `OblFilterCorrector` 系 corrector（`PmiOblCorrector`、`VerbNetFrameNetOblCorrector`）
- 評価ロジック（GT 対応付け、指標算出、閾値選択）と比較スクリプト群
- 出力先 `data/processed/compare_cleaning_methods/` 配下の成果物

### Out of Boundary
- `WhitelistOblRuleBasedDetector`、`PseudoLLMErrorDetector`、`OllamaLLMErrorDetector`、`OllamaLLMErrorCorrector`、`BertSrlCorrector`、`OvertaggedElementRemover`、`BasicVerbConstructionCorrector` の振る舞い
- `PMIBasedOblRemover` のアルゴリズム（列契約が不変のため改修しない）
- プロンプトファイル、GT ファイル、split ファイル

### Allowed Dependencies
- `vsf_freq_counter.pipeline.verb_construction_correction_modules` の既存クラスと `_split_syntax_elements`
- pandas、numpy、scikit-learn（既存）、nltk（新規宣言）、transformers（既存の間接依存、SRL 経路のみ）
- ローカル Ollama サーバ（LLM 手法のみ）、`~/nltk_data` の verbnet / framenet_v17 コーパス

### Revalidation Triggers
- `VerbPrepositionMutualInformationCalculator` の出力列名・PMI 定義の変更
- construction 要素と `indexed_token` キーの対応規約の変更
- `LLMErrorCorrector` / `LLMErrorDetector` の入出力列（`is_correct`、`is_fixed`、`indexed_token`）の変更
- GT ファイルまたは split ファイルの差し替え

## Architecture

### Existing Architecture Analysis
- `BasicVerbConstructionCorrector` は RuleBasedDetector → LLMErrorDetector → LLMErrorCorrector → RuleBasedCorrector を DI で受け取り順に実行する。CSV 入出力で行順・行数を保持する。
- `WhitelistOblRuleBasedDetector` は `obl` を含む行をすべてルールエラーとする。`PseudoLLMErrorDetector` はルールエラー行を `is_correct=0` にし、`OllamaLLMErrorDetector` はルールエラー行を LLM に問い合わせず `is_correct=0` にする。
- 既存 corrector（`BertSrlCorrector`、`OvertaggedElementRemover`）は「construction の i 番目の要素 ↔ `indexed_token` のソート済み i 番目のキー」の規約で要素とトークンを同期削除し `is_fixed=1` を付与する。

### Architecture Pattern & Boundary Map

```mermaid
graph TB
    subgraph Scripts[scripts compare_cleaning_methods]
        S01[01 build pmi table]
        S02[02 prepare splits]
        S03[03 run method]
        S04[04 tune pmi threshold]
        S05[05 evaluate]
    end
    subgraph Evaluation[vsf_freq_counter evaluation]
        Align[GroundTruthAligner]
        Metrics[ConstructionMetricsCalculator]
        Select[ThresholdSelector]
        Factory[CleaningPipelineFactory]
    end
    subgraph Pipeline[vsf_freq_counter pipeline]
        PMI[VerbPrepositionMutualInformationCalculator]
        BVC[BasicVerbConstructionCorrector]
        OFC[OblFilterCorrector]
        PmiC[PmiOblCorrector]
        VnC[VerbNetFrameNetOblCorrector]
        Existing[Existing detectors and correctors]
    end
    S01 --> PMI
    S02 --> Align
    S03 --> Factory
    S04 --> Factory
    S04 --> Metrics
    S04 --> Select
    S05 --> Metrics
    Factory --> BVC
    Factory --> PmiC
    Factory --> VnC
    Factory --> Existing
    PmiC --> OFC
    VnC --> OFC
```

**Architecture Integration**:
- Selected pattern: 既存パイプラインへの依存性注入（research.md の Option A）。手法差は `CleaningPipelineFactory` が組み立てる構成のみで表現する。
- Domain boundaries: 手法ロジックは `pipeline/verb_construction_correction_modules/`、評価ロジックは `evaluation/`、I/O と CLI は `scripts/compare_cleaning_methods/` に分離する。
- Existing patterns preserved: ABCMeta 抽象基底 + 具象、`__call__` エイリアス、`@property` による依存公開、番号付きスクリプト、importlib によるスクリプトテスト。
- New components rationale: `OblFilterCorrector` は PMI と VerbNet で共通する要素–トークン同期削除を集約する。`evaluation/` は val の閾値選択と eval の評価で同じ指標関数を共有するために必要。
- Steering compliance: 絶対 import、型ヒント必須、ruff/mypy 準拠、uv 管理。

### Technology Stack

| Layer | Choice / Version | Role in Feature | Notes |
|-------|------------------|-----------------|-------|
| CLI | Python 3.11 argparse | 比較スクリプトの実行 | 既存スクリプトと同じ |
| Data | pandas 2.3+, numpy 1.26.4 | 頻度集計・PMI 計算・CSV I/O | 既存 |
| Metrics | scikit-learn >=1.8.0 | accuracy / weighted P/R/F1 | 既存 |
| Lexical resource | nltk >=3.9.4（新規宣言） | VerbNet / FrameNet 参照 | 環境には導入済み、`pyproject.toml` に追加 |
| Model runtime | transformers（間接依存）/ Ollama（qwen3.5:9b） | SRL / LLM 手法 | 既存経路を踏襲 |

## File Structure Plan

### Directory Structure
```
src/vsf_freq_counter/
├── evaluation/                                   # 新規: 比較評価ロジック（I/O を持たない純関数中心）
│   ├── __init__.py
│   ├── ground_truth_aligner.py                   # split 入力行 → _row_idx → GT の一意対応付け
│   ├── construction_metrics.py                   # accuracy / weighted P/R/F1、全行・obl サブセット
│   ├── threshold_selector.py                     # val sweep 結果から閾値を決定
│   └── cleaning_pipeline_factory.py              # 手法名 → BasicVerbConstructionCorrector 構成
└── pipeline/verb_construction_correction_modules/
    └── obl_filter_corrector.py                   # 新規: OblFilterCorrector / PmiOblCorrector / VerbNetFrameNetOblCorrector

scripts/compare_cleaning_methods/                 # 新規: 番号付き実行スクリプト
├── 01_build_pmi_table.py                         # COCA 未補正トークンテーブル → (verb, preposition) PMI テーブル
├── 02_prepare_splits.py                          # val/eval 入力に _row_idx を復元し GT と対応付けて保存
├── 03_run_method.py                              # --method --split [--threshold] で1手法を実行し予測を保存
├── 04_tune_pmi_threshold.py                      # val で閾値 sweep → 選択閾値を保存
└── 05_evaluate.py                                # eval 予測から指標・行単位結果・比較表を出力

tests/
├── test_verb_construction_association_calculator.py   # 更新: PMI(v,p) 定義
├── test_obl_filter_corrector.py                       # 新規
├── test_ground_truth_aligner.py                       # 新規
├── test_construction_metrics.py                       # 新規
├── test_threshold_selector.py                         # 新規
├── test_cleaning_pipeline_factory.py                  # 新規
└── test_compare_cleaning_methods_scripts.py           # 新規: importlib でスクリプトの main をスモークテスト
```

### Output Layout
```
data/processed/compare_cleaning_methods/
├── pmi/verb_preposition_pmi.csv
├── splits/{val,eval}_input.csv, {val,eval}_gt.csv
├── predictions/{method}_{split}.csv
├── pmi_threshold/val_sweep.csv, selected_threshold.json
├── results/{method}_eval_results.csv, {method}_eval_metrics.json
└── comparison_table.csv, comparison_table.md
```

### Modified Files
- `src/vsf_freq_counter/pipeline/verb_construction_association_calculator.py` — PMI(v,p) 定義への修正と `calculate_verb_preposition_table` の追加
- `src/vsf_freq_counter/pipeline/verb_construction_correction_modules/__init__.py` — 新規 corrector の export
- `pyproject.toml` — `nltk>=3.9.4` を dependencies に追加

## System Flows

```mermaid
sequenceDiagram
    participant R as Researcher
    participant S01 as 01 build pmi table
    participant S02 as 02 prepare splits
    participant S04 as 04 tune pmi threshold
    participant S03 as 03 run method
    participant S05 as 05 evaluate
    R->>S01: COCA token table
    S01-->>R: verb_preposition_pmi.csv
    R->>S02: val eval input, input_sample, manual_annotation
    S02-->>R: splits with _row_idx and GT
    R->>S04: val split, pmi table, range
    S04->>S04: run pmi pipeline per threshold and score
    S04-->>R: val_sweep.csv, selected_threshold.json
    loop pmi verbnet srl llm
        R->>S03: method, split eval
        S03-->>R: predictions method_eval.csv
    end
    R->>S05: eval predictions, eval GT
    S05-->>R: results, metrics, comparison table
```

- `03_run_method.py --method pmi` は `--threshold` 未指定時に `selected_threshold.json` を読み、存在しなければ中止する（eval が val 由来の閾値のみを使うことを保証する）。
- LLM 手法は実行前に Ollama のヘルスチェックを行い、失敗時は予測を書き出さずに中止する。
- 各ステップは入力ファイルのみに依存し、手法ごと・ステップごとに独立して再実行できる。

## Requirements Traceability

| Requirement | Summary | Components | Interfaces | Flows |
|-------------|---------|------------|------------|-------|
| 1.1–1.6 | PMI(v,p) 定義 | VerbPrepositionMutualInformationCalculator | `calculate_verb_preposition_table`, `calculate` | 01 |
| 1.7 | `pmi_i` 列契約維持 | VerbPrepositionMutualInformationCalculator | `calculate` | — |
| 1.8 | PPMI 不使用 | PmiTableBuilder script, CleaningPipelineFactory | `use_ppmi=False` | 01 |
| 2.1–2.2 | COCA から集計・GT 不使用 | 01_build_pmi_table | Batch | 01 |
| 2.3 | lookup 不可は除去しない | PmiOblCorrector | `_keeps` | 03, 04 |
| 2.4 | 被覆行数の報告 | PmiOblCorrector, 03/04 scripts | `summarize_coverage` | 03, 04 |
| 2.5 | 入力不備でエラー | 01_build_pmi_table | Batch | 01 |
| 3.1–3.3 | 手法別構成・Overtagged 共通 | CleaningPipelineFactory | `build` | 03, 04 |
| 3.4 | PMI 閾値未満の obl 除去 | PmiOblCorrector, OblFilterCorrector | `correct` | 03 |
| 3.5 | VerbNet/FrameNet 非 core 除去 | VerbNetFrameNetOblCorrector, OblFilterCorrector | `correct` | 03 |
| 3.6 | 行順・行数保持 | BasicVerbConstructionCorrector（既存）, 03 script | Batch | 03 |
| 3.7 | Ollama 接続失敗で中止 | CleaningPipelineFactory | `check_ollama` | 03 |
| 4.1–4.3 | split 不変・GT 一意対応 | GroundTruthAligner | `align` | 02 |
| 4.4–4.5 | eval のみで比較・val は閾値のみ | 03/04/05 scripts | Batch | 04, 05 |
| 5.1–5.5 | 閾値 sweep と選択 | ThresholdSelector, 04 script | `select` | 04 |
| 6.1–6.5 | 指標算出 | ConstructionMetricsCalculator | `compute` | 04, 05 |
| 7.1–7.4 | 保存・比較表・独立実行 | 03/04/05 scripts | Batch | 03–05 |

## Components and Interfaces

| Component | Domain/Layer | Intent | Req Coverage | Key Dependencies | Contracts |
|-----------|--------------|--------|--------------|------------------|-----------|
| VerbPrepositionMutualInformationCalculator | pipeline | 真の PMI(v,p) を算出 | 1.1–1.8 | pandas (P0) | Service |
| OblFilterCorrector | correction modules | obl 要素の判定に基づく同期削除の共通基底 | 3.4, 3.5 | `_split_syntax_elements` (P0) | Service |
| PmiOblCorrector | correction modules | PMI 閾値未満の obl を除去 | 2.3, 2.4, 3.4 | PMI テーブル (P0) | Service |
| VerbNetFrameNetOblCorrector | correction modules | VerbNet/FrameNet で非 core の obl を除去 | 3.5 | nltk corpora (P0) | Service |
| CleaningPipelineFactory | evaluation | 手法名から pipeline を構成 | 3.1–3.3, 3.7 | 既存 detector/corrector (P0), Ollama (P1) | Service |
| GroundTruthAligner | evaluation | split 行と GT の一意対応付け | 4.1–4.3 | input_sample, manual_annotation (P0) | Service |
| ConstructionMetricsCalculator | evaluation | accuracy / weighted P/R/F1 | 6.1–6.5 | scikit-learn (P0) | Service |
| ThresholdSelector | evaluation | val sweep から閾値決定 | 5.2, 5.3 | ConstructionMetricsCalculator (P0) | Service |
| compare_cleaning_methods scripts | scripts | I/O・CLI・成果物保存 | 2.1, 2.2, 2.5, 4.4, 4.5, 5.1, 5.4, 5.5, 7.1–7.4 | 上記全て | Batch |

### Pipeline Layer

#### VerbPrepositionMutualInformationCalculator（修正）

| Field | Detail |
|-------|--------|
| Intent | 頻度表から動詞–前置詞 PMI を construction 非依存に算出する |
| Requirements | 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8 |

**Responsibilities & Constraints**
- f(v,p) = Σ_{c: obl[p]∈c} f(v,c)、f(p) = Σ_{(v,c): obl[p]∈c} f(v,c)、f(v) = `verb_frequency`、N = Σ `verb_construction_frequency`。1つの c 内で p が重複しても1回として数える。
- `calculate` は (verb, preposition) テーブルから lookup して `verb_preposition_frequency_i`、`preposition_frequency_i`、`pmi_i` を埋める。列名・サフィックス規約・NaN 規則は現行と同一。
- `use_ppmi` の既定は `False` のまま。

**Contracts**: Service [x]

##### Service Interface
```python
class VerbPrepositionMutualInformationCalculator(VerbConstructionAssociationMeasureCalculator):
    def __init__(self, use_ppmi: bool = False) -> None: ...
    def calculate_verb_preposition_table(self, freq_table: pd.DataFrame) -> pd.DataFrame:
        """Returns columns: verb, preposition, verb_preposition_frequency,
        verb_frequency, preposition_frequency, pmi (one row per observed (verb, preposition))."""
    def calculate(self, freq_table: pd.DataFrame) -> pd.DataFrame: ...
```
- Preconditions: `freq_table` は MultiIndex (verb, construction, verb_construction) と列 `verb_construction_frequency`, `verb_frequency` を持つ。欠けていれば `ValueError`。
- Postconditions: 同一 (verb, preposition) には全行で同一の `pmi_i` が付与される。入力は変更しない。
- Invariants: 分母 0 または obl なしは NaN。

**Implementation Notes**
- Integration: `PMIBasedOblRemover` は `calculate` の列契約のみに依存するため無改修。
- Validation: 多重 obl テスト（`test_vp_mi_multi_obl_*`）の期待値を新定義で再計算し、同一 (v,p) が複数 construction に現れるケース・同一前置詞重複ケースのテストを追加する。
- Risks: 既存の閾値設定（あれば）の意味が変わる。

#### OblFilterCorrector（新規・抽象）

| Field | Detail |
|-------|--------|
| Intent | `is_correct==0` 行の obl 要素を判定し、要素と対応トークンを同期削除する |
| Requirements | 3.4, 3.5 |

**Responsibilities & Constraints**
- `LLMErrorCorrector` を継承し、`llm_error_corrector` スロットに差し込める。
- `is_correct==0` の行のみ処理する。`obl\[([a-z]+)\]` に完全一致する要素のみを判定対象とし、それ以外の要素は保持する。
- 要素–トークン対応は既存規約（i 番目の要素 ↔ ソート済み `indexed_token` の i 番目のキー）に従う。
- 変更のあった行に `is_fixed=1`、それ以外は `is_fixed=0`。

**Contracts**: Service [x]

##### Service Interface
```python
class OblFilterCorrector(LLMErrorCorrector):
    @abstractmethod
    def _keeps(self, verb: str, preposition: str) -> bool:
        """Return True to keep obl[preposition] for verb."""
    def correct(self, df: pd.DataFrame) -> pd.DataFrame: ...
```
- Preconditions: `df` は `verb`, `construction`, `indexed_token`, `is_correct` 列を持つ。
- Postconditions: 行数・行順・index は不変。`construction` と `indexed_token` は同じ要素集合を表す。

#### PmiOblCorrector（新規）

| Field | Detail |
|-------|--------|
| Intent | PMI(v,p) が閾値未満の obl を除去する |
| Requirements | 2.3, 2.4, 3.4 |

**Contracts**: Service [x]

##### Service Interface
```python
@dataclass(frozen=True)
class PmiCoverage:
    n_obl_rows: int
    n_rows_all_resolved: int
    n_rows_with_unresolved: int

class PmiOblCorrector(OblFilterCorrector):
    def __init__(self, pmi_table: Mapping[tuple[str, str], float], threshold: float) -> None: ...
    @property
    def threshold(self) -> float: ...
    def _keeps(self, verb: str, preposition: str) -> bool: ...
    def summarize_coverage(self, df: pd.DataFrame) -> PmiCoverage: ...
```
- `_keeps` は (verb, preposition) が表に無い、または PMI が NaN のとき `True`（除去しない）。PMI < threshold のとき `False`（strict less-than、既存 `_remove_low_pmi_obls` と同じ境界）。
- `summarize_coverage` は obl を含む行について、全 obl の PMI を取得できた行数と1つ以上取得できなかった行数を返す。大文字前置詞などパターンに一致しない obl は「取得できなかった」に数える。

#### VerbNetFrameNetOblCorrector（新規）

| Field | Detail |
|-------|--------|
| Intent | 予備探索（commit a42f7dd）の判定規則で非 core の obl を除去する |
| Requirements | 3.5 |

**Dependencies**
- External: nltk `corpus.verbnet`, `corpus.framenet`（framenet_v17）— core 判定（P0）

**Contracts**: Service [x]

##### Service Interface
```python
class VerbNetFrameNetOblCorrector(OblFilterCorrector):
    def __init__(self) -> None:
        """Raises LookupError if verbnet or framenet_v17 corpora are unavailable."""
    def _keeps(self, verb: str, preposition: str) -> bool: ...
```
- 判定: VerbNet の lemma の全クラスで FRAME/SYNTAX/PREP の value に前置詞が含まれれば core。そうでなければ FrameNet の `lemma.v` LU 例文中で前置詞で始まる FE スパンが Core FE であれば core。いずれでもなければ非 core（除去）。
- (verb, preposition) 単位で結果をキャッシュする。

**Implementation Notes**
- Validation: nltk コーパスをモックした単体テストで判定分岐を検証する。
- Risks: VerbNet の PREP が選択制限のみを持つ場合に core を見落とす（予備探索と同一の挙動として許容）。

### Evaluation Layer

#### CleaningPipelineFactory

| Field | Detail |
|-------|--------|
| Intent | 手法名から `BasicVerbConstructionCorrector` を組み立てる |
| Requirements | 3.1, 3.2, 3.3, 3.7 |

**Contracts**: Service [x]

##### Service Interface
```python
Method = Literal["pmi", "verbnet", "srl", "llm"]

@dataclass(frozen=True)
class PipelineOptions:
    pmi_table: Mapping[tuple[str, str], float] | None = None
    pmi_threshold: float | None = None
    srl_config: BertSrlConfig = field(default_factory=BertSrlConfig)
    detection_config: OllamaDetectionConfig = field(default_factory=OllamaDetectionConfig)
    correction_config: OllamaCorrectionConfig = field(default_factory=OllamaCorrectionConfig)

def build_pipeline(method: Method, options: PipelineOptions) -> BasicVerbConstructionCorrector: ...
def check_ollama(url: str, timeout: float = 5.0) -> None:
    """Raises ConnectionError when the Ollama server is unreachable."""
```

| method | rule_based_detector | llm_error_detector | llm_error_corrector | rule_based_corrector |
|--------|---------------------|--------------------|---------------------|----------------------|
| pmi | WhitelistOblRuleBasedDetector | PseudoLLMErrorDetector | PmiOblCorrector | OvertaggedElementRemover |
| verbnet | WhitelistOblRuleBasedDetector | PseudoLLMErrorDetector | VerbNetFrameNetOblCorrector | OvertaggedElementRemover |
| srl | WhitelistOblRuleBasedDetector | PseudoLLMErrorDetector | BertSrlCorrector | OvertaggedElementRemover |
| llm | WhitelistOblRuleBasedDetector | OllamaLLMErrorDetector | OllamaLLMErrorCorrector | OvertaggedElementRemover |

- `method="pmi"` で `pmi_table` または `pmi_threshold` が `None` の場合は `ValueError`。
- `OvertaggedElementRemover` は引数なしの同一インスタンス設定で全手法に使う。

#### GroundTruthAligner

| Field | Detail |
|-------|--------|
| Intent | split 入力行に `_row_idx` を復元し GT 行と一意に対応付ける |
| Requirements | 4.1, 4.2, 4.3 |

**Contracts**: Service [x]

##### Service Interface
```python
ALIGN_KEY_COLUMNS: tuple[str, ...] = ("verb", "construction", "tokens", "token_ids", "sentence", "txt_file")

class AlignmentError(ValueError):
    unmatched_positions: list[int]
    ambiguous_positions: list[int]

def align(split_input: pd.DataFrame, input_sample: pd.DataFrame, ground_truth: pd.DataFrame) -> pd.DataFrame:
    """Returns split_input (unchanged values/order) with added columns `_row_idx` and `gt_construction`."""
```
- `split_input` の各行を `ALIGN_KEY_COLUMNS` の完全一致で `input_sample` の行番号に対応付け、その番号を `ground_truth["_row_idx"]` と結合する。
- 一致 0 件・複数件の行、または `_row_idx` が GT に存在しない行が1つでもあれば `AlignmentError`（該当位置を保持）。

#### ConstructionMetricsCalculator

| Field | Detail |
|-------|--------|
| Intent | 予測 construction と GT construction から指標を算出する |
| Requirements | 6.1, 6.2, 6.3, 6.4, 6.5 |

**Contracts**: Service [x]

##### Service Interface
```python
@dataclass(frozen=True)
class ConstructionMetrics:
    n_rows: int
    accuracy: float
    weighted_precision: float
    weighted_recall: float
    weighted_f1: float

@dataclass(frozen=True)
class ConstructionMetricsReport:
    primary_metric: Literal["weighted_f1"]
    all_rows: ConstructionMetrics
    obl_rows: ConstructionMetrics

def compute_metrics(pred: pd.Series, gold: pd.Series) -> ConstructionMetrics: ...
def compute_report(input_construction: pd.Series, pred: pd.Series, gold: pd.Series) -> ConstructionMetricsReport: ...
```
- construction 文字列を多クラスラベルとし、scikit-learn の `average="weighted"`, `zero_division=0` で算出する。
- `obl_rows` は入力 construction に `obl` を含む行に限定する（`WhitelistOblRuleBasedDetector` の判定と同じ基準）。
- 手法間の検定機能は持たない。

#### ThresholdSelector

| Field | Detail |
|-------|--------|
| Intent | val の sweep 結果から閾値を決定する |
| Requirements | 5.2, 5.3 |

##### Service Interface
```python
@dataclass(frozen=True)
class ThresholdSelection:
    threshold: float
    weighted_f1: float
    tie_break_rule: Literal["min_threshold"]
    n_tied: int

def select_threshold(sweep: Sequence[tuple[float, ConstructionMetricsReport]]) -> ThresholdSelection: ...
```
- `all_rows.weighted_f1` が最大の閾値のうち最小のものを選ぶ。空入力は `ValueError`。

### Scripts Layer（Batch）

| Script | Trigger / Input | Output | Idempotency & Validation |
|--------|-----------------|--------|--------------------------|
| 01_build_pmi_table.py | `--token-table`（既定: COCA 未補正トークンテーブル） | `pmi/verb_preposition_pmi.csv` | `usecols=["verb","construction"]` で読み込み、(verb, construction) 頻度表を作成して計算。ファイル不在・列不足は即時中止（2.5）。GT は読まない（2.2） |
| 02_prepare_splits.py | val/eval input、`input_sample.csv`、`manual_annotation.csv` | `splits/{split}_input.csv`（入力列のみ）、`splits/{split}_gt.csv`（`_row_idx`, `gt_construction`） | `align` の失敗で中止（4.3）。入力値は変更しない（4.1） |
| 03_run_method.py | `--method`, `--split`, `--threshold`（任意）, `--pmi-table` | `predictions/{method}_{split}.csv`（入力列 + `is_correct`, `is_fixed`）と実行条件 JSON | pmi で閾値未指定なら `selected_threshold.json` を使用、無ければ中止。llm は `check_ollama` 失敗で中止（3.7）。pmi は被覆統計を出力（2.4）。上書き保存で再実行可能（7.4） |
| 04_tune_pmi_threshold.py | val split、PMI テーブル、`--min/--max/--step`（既定 −5.0/10.0/0.25） | `pmi_threshold/val_sweep.csv`、`selected_threshold.json` | 閾値ごとに pmi パイプラインを val に適用し `compute_report`（5.1）。選択規則と同点数を記録（5.3, 5.4） |
| 05_evaluate.py | `predictions/*_eval.csv`、`splits/eval_gt.csv` | `results/{method}_eval_results.csv`（verb, 入力/出力/GT construction, is_match）、`{method}_eval_metrics.json`（指標・実行条件）、`comparison_table.{csv,md}` | eval のみを対象（4.4）。存在する手法のみ集計し、欠けた手法を警告表示（7.1–7.3） |

## Data Models

### Data Contracts & Integration
- **PMI テーブル** (`verb_preposition_pmi.csv`): `verb: str`, `preposition: str`, `verb_preposition_frequency: int`, `verb_frequency: int`, `preposition_frequency: int`, `n_tokens: int`, `pmi: float`。主キー (verb, preposition)。
- **split GT** (`{split}_gt.csv`): split 入力と同順で `_row_idx: int`, `gt_construction: str`。
- **予測** (`{method}_{split}.csv`): `BasicVerbConstructionCorrector` の出力列（verb, construction, tokens, token_ids, sentence, sentence_tokens, sentence_token_ids, txt_file, is_correct, is_fixed）。行順は split 入力と同一。
- **指標 JSON**: `method`, `split`, `gt_path`, `pmi_threshold`（pmi のみ）, `llm_model`（llm のみ）, `srl_model`（srl のみ）, `primary_metric`, `all_rows`, `obl_rows`（各 `ConstructionMetrics`）, `created_at`。
- **比較表**: 行 = 手法、列 = `n_rows`, `accuracy`, `weighted_precision`, `weighted_recall`, `weighted_f1` を全行・obl 行それぞれについて持つ。

## Error Handling

### Error Strategy
入力検証で即時失敗（fail fast）し、部分的な成果物を書き出さない。

### Error Categories and Responses
- **入力不備**: ファイル不在・必須列不足 → `FileNotFoundError` / `ValueError`（ファイル名・列名を明示）（2.5）
- **対応付け失敗**: `AlignmentError`（不一致・重複の行位置を列挙）（4.3）
- **前提未充足**: pmi 実行時に閾値未確定、`method="pmi"` で PMI テーブル未指定 → `ValueError`
- **外部依存**: Ollama 到達不可 → `ConnectionError`（3.7）、nltk コーパス未取得 → `LookupError`（`nltk.download("verbnet")` 等の案内を含む）

### Monitoring
各スクリプトは標準出力に段階ごとの件数（`BasicVerbConstructionCorrector` の既存ログ、PMI 被覆統計、閾値 sweep の進捗）を出す。

## Testing Strategy

### Unit Tests
- `VerbPrepositionMutualInformationCalculator`: 同一 (v,p) が複数 construction に現れる場合に同一 PMI、同一前置詞重複の1回計数、多重 obl の独立計算、既存単一 obl フィクスチャの値不変、NaN 規則
- `PmiOblCorrector`: 閾値境界（strict less-than）、lookup 不可・NaN で保持、tokens/token_ids の同期削除、`summarize_coverage` の計数
- `VerbNetFrameNetOblCorrector`: VerbNet ヒット・FrameNet ヒット・両方ミスの各分岐（コーパスはモック）、キャッシュ
- `GroundTruthAligner`: 正常対応、0 件・複数件で `AlignmentError`
- `ConstructionMetricsCalculator` / `ThresholdSelector`: 既知入力での weighted 指標値、obl サブセット抽出、同点時の最小閾値選択

### Integration Tests
- `build_pipeline` の各 method が表どおりのコンポーネント型を注入すること
- pmi / verbnet の小規模 CSV を `BasicVerbConstructionCorrector` に通し、行順・行数が保持され、非 obl 要素が不変であること
- スクリプト 02→04→05 を小規模フィクスチャで実行するスモークテスト（SRL/LLM はモック）

### Performance
- 01 は 1.15M 行を `usecols` 限定で読み込み、PMI テーブル作成後は再利用する。04 の sweep（既定 61 閾値 × 633 行）は PMI テーブルの再計算なしで実行する。

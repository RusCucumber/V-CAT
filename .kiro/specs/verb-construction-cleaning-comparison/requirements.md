# Requirements Document

## Project Description (Input)
verb–construction post-hoc cleaning 手法（PMI / LLM / VerbNet・FrameNet / BERT SRL）を同一条件で直接比較するための評価基盤を構築する。

1. **PMI 計算の修正**: `VerbPrepositionMutualInformationCalculator` を修正し、分子を f(v,c) ではなく f(v,p) = Σ_{c∋p} f(v,c)（トークン単位で p を含む件数。同一前置詞の重複は1回と数える）とする真の PMI(v,p) にする。f(p) も同じ数え方に揃える。既存テスト（#134 の多重 obl ケース等）を更新する。
   - 背景: 現行実装は PMI(v,p) + log2 P(c|v,p) を計算しており、珍しい construction 内の core obl を過剰に除去する（例: rely + on は v-obl[on] で 4.83、v-obl[on]-obl[in] で −0.40。真の PMI(rely,on) = 5.05）。
2. **PMI 頻度の算出元**: `data/processed/extract_verb_construction_from_coca/coca_sample_uncleaned_token_table.csv`（SRL クリーニング前の COCA トークンテーブル, 1,151,931 行）から集計する。PPMI ではなく PMI を用いる。input_sample の obl 行の (verb, construction) キー被覆率は 383/393。
3. **共通パイプライン**: 各手法を `BasicVerbConstructionCorrector` に組み込み、手法ごとの holistic な差（検出＋訂正を含む手法全体の性能）を比較する。
   - PMI / VerbNet・FrameNet / SRL: WhitelistOblRuleBasedDetector → PseudoLLMErrorDetector → 各手法（`llm_error_corrector` スロット）→ OvertaggedElementRemover
   - LLM: WhitelistOblRuleBasedDetector → OllamaLLMErrorDetector → OllamaLLMErrorCorrector → OvertaggedElementRemover（Qwen 単体では訂正のみでは困難なため、本来の検出＋訂正構成で評価する）
   - 後段の OvertaggedElementRemover は公平性のため全4手法（PMI / LLM / VerbNet・FrameNet / SRL）に等しく適用する。PMI を lookup できない行は PMI による変更を行わず、OvertaggedElementRemover の処理のみを受ける。
4. **評価データ**: `data/processed/llm_training` の val/eval split（verb 層化 50:50, 633/634 行）を用いる。GT は 9月版 `data/processed/llm_training/manual_annotation.csv`。PMI 閾値は val のみで weighted F1 最大化により選択し、eval は held-out とする。LLM は val をプロンプト調整に使用済みのため eval で評価する。VerbNet/FrameNet と SRL はパラメータなし。
5. **評価指標**: 出力 construction と GT construction の一致を多クラス分類とみなし、accuracy / weighted precision / weighted recall / weighted F1 を報告する（主指標は weighted F1）。eval 全行と obl を含む行のサブセットの両方を報告する。手法間の統計的検定は行わない（記述的比較のみ）。

**背景（過去の評価が直接比較不可だった理由）**:
- PMI: 全 1,267 行で閾値を Precision のみで選択し、PMI も同サンプルから計算していた（(v,c) の 84% が頻度1、f(v) はほぼ 10 で一定）。
- LLM: val/eval で detector と corrector を個別に評価しており、corrector は oracle 検出を前提としていた。
- VerbNet/FrameNet・SRL: GT で obl 除去があった 155 行のみを含む `obl_removed_cases.csv` で評価しており、negative 行が存在しなかった。

## Introduction
V–CAT では依存構造解析とルールで verb–construction を構築した後、BERT SRL により adjunct の obl を除去している。BERT SRL の選定にあたり PMI・LLM・VerbNet/FrameNet の3手法も予備的に検討したが、評価データ・評価指標・パイプライン構成が手法ごとに異なり、結果を直接比較できない。本機能は、PMI 計算の定義上の誤りを修正したうえで、4手法を同一の評価データ（eval split）・同一の GT（9月版 manual annotation）・同一の後処理・同一の指標で評価し、手法ごとの holistic な性能差を記述的に比較できるようにする。

## Boundary Context
- **In scope**:
  - `VerbPrepositionMutualInformationCalculator` の PMI 定義の修正と、それに依存する既存テストの更新
  - COCA 未補正トークンテーブルからの PMI 頻度集計
  - PMI / VerbNet・FrameNet / BERT SRL / LLM の各手法を、`BasicVerbConstructionCorrector` の構成で val/eval split に適用する実行手段
  - PMI 閾値の val での選択
  - GT との construction 一致に基づく指標算出と結果の保存
- **Out of scope**:
  - LLM プロンプトの再調整、BERT SRL モデルの再学習
  - GT（manual annotation）の修正・再アノテーション
  - val/eval split の再分割
  - 手法間の統計的検定
  - 本番パイプライン（`scripts/extract_verb_construction_from_coca/`）で採用する手法の変更
- **Adjacent expectations**:
  - `PMIBasedOblRemover` は修正後の PMI 定義に従って動作する（閾値の意味が変わる）
  - `WhitelistOblRuleBasedDetector`・`PseudoLLMErrorDetector`・`OllamaLLMErrorDetector`・`OllamaLLMErrorCorrector`・`BertSrlCorrector`・`OvertaggedElementRemover` の既存の振る舞いは変更しない
  - LLM 手法の実行にはローカルの Ollama サーバ（qwen3.5:9b）が稼働している必要がある

## Requirements

### Requirement 1: 動詞–前置詞 PMI の定義修正
**Objective:** As a 研究者, I want PMI が動詞と前置詞の結びつきだけを表すこと, so that construction 全体の稀少性に左右されずに adjunct 判定の閾値を解釈できる

#### Acceptance Criteria
1. The PMI Calculator shall 動詞 v と obl 前置詞 p の PMI を log2(f(v,p)·N / (f(v)·f(p))) として算出する。ここで f(v,p) は v のトークンのうち construction に obl[p] を含むものの件数とする
2. The PMI Calculator shall f(p) を、construction に obl[p] を含むトークンの件数として、f(v,p) と同じ単位（トークン単位）で算出する
3. When 1つの construction に同一前置詞の obl が複数含まれる, the PMI Calculator shall 当該トークンを f(v,p) および f(p) においてそれぞれ1回として数える
4. The PMI Calculator shall 同一の (v, p) の組に対して、それを含む construction が異なっても同一の PMI 値を与える
5. When 1つの construction に異なる前置詞の obl が複数含まれる, the PMI Calculator shall 各前置詞について独立に PMI を与える
6. If construction に obl が含まれない、または分母が 0 となる, the PMI Calculator shall 当該 PMI を欠損値とする
7. The PMI Calculator shall 既存の入出力列（`pmi_i` 等のサフィックス列）の形式を維持し、`PMIBasedOblRemover` から従来どおり利用可能とする
8. The PMI Calculator shall PMI の負値をクリップしない（PPMI を用いない）ことを本比較での既定とする

### Requirement 2: COCA 未補正トークンテーブルからの PMI 頻度算出
**Objective:** As a 研究者, I want PMI の頻度を評価データとは独立の大規模コーパスから得ること, so that 疎な評価サンプルに依存しない安定した PMI で評価できる

#### Acceptance Criteria
1. The PMI Comparison Evaluator shall PMI の頻度（f(v,p)、f(v)、f(p)、N）を `coca_sample_uncleaned_token_table.csv`（SRL クリーニング前のトークンテーブル）から集計する
2. The PMI Comparison Evaluator shall PMI 頻度の集計に GT のラベル情報を使用しない
3. When 評価対象行の (verb, 前置詞) に対応する PMI が存在しない, the PMI Comparison Evaluator shall 当該 obl を PMI によって除去しない
4. When PMI 頻度の集計が完了する, the PMI Comparison Evaluator shall val・eval それぞれで obl を含む行のうち PMI を取得できた行数と取得できなかった行数を報告する
5. If 指定されたトークンテーブルが存在しない、または必須列を欠く, the PMI Comparison Evaluator shall 処理を中止し、不足しているファイルまたは列を示すエラーを出す

### Requirement 3: 手法ごとのパイプライン構成
**Objective:** As a 研究者, I want 各手法を本来の使われ方に沿いつつ共通の前後処理で実行すること, so that 手法ごとの holistic な性能差を公平に比較できる

#### Acceptance Criteria
1. The Cleaning Comparison Evaluator shall PMI・VerbNet/FrameNet・BERT SRL の各手法を、WhitelistOblRuleBasedDetector → PseudoLLMErrorDetector → 当該手法 → OvertaggedElementRemover の順で実行する
2. The Cleaning Comparison Evaluator shall LLM 手法を、WhitelistOblRuleBasedDetector → OllamaLLMErrorDetector → OllamaLLMErrorCorrector → OvertaggedElementRemover の順で実行する
3. The Cleaning Comparison Evaluator shall OvertaggedElementRemover を4手法すべてに同一の設定で適用する
4. The PMI Corrector shall 選択された閾値未満の PMI を持つ obl を construction から除去し、tokens / token_ids も対応して更新する
5. The VerbNet/FrameNet Corrector shall VerbNet または FrameNet で当該動詞の core と判定されない前置詞の obl を construction から除去し、tokens / token_ids も対応して更新する
6. The Cleaning Comparison Evaluator shall 各手法の出力を、入力と同じ行順・行数で得る
7. If LLM 手法の実行時に Ollama サーバへ接続できない, the Cleaning Comparison Evaluator shall 当該手法の評価を中止し、接続失敗を示すエラーを出す

### Requirement 4: 評価データと GT の対応付け
**Objective:** As a 研究者, I want 全手法を同一の held-out データと最新の GT で評価すること, so that 評価条件の差が結果に混入しない

#### Acceptance Criteria
1. The Cleaning Comparison Evaluator shall 既存の val/eval split（val 633 行・eval 634 行）の入力データを変更せずに用いる
2. The Cleaning Comparison Evaluator shall 各入力行を 9月版 `manual_annotation.csv` の GT 行と一意に対応付ける
3. If 入力行に対応する GT 行が存在しない、または複数存在する, the Cleaning Comparison Evaluator shall 処理を中止し、対応付けに失敗した行を示すエラーを出す
4. The Cleaning Comparison Evaluator shall 最終的な手法間比較の指標を eval split のみで算出する
5. The Cleaning Comparison Evaluator shall val split を PMI 閾値の選択以外の目的で手法の設定に使用しない

### Requirement 5: PMI 閾値の選択
**Objective:** As a 研究者, I want PMI の閾値を eval と独立に決めること, so that PMI 手法の eval での評価が held-out となる

#### Acceptance Criteria
1. When PMI 閾値の選択が実行される, the PMI Comparison Evaluator shall 指定された範囲・刻みの各閾値について val split 上で Requirement 3.1 のパイプラインを実行し、Requirement 6 の指標を算出する
2. The PMI Comparison Evaluator shall val split 上で weighted F1 が最大となる閾値を選択する
3. If weighted F1 が最大となる閾値が複数ある, the PMI Comparison Evaluator shall 決定的な規則（例: 最小の閾値）で1つを選択し、その規則を結果に記録する
4. The PMI Comparison Evaluator shall 閾値ごとの val 指標の一覧と選択された閾値を保存する
5. When 閾値が選択された, the PMI Comparison Evaluator shall その閾値を固定して eval split を評価する

### Requirement 6: 評価指標の算出
**Objective:** As a 研究者, I want 出力 construction と GT の一致に基づく共通指標を得ること, so that 4手法を同じ尺度で比較できる

#### Acceptance Criteria
1. The Cleaning Comparison Evaluator shall 出力 construction と GT construction の一致を多クラス分類とみなし、accuracy・weighted precision・weighted recall・weighted F1 を算出する
2. The Cleaning Comparison Evaluator shall weighted F1 を主指標として結果に明示する
3. The Cleaning Comparison Evaluator shall 各指標を eval 全行と、入力 construction に obl を含む行のサブセットの両方について算出する
4. The Cleaning Comparison Evaluator shall 各集計の対象行数を指標とあわせて報告する
5. The Cleaning Comparison Evaluator shall 手法間の統計的検定を行わない

### Requirement 7: 結果の保存と再現性
**Objective:** As a 研究者, I want 評価結果と実行条件を記録すること, so that 論文執筆時に結果を再確認・再現できる

#### Acceptance Criteria
1. When 各手法の評価が完了する, the Cleaning Comparison Evaluator shall 行単位の予測（verb、入力 construction、出力 construction、GT construction、一致可否）をファイルに保存する
2. When 各手法の評価が完了する, the Cleaning Comparison Evaluator shall 指標と実行条件（手法名、データ分割、GT ファイル、PMI 閾値、LLM モデル名等）をファイルに保存する
3. When 全手法の評価が完了する, the Cleaning Comparison Evaluator shall 4手法の指標を1つの比較表として出力する
4. The Cleaning Comparison Evaluator shall 手法ごとに独立して実行・再実行できるようにする

# Research & Design Decisions

## Summary
- **Feature**: `verb-construction-cleaning-comparison`
- **Discovery Scope**: Extension（既存の `BasicVerbConstructionCorrector` 系サブパイプラインと PMI 計算モジュールへの拡張）
- **Key Findings**:
  - 現行 `VerbPrepositionMutualInformationCalculator` は分子に f(v,c) を用いており、実質 PMI(v,p) + log2 P(c|v,p) を計算している。既存テストの単一 obl フィクスチャは (v,p) が行ごとに一意のため、定義修正後も同じ期待値となり、影響は多重 obl・同一 (v,p) 複数 construction のケースに限られる。
  - `WhitelistOblRuleBasedDetector` は construction に `obl` を含む行をすべてルールエラーとし、`PseudoLLMErrorDetector` はそれを `is_correct=0` に反転する。`OllamaLLMErrorDetector` もルールエラー行は LLM に問い合わせず `is_correct=0` とする。したがって全4手法で「obl を含む行はすべて corrector に渡る」点は共通で、LLM 手法のみ obl を含まない行についても LLM 検出＋訂正が走る。
  - val/eval split（`val_input.csv` / `eval_input.csv`）は `_row_idx` を持たないが、入力列（verb, construction, tokens, token_ids, sentence, txt_file）で `input_sample.csv` と照合すると val 633 / eval 634 行すべてが一意に対応し、その行番号が 9月版 `manual_annotation.csv` の `_row_idx` と一致する（verb/sentence 不一致 0 件）。

## Research Log

### PMI 定義と既存テストへの影響
- **Context**: 要件 1（真の PMI(v,p) への修正）
- **Sources Consulted**: `src/vsf_freq_counter/pipeline/verb_construction_association_calculator.py`、`tests/test_verb_construction_association_calculator.py`、COCA 未補正トークンテーブルでの実測
- **Findings**:
  - 現行: f(v,p) := 当該行の `verb_construction_frequency`、f(p) := Σ_rows vcf × (行内の p の出現数)、N := Σ vcf。
  - 実測（COCA 未補正トークンテーブル）: rely+on は construction により 4.83（v-obl[on]）〜 −1.57（v-obl[on]-comp[to-inf]）と変動、真の PMI(rely,on)=5.05。place+on も 2.69 〜 −3.50 に対し真値 3.53。
  - 同一前置詞重複トークンは 1,151,931 中 2,279（0.2%）。
  - 既存テスト `_make_vp_freq_table` は (v,p) が行ごとに一意 → 修正後も期待値不変。多重 obl テスト（`test_vp_mi_multi_obl_*`）は期待値再計算が必要。
- **Implications**: (v,p) 集計テーブルを一次成果物として計算し、`pmi_i` 列はそこからの lookup で埋める設計にする。`PMIBasedOblRemover` は列契約が不変のため改修不要だが閾値の意味が変わる。

### PMI 頻度の算出元とキー被覆
- **Context**: 要件 2
- **Sources Consulted**: `coca_sample_uncleaned_token_table.csv`（1,151,931 行, 列: verb, construction, tokens, token_ids, sentence, sentence_tokens, sentence_token_ids, txt_file）、`verb_construction_lists_raw/`
- **Findings**:
  - raw frequency list（49,450 行）では input_sample の obl 行の (verb, construction) 被覆は 273/393 に留まるが、トークンテーブルでは 383/393（eval: 184/188）。
  - 未被覆例: `v-obl[WITH]`（大文字）、`v-obl[during]-obl[during]`、稀な組合せ。(verb, prep) 単位の lookup にすることで construction 表記揺れの影響はさらに減る。
  - 既存の obl 正規表現は `obl\[([a-z]+)\]` で、大文字前置詞は obl として認識されない。
- **Implications**: lookup キーは (verb, preposition)。正規表現は既存のものを踏襲し、大文字等でマッチしない obl は「PMI 取得不可 → 除去しない」扱い（要件 2.3）。

### 検出段の挙動
- **Context**: 要件 3（パイプライン構成）
- **Sources Consulted**: `rule_based_detector.py`、`llm_error_detector.py`、`verb_construction_corrector.py`
- **Findings**:
  - `OllamaLLMErrorDetector.detect` は `is_correct=0` で初期化し、`_is_rule_error=False` の行のみ LLM に問い合わせる。
  - `verb_construction_corrector.main()` の既定構成は `WhitelistRuleBasedDetector` だが、本比較では要件どおり `WhitelistOblRuleBasedDetector` を用いる。
  - `OvertaggedElementRemover` は `is_correct==0` かつ verb argument 3 個以上の行のみ削減する。
- **Implications**: `BasicVerbConstructionCorrector` を改修せず、構成（DI）だけで4手法を表現できる。

### 既存 corrector の要素–トークン対応規約
- **Context**: 要件 3.4, 3.5（tokens/token_ids の同期更新）
- **Sources Consulted**: `BertSrlCorrector._apply_srl`、`OvertaggedElementRemover.correct`
- **Findings**: どちらも「construction の i 番目の要素 ↔ `indexed_token` のソート済み i 番目のキー」という対応規約で要素とトークンを同時に削除し、`is_fixed=1` を立てる。
- **Implications**: 新規 corrector も同じ規約に従い、共通基底クラスで実装を共有する。

### VerbNet / FrameNet
- **Context**: 要件 3.5
- **Sources Consulted**: `explore/nltk-verbnet-#144` ブランチ `scripts/evaluate_rule_based_obl_removing/evaluate_verbnet_framenet_obl_removing.py`（commit a42f7dd）、ローカル `~/nltk_data/corpora/{verbnet,framenet_v17}`
- **Findings**:
  - 判定規則: VerbNet の当該 lemma の全クラスの FRAME/SYNTAX/PREP の value に前置詞が含まれれば core。含まれなければ FrameNet の lemma.v LU の例文で、前置詞で始まる FE スパンが Core FE であれば core。いずれでもなければ non-core（除去）。
  - `nltk` 3.9.4 は環境にインストール済みだが `pyproject.toml` に未宣言（探索ブランチでのみ追加）。コーパスデータはローカルに存在。
  - FrameNet の例文走査は重く、(lemma, prep) 単位のキャッシュが必須。
  - VerbNet の PREP は選択制限（例: spatial）のみで value を持たない場合があり、core を見落とす可能性がある。
- **Implications**: 予備探索の判定規則を忠実に移植する（比較対象は「当時検討した手法」であるため）。`nltk` を依存に追加し、コーパス未取得時は明示エラー。

### 評価データの対応付け
- **Context**: 要件 4
- **Sources Consulted**: `scripts/build_llm_dataset/07_create_val_eval_dataset.py`、`data/processed/llm_training/*.csv`
- **Findings**: split は `balanced_sample_manual.csv` の `_row_idx` で `input_sample.csv` から入力行を取り出して作成されている。split ファイルには `_row_idx` が残っていないが、入力列一致で一意に復元できることを確認した（上記 Summary）。
- **Implications**: 対応付けは入力列の完全一致による `_row_idx` 復元とし、0 件・複数件はエラー（要件 4.3）。

## Architecture Pattern Evaluation

| Option | Description | Strengths | Risks / Limitations | Notes |
|--------|-------------|-----------|---------------------|-------|
| A. 既存パイプラインへの DI | 新規 corrector を `LLMErrorCorrector` 実装として追加し、`BasicVerbConstructionCorrector` の構成で手法を切り替える | 本番と同じ実行経路、既存コード無改修、SRL と同一条件 | `LLMErrorCorrector` という名前と PMI/VerbNet の性質が一致しない | 採用 |
| B. 評価専用の独立実装 | スクリプト内で各手法を直接呼ぶ | 自由度が高い | 本番経路と乖離し公平性が崩れる | 不採用 |
| C. `PMIBasedOblRemover`（頻度表ベース）を流用 | 頻度表に対して除去し再集計 | 既存クラス | トークン単位の出力が得られず GT と行対応できない | 不採用 |

## Design Decisions

### Decision: PMI の一次成果物を (verb, preposition) テーブルにする
- **Context**: 要件 1.1–1.5, 2.3
- **Alternatives Considered**:
  1. 現行どおり行単位の `pmi_i` 列のみを出力
  2. (verb, preposition) 単位の PMI テーブルを公開メソッドで返し、`calculate` はそれを lookup して `pmi_i` を埋める
- **Selected Approach**: 2
- **Rationale**: 要件 1.4（同一 (v,p) に同一値）を構造的に保証でき、トークン単位 corrector の lookup にもそのまま使える。
- **Trade-offs**: 公開 API が1つ増える。
- **Follow-up**: 多重 obl テストの期待値を再計算する。

### Decision: 新規 corrector は共通基底 `OblFilterCorrector` を持つ
- **Context**: 要件 3.4, 3.5
- **Alternatives Considered**:
  1. PMI / VerbNet それぞれ独立実装
  2. obl 要素の走査・要素とトークンの同期削除・`is_fixed` 付与を基底に集約し、具象は「(verb, prep) を残すか」の判定のみ実装
- **Selected Approach**: 2
- **Rationale**: 両手法の違いは判定関数のみ。要素–トークン対応規約の重複実装を避ける。
- **Trade-offs**: 抽象層が1段増える。

### Decision: 評価ロジックはパッケージ内モジュール、実行はスクリプト
- **Context**: 要件 4–7
- **Alternatives Considered**:
  1. すべて `scripts/` の番号付きスクリプトに実装
  2. 対応付け・指標・閾値選択を `src/vsf_freq_counter/evaluation/` に置き、スクリプトは I/O と CLI のみ
- **Selected Approach**: 2
- **Rationale**: 閾値選択（val）と最終評価（eval）で同じ指標関数を共有する必要があり、番号付きファイル名は通常 import できない。パッケージ側は pytest で直接テストできる。
- **Trade-offs**: パッケージに評価用サブパッケージが増える。

### Decision: 閾値同点時は最小閾値を選ぶ
- **Context**: 要件 5.3
- **Selected Approach**: weighted F1 最大の閾値のうち最小値。
- **Rationale**: 閾値が小さいほど除去が少なく保守的。決定的であり再現可能。

## Risks & Mitigations
- 大規模 CSV（561MB）の読み込み — `usecols=["verb", "construction"]` で読み込み、PMI テーブルを一度だけ CSV に保存して再利用する。
- VerbNet 判定の取りこぼし（選択制限のみの PREP） — 予備探索と同一規則であることを明記し、改良は Out of scope とする。
- LLM 実行時間（eval 634 行、qwen3.5:9b） — 手法ごとに独立実行可能にし、予測 CSV を保存して再評価時に再推論しない。
- Ollama 接続失敗時に既存コードがリトライ後に黙って既定値を返す可能性 — 実行前にヘルスチェックを行い失敗時は中止する。
- `transformers` / `torch` は `pyproject.toml` 未宣言（間接依存）— 本 spec では変更せず既存 SRL 実行経路を踏襲する。

## References
- `src/vsf_freq_counter/pipeline/verb_construction_association_calculator.py` — PMI 現行実装
- `src/vsf_freq_counter/pipeline/verb_construction_correction_modules/` — 検出・訂正モジュール群
- `scripts/extract_verb_construction_from_coca/02_clean_token_table.py` — SRL 本番構成（Whitelist-Obl → Pseudo → BertSrl → Overtagged）
- commit a42f7dd（`explore/nltk-verbnet-#144`）— VerbNet/FrameNet 判定規則の原典
- commit 396e839 — SRL-BERT 予備評価スクリプト
- [NLTK corpus HOWTO: VerbNet / FrameNet](https://www.nltk.org/howto/corpus.html) — コーパス API

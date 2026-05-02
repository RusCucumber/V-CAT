# 要件文書

## はじめに

本仕様は、Ollama の Qwen3.5:9b モデルを用いた動詞構文タグ（verb construction tag）のエラー検出・訂正パイプラインの要件を定義する。本パイプラインは、VSF 抽出結果を含む CSV を入力として受け取り、(a) ルールベースのエラー検出、(b) LLM ベースのエラー検出、(c) LLM ベースのエラー訂正の 3 段階モジュール構成でエラーを処理し、`is_correct`・`is_fixed` ラベルと訂正済み構文タグを付与した CSV を出力する。

---

## 要件

### 要件 1: CSV 入出力形式

**目的:** NLP 研究者として、既存の VSF 抽出データ形式に準拠した CSV をそのまま入力として与え、訂正済みラベルを付与した CSV を取得したい。これにより既存データパイプラインとの統合コストを最小化できる。

#### 受け入れ基準

1. The Verb Error Correction Pipeline shall 入力 CSV として `verb`, `construction`, `tokens`, `token_ids`, `sentence`, `sentence_tokens`, `sentence_token_ids`, `txt_file` の 8 列を含むファイルを受け取る。
2. When パイプライン処理が完了した場合, the Verb Error Correction Pipeline shall `is_correct` および `is_fixed` 列を追加した CSV ファイルを出力する。
3. When エラー行が訂正された場合, the Verb Error Correction Pipeline shall 出力 CSV の `construction`, `tokens`, `token_ids` 列を訂正済みの値で上書きする。
4. When エラーが検出されなかった行の場合, the Verb Error Correction Pipeline shall 入力の `construction`, `tokens`, `token_ids` 列の値をそのまま出力に保持する。
5. If 必須列のいずれかが入力 CSV に存在しない場合, the Verb Error Correction Pipeline shall エラーを発生させ処理を中断する。
6. The Verb Error Correction Pipeline shall 出力 CSV の行順を入力 CSV と同一に保つ。

---

### 要件 2: 内部データ表現（indexed カラム）

**目的:** NLP 研究者として、LLM がトークンとそのインデックスを対応付ける際のリソース消費を最小化したい。これにより LLM へ渡すプロンプトが簡潔になり推論コストを削減できる。

#### 受け入れ基準

1. The Verb Error Correction Pipeline shall パイプライン内部処理において `tokens` 列と `token_ids` 列を統合した `indexed_token` 列を生成する。`indexed_token` の要素は `{token_id: token, ...}` の辞書形式とする。
2. The Verb Error Correction Pipeline shall パイプライン内部処理において `sentence_tokens` 列と `sentence_token_ids` 列を統合した `indexed_sentence_token` 列を生成する。`indexed_sentence_token` の要素は `{token_id: token, ...}` の辞書形式とする。
3. The Verb Error Correction Pipeline shall LLM へのプロンプト構築に際して `indexed_token` および `indexed_sentence_token` を使用し、元の 4 列（`tokens`, `token_ids`, `sentence_tokens`, `sentence_token_ids`）を直接 LLM に渡さない。
4. The Verb Error Correction Pipeline shall 出力 CSV には元の列形式（`tokens`, `token_ids`, `sentence_tokens`, `sentence_token_ids`）を復元して含める。

---

### 要件 3: ルールベースのエラー検出モジュール

**目的:** NLP 研究者として、明らかなタグ形式エラーを LLM 呼び出しなしに高速に検出したい。これにより LLM の呼び出し回数を削減しコストと処理時間を抑制できる。

#### 受け入れ基準

1. The Rule-Based Detection Module shall `construction` 列の構文構造部において `v`, `vcop`, `obj`, `comp`, `obl`, `compound:prt` 以外の要素が含まれる行を無効（invalid）と判定する（有効な構文タグの定義は `src/prompts/annotation_system_prompt.md` に従う）。
2. The Rule-Based Detection Module shall `construction` 列の構文構造部において `compound:prt` を除いた動詞引数要素（`obj`, `obl`, `comp` 等）の数が 3 以上となる行を無効と判定する。
3. When 行が無効と判定された場合, the Rule-Based Detection Module shall その行を「ルールベースエラー行」としてフラグ付けし、後続の LLM エラー検出モジュールの処理対象から除外する。
4. When 行が有効と判定された場合, the Rule-Based Detection Module shall その行を後続の LLM エラー検出モジュールへ渡す。
5. The Rule-Based Detection Module shall 補助タグとして `[bare-inf]`, `[-ing]`, `[-ed]`, `[to-inf]`, `[that]` 以外の形式が `comp` に付加されている場合、または `obl`・`compound:prt` に前置詞以外が付加されている場合、その行を無効と判定する。

---

### 要件 4: LLM ベースのエラー検出モジュール

**目的:** NLP 研究者として、ルールでは捕捉しきれない意味的・文脈的な `construction` ラベルのエラーを LLM で検出したい。これにより手動確認のコストを削減し、データ品質を向上できる。

#### 受け入れ基準

1. The LLM-Based Detection Module shall ルールベースエラー検出モジュールが有効と判定した行のみを処理対象とする。
2. The LLM-Based Detection Module shall LLM への問い合わせにおいて `construction` ラベルの正誤判定のみを求め、`tokens` および `token_ids` の検証は含めない。
3. When 処理対象行を LLM に問い合わせた場合, the LLM-Based Detection Module shall 各行について `is_correct` の値（1: 正確、0: エラーあり）のみを LLM から取得し、CSV 全体の返却は求めない。
4. The LLM-Based Detection Module shall ルールベースエラーとして検出された行に対しては `is_correct = 0` を自動的に設定し、LLM への問い合わせを行わない。
5. The LLM-Based Detection Module shall LLM へ渡すプロンプトを `src/prompts/` ディレクトリ配下のファイルから読み込み、プロンプトファイルのパスを設定として変更可能にする。
6. The LLM-Based Detection Module shall 1 回の LLM 呼び出しで処理する入力 CSV の行数を `BATCH_SIZE` 変数で設定できるようにする。
7. The LLM-Based Detection Module shall Ollama の Qwen3.5:9b モデルを使用し、think モードを無効にして推論を実行する。
8. The LLM-Based Detection Module shall LLM 呼び出しパラメータとして `temperature=0.7`, `top_p=0.8`, `top_k=20`, `min_p=0.0`, `presence_penalty=1.5`, `repetition_penalty=1.0` を使用する。
9. If LLM のレスポンスが有効な形式で返却されない場合, the LLM-Based Detection Module shall リトライを実行する。

---

### 要件 5: LLM ベースのエラー訂正モジュール

**目的:** NLP 研究者として、ルールベースおよび LLM ベースで検出されたエラーを自動訂正したい。これにより手動でのタグ修正作業を削減しデータ整備を効率化できる。

#### 受け入れ基準

1. The LLM-Based Correction Module shall `is_correct = 0` と判定された全行（ルールベース・LLM ベース双方の検出結果を含む）を訂正対象とする。
2. When 訂正対象行を LLM に問い合わせた場合, the LLM-Based Correction Module shall `construction`, `tokens`, `token_ids` の 3 列を訂正した結果を出力に反映し、`is_fixed = 1` を設定する。
3. When `is_correct = 1` と判定された行の場合, the LLM-Based Correction Module shall `is_fixed = 0` を設定し訂正処理をスキップする。
4. The LLM-Based Correction Module shall LLM へ渡すプロンプトを `src/prompts/` ディレクトリ配下のファイルから読み込み、プロンプトファイルのパスを設定として変更可能にする。
5. The LLM-Based Correction Module shall 1 回の LLM 呼び出しで処理する入力 CSV の行数を `BATCH_SIZE` 変数で設定できるようにする。
6. The LLM-Based Correction Module shall Ollama の Qwen3.5:9b モデルを使用し、think モードを無効にして推論を実行する。
7. The LLM-Based Correction Module shall LLM 呼び出しパラメータとして `temperature=0.7`, `top_p=0.8`, `top_k=20`, `min_p=0.0`, `presence_penalty=1.5`, `repetition_penalty=1.0` を使用する。
8. If LLM のレスポンスが有効な形式で返却されない場合, the LLM-Based Correction Module shall リトライを実行する。

---

### 要件 6: パイプライン構成とモジュール配置

**目的:** NLP 研究者として、各モジュールが明確に分離された構成で実装されていることを望む。これにより個別モジュールの交換・拡張・テストが容易になる。

#### 受け入れ基準

1. The Verb Error Correction Pipeline shall ルールベース検出、LLM ベース検出、LLM ベース訂正の 3 モジュールをパイプライン形式で順次実行するオーケストレーターを持つ。
2. The Verb Error Correction Pipeline shall 各モジュールを `src/vsf_freq_counter/pipeline/verb_construction_correction_modules/` ディレクトリ配下に独立したファイルとして配置する。
3. The Verb Error Correction Pipeline shall オーケストレーターを `src/vsf_freq_counter/pipeline/` ディレクトリ直下に配置する。
4. The Verb Error Correction Pipeline shall 入力 CSV パスおよび出力 CSV パスを実行時引数として受け取る。
5. The Verb Error Correction Pipeline shall 処理の各ステップで進捗情報を標準出力に出力する。

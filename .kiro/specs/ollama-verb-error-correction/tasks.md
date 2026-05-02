# 実装計画

- [ ] 1. ルールベースエラー検出モジュールの実装
- [x] 1.1 (P) construction 文字列パーサー関数の実装
  - `-` で結合された構文要素文字列をブラケット深度トラッキングにより要素単位に分割する関数を実装する
  - `compound:prt[up]`、`comp[bare-inf]`、`obl[to]-obl[for]` などネストを含む複合要素を正しく扱う
  - モジュールレベル関数として実装してテスト容易性を確保する
  - 正常系（`v-obj-comp[bare-inf]` → `["v", "obj", "comp[bare-inf]"]`）とエッジケースのユニットテストを記述する
  - _Requirements: 3.1, 3.2, 3.5_

- [x] 1.2 ホワイトリスト・引数カウント・補助タグ検証ロジックの実装
  - 有効な base_element（v, vcop, obj, comp, obl, compound:prt）によるホワイトリスト検証ロジックを実装する
  - compound:prt を除く動詞引数要素（obj, obl, comp）のカウントが 3 以上の場合を無効と判定するロジックを実装する
  - comp の補助タグが有効セット（bare-inf, -ing, -ed, to-inf, that）以外のときを無効と判定するロジックを実装する
  - obl / compound:prt の補助タグが前置詞以外（英小文字のみでない、または COMP 補助タグ）のときを無効と判定するロジックを実装する
  - 各判定ルールの有効・無効パターンに対するユニットテストを記述する
  - _Requirements: 3.1, 3.2, 3.5_

- [x] 1.3 RuleBasedDetector 抽象クラスと具体クラスの作成
  - ABCMeta パターンで `detect(df)` インターフェースを定義し、`_is_rule_error` 列（bool）の付与を保証する
  - DataFrame 全行に検証ロジックを適用して `_is_rule_error` 列を付与して返す具体クラスを実装する
  - `__call__` を `detect` のエイリアスとして実装する
  - `verb_construction_correction_modules/__init__.py` を作成してサブパッケージを初期化する
  - サンプル DataFrame を用いた `_is_rule_error` 列の値検証インテグレーションテストを記述する
  - _Requirements: 3.3, 3.4, 6.2_

- [ ] 2. エラー検出用プロンプトと LLM エラー検出モジュールの実装
- [ ] 2.1 (P) エラー検出用システムプロンプトの作成
  - construction ラベルの正誤を二値判定するプロンプトを `src/prompts/error_detection_system_prompt.md` として作成する
  - バッチ内の各行について `indexed_token`, `indexed_sentence_token`, `construction`, `sentence`, `verb` を含む入力形式を定義し、`tokens` / `token_ids` 生の列は含めない
  - `{"results": [0, 1, ...]}` JSON 形式（要素数 = バッチ行数、値は 0 または 1）でのレスポンスを要求するよう定義する
  - _Requirements: 4.2, 4.3, 4.5_

- [ ] 2.2 (P) OllamaDetectionConfig と OllamaLLMErrorDetector の実装
  - url, model, temperature, top_p, top_k, min_p, presence_penalty, repetition_penalty, max_retries, timeout, batch_size, system_prompt_path を持つ設定データクラスを作成する
  - `_is_rule_error=True` の行はスキップして自動的に `is_correct=0` を設定するロジックを実装する
  - BATCH_SIZE 行ごとに `indexed_token`, `indexed_sentence_token` を使用して Ollama `/api/chat` へ httpx でリクエストを送信するバッチ処理を実装する
  - Qwen3.5:9b モデルの think モード無効と推論パラメータ（temperature=0.7, top_p=0.8, top_k=20, min_p=0.0, presence_penalty=1.5, repetition_penalty=1.0）を設定する
  - `_parse_json_results()` で JSON コードブロック抽出・長さ・値域（0 または 1）を検証する
  - パース失敗時にリトライし、max_retries 超過時はバッチ全行を `is_correct=0` とする保守的フォールバックを実装する
  - _Requirements: 2.3, 4.1, 4.4, 4.6, 4.7, 4.8, 4.9_

- [ ] 3. LLM エラー訂正モジュールの実装
- [ ] 3.1 (P) 訂正レスポンス CSV パーサーと indexed_token 変換の実装
  - LLM が返す `row_id, construction, indexed_token` の 3 列 CSV を解析して必須列・行数・row_id 連番（0〜N-1）を検証する関数を実装する
  - row_id に欠損・重複・範囲外がある場合は None を返すよう実装する
  - indexed_token 文字列を `ast.literal_eval` で `dict[int, str]` に変換し、JSON キー文字列（`{"1": "see"}`）を int キーに正規化する
  - row_id ソートによる positional mapping を実装してバッチ内の行並べ替えに対応する
  - パース失敗・`ast.literal_eval` 失敗の各ケースに対するユニットテストを記述する
  - _Requirements: 5.2, 5.8_

- [ ] 3.2 OllamaCorrectionConfig と OllamaLLMErrorCorrector の実装
  - url, model, temperature, top_p, top_k, min_p, presence_penalty, repetition_penalty, max_retries, timeout, batch_size, system_prompt_path を持つ設定データクラスを作成する
  - `is_correct=1` の行をスキップして `is_fixed=0` を設定するロジックを実装する
  - BATCH_SIZE 行ごとに 0-based row_id を付与して `indexed_token`, `indexed_sentence_token` を使用して Ollama へ訂正リクエストを送信するバッチ処理を実装する
  - 設定で変更可能なパスから `annotation_system_prompt.md` を読み込む訂正プロンプト設定を実装する
  - パース失敗時にリトライし、max_retries 超過時は元の値を保持して `is_fixed=0` とするフォールバックを実装する
  - _Requirements: 2.3, 5.1, 5.3, 5.4, 5.5, 5.6, 5.7, 5.8_

- [ ] 4. オーケストレーターの実装
- [ ] 4.1 indexed 列の生成・復元処理の実装
  - `str_safe_literal_list_eval` / `int_safe_literal_list_eval` で tokens / token_ids を解析して `indexed_token = {token_id: token, ...}` 辞書を生成する前処理を実装する
  - sentence_tokens / sentence_token_ids を同様に処理して `indexed_sentence_token` を生成する前処理を実装する
  - LEC が更新した `indexed_token` 列から `list(d.values())` を `tokens`、`list(d.keys())` を `token_ids` として復元する後処理を実装する（tokens / token_ids を更新する唯一の箇所）
  - 前処理・後処理のラウンドトリップ正確性をユニットテストで検証する
  - _Requirements: 2.1, 2.2, 2.4_

- [ ] 4.2 パイプライン逐次実行・入力検証・CSV I/O・CLI の実装
  - 入力 CSV に 8 必須列（verb, construction, tokens, token_ids, sentence, sentence_tokens, sentence_token_ids, txt_file）が揃っているか検証し、不足時に ValueError を発生させる
  - ABCMeta で VerbConstructionCorrector 抽象クラスを定義し、`@property` で 3 サブコンポーネントを保持する具体クラスを実装する
  - ルールベース検出 → LLM 検出 → LLM 訂正の順で 3 モジュールを逐次実行するオーケストレーションを実装する
  - 各ステップの進捗情報（検出エラー数・バッチ処理状況・訂正件数）を標準出力に出力する
  - 内部作業列（indexed_token, indexed_sentence_token, _is_rule_error）を出力から除外し、入力 8 列 + is_correct + is_fixed の列順で CSV を保存する
  - `--input` と `--output` の実行時引数を受け取る `main()` 関数を実装して `python -m vsf_freq_counter.pipeline.verb_construction_corrector` 形式で実行可能にする
  - _Requirements: 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 6.1, 6.3, 6.4, 6.5_

- [ ] 5. テストの実装
- [ ] 5.1 (P) construction パーサーとルールベース検出のテスト
  - `_split_syntax_elements()` の正常系（`v-obj-comp[bare-inf]` → 3 要素など）とエッジケース（compound:prt[up]、ネスト不正）のユニットテストを記述する
  - ホワイトリスト違反・引数カウント超過・comp 補助タグ不正・obl 前置詞以外の各無効判定ケースのユニットテストを記述する
  - サンプル DataFrame を用いた `_is_rule_error` 列の値検証インテグレーションテストを記述する
  - _Requirements: 3.1, 3.2, 3.3, 3.4, 3.5_

- [ ] 5.2 (P) indexed 列処理と LLM エラー検出のテスト
  - `_build_indexed_columns()` と `_restore_columns()` のラウンドトリップテストを記述する
  - `_parse_json_results()` の正常形式・JSON コードブロック形式・不正形式（長さ不一致・値域外）のユニットテストを記述する
  - httpx モックを使って OllamaLLMErrorDetector の正常 JSON・不正 JSON・リトライ挙動・max_retries 超過フォールバックをテストする
  - _Requirements: 2.1, 2.2, 2.4, 4.1, 4.4, 4.6, 4.7, 4.8, 4.9_

- [ ] 5.3 (P) LLM エラー訂正のテスト
  - `_parse_correction_csv()` の正常 CSV・row_id 不整合（欠損・重複・範囲外）・列不足・行数不一致のユニットテストを記述する
  - indexed_token JSON キー文字列（`{"1": "see"}`）の int 正規化ロジックをテストする
  - httpx モックを使って OllamaLLMErrorCorrector の正常 CSV・不正 CSV・リトライ挙動・max_retries 超過フォールバックをテストする
  - _Requirements: 5.1, 5.2, 5.3, 5.5, 5.6, 5.7, 5.8_

- [ ] 5.4 パイプライン E2E テスト
  - サンプル CSV（必須 8 列）を入力として VerbConstructionCorrector の `correct()` を実行し、Ollama 呼び出しを httpx モックで置き換える
  - 出力 CSV の列構成（10 列）・行数・行順・is_correct / is_fixed 値が期待通りであることを検証する
  - 必須列が不足した入力 CSV を与えたとき ValueError が発生することを検証する
  - _Requirements: 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 4.3, 5.2, 5.3_

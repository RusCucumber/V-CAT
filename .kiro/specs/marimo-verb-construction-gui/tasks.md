# 実装計画

## 要件カバレッジ注記

- **Requirement 6.3**（PyInstaller スタンドアロン配布）: design.md の Non-Goals にて「別 issue (#25 サブタスク)」として明示的に除外済み。本タスク群のスコープ外。

---

- [ ] 1. marimo 依存関係を追加してプロジェクトセットアップを行う
  - `uv run marimo run src/notebook.py` の起動コマンドが動作することを確認する
  - `src/notebook.py` を新規作成し、marimo notebook として認識されるファイルヘッダーを設定する
  - _Requirements: 6.1, 6.2_

- [ ] 2. パイプライン初期化とリアクティブ状態管理の基盤を実装する

- [ ] 2.1 spaCy モデルのキャッシュ付きパイプライン初期化を実装する
  - `@mo.persistent_cache` デコレータを用いた `load_pipeline()` 関数を定義し、モデルロードを初回のみ実行する
  - `BasicMultiFileVSFProcessor` インスタンスを `processor` 変数として notebook スコープに公開する
  - `.marimo_cache/` にディスクキャッシュが生成されることを確認する
  - _Requirements: 6.4_

- [ ] 2.2 token_table・freq_table・current_thread のリアクティブ状態を宣言する
  - `mo.state(None)` を用いて `token_table`・`freq_table`・`current_thread` の getter/setter ペアを宣言する
  - `results_state` cell を `processing` cell より前に配置し、setter が後続セルから参照できる状態を確立する
  - 初期値はすべて `None` に設定する
  - _Requirements: 2.4_

- [ ] 3. フォルダ選択と実行ボタンの UI を実装する

- [ ] 3.1 (P) フォルダ選択 UI を実装する
  - `mo.ui.file_browser(selection_mode="directory", multiple=False)` で `folder_input` コンポーネントを定義する
  - `folder_input.path(0)` が `pathlib.Path` を返すことを確認する
  - tkinter `filedialog` は marimo web ランタイムと競合するため使用せず、`mo.ui.file_browser` のみで代替する
  - _Requirements: 1.1, 1.2, 1.3_

- [ ] 3.2 (P) Run ボタンを実装する
  - `mo.ui.run_button(label="Run Analysis")` で `process_button` コンポーネントを定義する
  - `process_button.value` がクリック時 `True` になり、実行後に自動リセットされることを確認する
  - _Requirements: 2.1_

- [ ] 4. 解析処理の非同期実行・進捗表示・エラーハンドリングを実装する

- [ ] 4.1 Run ボタンゲートと前回スレッド停止ロジックを実装する
  - `mo.stop(not process_button.value)` でボタン未クリック時はセル実行を早期終了する
  - `current_thread` state を参照し、前回スレッドが存在する場合は `should_exit = True` でキャンセルする
  - 新スレッド起動直後に `set_current_thread(thread)` を呼び出してスレッド参照を state 経由で永続化する
  - _Requirements: 2.2_

- [ ] 4.2 バックグラウンド処理・進捗コールバック・エラーハンドリングを実装する
  - `mo.Thread` を使い `process_folder()` をバックグラウンドで実行し UI をノンブロッキングにする
  - スレッド関数内で `mo.status.progress_bar()` を生成し（外部から渡さず内部生成）、`progress_callback` として `process_folder()` に渡して進捗を表示する
  - `FileNotFoundError`・`NotADirectoryError`・`ValueError` をキャッチし `mo.callout(kind="danger")` でインラインエラー表示する
  - 成功時に `set_token_table(result_token_table)` と `set_freq_table(result_freq_table)` を呼び出して後続セルへ結果を伝播する
  - _Requirements: 1.4, 2.2, 2.3, 2.4, 2.5_

- [ ] 5. 頻度表ビューと CSV 保存を実装する

- [ ] 5.1 (P) 頻度表のインタラクティブビューを実装する
  - `freq_table` が `None` の場合は `mo.stop()` で表示をスキップする
  - `freq_table.reset_index()` を呼び出したうえで `mo.ui.dataframe()` に渡し、カラムソートおよびフィルタリングが可能なインタラクティブ表示にする（MultiIndex 表示バグ回避のため `reset_index()` は必須）
  - `verb_construction`・`frequency`・`normalized` 系の列が表示列に含まれることを確認する
  - _Requirements: 3.1, 3.2, 3.3, 3.4_

- [ ] 5.2 (P) CSV ダウンロードボタンを実装する
  - `freq_table` が `None` の場合はボタンを非表示にする
  - `mo.download()` を使い `freq_table.to_csv(index=True)` の結果をファイルとしてダウンロード提供する
  - CSV 書き込み失敗時は `mo.callout(kind="danger")` で失敗理由をユーザーに通知する
  - _Requirements: 4.1, 4.2, 4.3, 4.4_

- [ ] 6. コンコーダンス閲覧とハイライト表示を実装する

- [ ] 6.1 (P) ハイライト HTML 生成関数を実装する
  - `sentence_tokens`・`token_ids`・`sentence_token_ids` を受け取り `<mark>` タグ付き HTML 文字列を返す純粋関数 `highlight_sentence()` を実装する
  - `ast.literal_eval()` で各引数の文字列表現をリストに変換する
  - XSS 対策として各トークンに `html.escape()` を適用してから `<mark>` タグを付与する
  - `token_ids` と `sentence_token_ids` の集合差分でハイライト対象トークンを特定する
  - _Requirements: 5.3, 5.4_

- [ ] 6.2 verb_construction ドロップダウンセレクターを実装する
  - `freq_table` が `None` の場合はコンポーネントを非表示にする
  - `freq_table.index.get_level_values("verb_construction").unique().tolist()` をオプションとして `mo.ui.dropdown()` を定義し、`construction_selector` として公開する
  - _Requirements: 5.1_

- [ ] 6.3 コンコーダンスビューのハイライト表示を実装する
  - `construction_selector.value` が変化するたびにリアクティブ再実行されるセルを実装する
  - `token_table` から選択された `verb_construction` に一致する行を抽出し `highlight_sentence()` で HTML に変換する
  - `mo.Html()` で生成した HTML を表示し、例文が存在しない場合は「例文が見つかりません」に相当するメッセージを表示する
  - _Requirements: 5.2, 5.5_

- [ ] 7. highlight_sentence 関数のユニットテストを実装する
  - 1トークンのハイライト・複数トークンのハイライトの正常系テストを `tests/test_notebook.py` に実装する
  - HTML 特殊文字（`<`・`>`・`&`）を含むトークンが正しくエスケープされることを確認するテストを実装する
  - `sentence_token_ids` の部分集合でない `token_ids` を入力したときの挙動を確認するテストを実装する
  - 不正な文字列入力に対して `ValueError` が発生することを確認するテストを実装する
  - _Requirements: 5.3, 5.4_

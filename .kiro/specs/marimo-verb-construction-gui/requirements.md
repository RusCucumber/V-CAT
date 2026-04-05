# Requirements Document

## Introduction

VSF Freq Counter の marimo notebook GUI は、研究者がコードを書かずに `.txt` ファイルからVSF（Verb Subcategorization Frame）頻度リストを生成・閲覧・保存できるリアクティブなデスクトップアプリを提供する。フォルダ選択・解析実行・頻度表確認・CSV保存・コンコーダンス閲覧の一連のワークフローを、ブラウザ上で動作する marimo notebook インターフェースで完結させる。

## Requirements

### Requirement 1: フォルダ選択

**Objective:** 研究者として、解析対象の `.txt` ファイルが格納されたフォルダをGUI上で指定したい。コードを変更せずに任意のコーパスを解析できるようにするため。

#### Acceptance Criteria

1. The VSF Freq Counter App shall テキスト入力フィールドにフォルダパスを直接入力できる UIコンポーネントを表示する。
2. When ユーザーが Browse ボタンをクリックしたとき, the VSF Freq Counter App shall システムのフォルダ選択ダイアログ（tkinter `filedialog.askdirectory()`）を開く。
3. When フォルダ選択ダイアログでフォルダが選択されたとき, the VSF Freq Counter App shall 選択されたフォルダパスをテキスト入力フィールドに反映する。
4. If 指定されたフォルダが存在しないか `.txt` ファイルを含まない場合, the VSF Freq Counter App shall エラーメッセージを表示し、処理を開始しない。

---

### Requirement 2: 解析処理の実行

**Objective:** 研究者として、フォルダ内の全 `.txt` ファイルをまとめて解析したい。個別にファイルを指定する手間なく、コーパス全体のVSF頻度を一括で得るため。

#### Acceptance Criteria

1. The VSF Freq Counter App shall フォルダパスが入力されたあとに有効化される「Run」ボタン（`mo.ui.run_button()`）を表示する。
2. When ユーザーが Run ボタンをクリックしたとき, the VSF Freq Counter App shall `MultiFileVSFProcessor.process_folder()` を呼び出して解析を開始する。
3. While 解析処理が実行中のとき, the VSF Freq Counter App shall 現在処理中のファイル名と進捗（処理済みファイル数 / 総ファイル数）を表示する。
4. When 解析が完了したとき, the VSF Freq Counter App shall `token_table` と `freq_table` の両 DataFrame をセッション内に保持し、後続のビュー・保存コンポーネントへ渡す。
5. If 解析中にエラーが発生した場合, the VSF Freq Counter App shall エラー内容を画面に表示し、部分的な結果が利用されないよう処理を中断する。

---

### Requirement 3: 頻度表の表示

**Objective:** 研究者として、生成された VSF 頻度表をインタラクティブに閲覧・フィルタリングしたい。どの動詞構造が多く出現するかをすばやく把握するため。

#### Acceptance Criteria

1. When 解析が完了したとき, the VSF Freq Counter App shall `freq_table` を `mo.ui.dataframe()` で表示する。
2. The VSF Freq Counter App shall 頻度表でのカラムソートおよびフィルタリング操作をサポートする。
3. The VSF Freq Counter App shall `freq_table` に少なくとも `verb_construction`・`frequency`・`normalized` の各列を含む。
4. While 解析が完了していない場合, the VSF Freq Counter App shall 頻度表ビューを表示しない（または空の状態を示す）。

---

### Requirement 4: 頻度表の保存

**Objective:** 研究者として、生成した頻度表を CSV ファイルとして保存したい。他のツールやレポートで結果を活用するため。

#### Acceptance Criteria

1. When 解析が完了したとき, the VSF Freq Counter App shall 保存ボタン（`mo.ui.button()`）を有効化する。
2. When ユーザーが保存ボタンをクリックしたとき, the VSF Freq Counter App shall システムのファイル保存ダイアログ（tkinter `filedialog.asksaveasfilename()`）を開く。
3. When ユーザーが保存先ファイルパスを確定したとき, the VSF Freq Counter App shall `freq_table` を指定パスに CSV 形式で書き出す。
4. If ファイルの書き出しに失敗した場合, the VSF Freq Counter App shall 失敗の理由をユーザーに通知する。

---

### Requirement 5: コンコーダンス閲覧（ハイライト表示）

**Objective:** 研究者として、特定の動詞構造が使われた例文を文脈付きで閲覧したい。頻度データの質的検証や、教材作成用の用例収集を効率化するため。

#### Acceptance Criteria

1. When 解析が完了したとき, the VSF Freq Counter App shall `freq_table` 中のユニークな `verb_construction` 一覧をドロップダウン（`mo.ui.dropdown()`）に表示する。
2. When ユーザーがドロップダウンで `verb_construction` を選択したとき, the VSF Freq Counter App shall 該当構造を含む全例文を `mo.Html()` で表示する。
3. The VSF Freq Counter App shall 例文中で選択された `verb_construction` に属するトークンを `<mark>` タグでハイライト表示する。
4. The VSF Freq Counter App shall `token_table` の `sentence_tokens`・`token_ids`・`sentence_token_ids` 列を用いてハイライト対象トークンを特定する。
5. If 選択された `verb_construction` に対応する例文が存在しない場合, the VSF Freq Counter App shall 「例文が見つかりません」に相当するメッセージを表示する。

---

### Requirement 6: 依存関係と配布

**Objective:** 研究者として、追加セットアップなしにアプリを起動したい。インストール手順を最小化して非エンジニアにも配布できるようにするため。

#### Acceptance Criteria

1. The VSF Freq Counter App shall `pyproject.toml` に `marimo >= 0.10.0` を依存関係として含む。
2. The VSF Freq Counter App shall `uv run marimo run src/notebook.py` コマンドで起動できる。
3. Where PyInstaller によるスタンドアロン配布が必要な場合, the VSF Freq Counter App shall `src/launcher.py` と `notebook.spec` を用いてスタンドアロンバイナリとしてビルドできる。
4. The VSF Freq Counter App shall spaCy モデル（`en_ud_L1_combined_trf`・`en_core_web_sm`）をアプリ起動時の `imports` セルで一度だけロードする。

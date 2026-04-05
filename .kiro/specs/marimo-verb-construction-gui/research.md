# Research & Design Decisions

---
**Purpose**: marimo API 調査結果および設計上の判断根拠を記録する。

---

## Summary

- **Feature**: `marimo-verb-construction-gui`
- **Discovery Scope**: Extension（既存パイプラインへの新規 GUI レイヤー追加）
- **Key Findings**:
  - `mo.ui.file_browser(selection_mode="directory")` が tkinter `filedialog` を完全に代替でき、web ランタイムとの競合も回避できる
  - spaCy モデルのロードは `@mo.persistent_cache` で永続キャッシュすることで再起動を跨いで一回限りに制限できる
  - 長時間処理は `mo.Thread` + `mo.status.progress_bar()` の組み合わせで実現し、標準 `threading.Thread` は使用不可
  - `mo.ui.dataframe()` は MultiIndex DataFrame に既知の不具合があるため `reset_index()` が必須

---

## Research Log

### Topic 1: marimo ファイル選択 UI

- **Context**: 要件 1 はフォルダ選択ダイアログを求める。当初 plan.md は `tkinter.filedialog.askdirectory()` を想定していた。
- **Sources Consulted**:
  - [marimo File Browser API](https://docs.marimo.io/api/inputs/file_browser/)
  - [GitHub Issue #1478](https://github.com/marimo-team/marimo/issues/1478)
- **Findings**:
  - marimo はブラウザベースのローカルサーバーとして動作するため tkinter ウィンドウとの共存が困難
  - `mo.ui.file_browser(selection_mode="directory")` がディレクトリ選択に対応
  - `directory.path(0)` で `pathlib.Path` を取得可能
  - local / S3 / GCS / Azure に対応
- **Implications**: 要件 1 の Browse ボタン・tkinter ダイアログを `mo.ui.file_browser()` に置き換え。設計の変更点として design.md に記載。

---

### Topic 2: 長時間処理（スレッディング）

- **Context**: 要件 2 は解析中の進捗表示を求める。`process_folder()` はブロッキング処理。
- **Sources Consulted**:
  - [marimo Status API](https://docs.marimo.io/api/status/)
  - [GitHub Issue #8402](https://github.com/marimo-team/marimo/issues/8402)
  - [mo.Thread Control Flow](https://docs.marimo.io/api/control_flow/)
- **Findings**:
  - `mo.Thread`（標準 `threading.Thread` の代替）のみがフロントエンドと通信可能
  - `mo.status.progress_bar()` はスレッド関数の内部で生成することで確実に更新される（外部から渡すと既知の問題で更新されない場合がある: Issue #8402）
  - `thread.should_exit` でセルが無効化された際のクリーンアップが可能
- **Implications**: `processing` セルは `mo.Thread` でラップし、`progress_callback` を `mo.status.progress_bar()` の更新で実装する。

---

### Topic 3: `mo.ui.run_button()` によるゲーティング

- **Context**: 要件 2 は明示的ボタンクリックのみで処理を開始させる。
- **Sources Consulted**:
  - [Run Button API](https://docs.marimo.io/api/inputs/run_button/)
  - [Control Flow - mo.stop](https://docs.marimo.io/api/control_flow/)
- **Findings**:
  - `mo.stop(not button.value, mo.md("..."))` で依存セルの実行を条件付きでブロック
  - `run_button.value` はクリック後 `True` になり、実行完了後に自動リセット
  - これにより「フォルダパスが変わっただけで再解析される」問題を防止
- **Implications**: `processing` セルの先頭で `mo.stop(not process_button.value)` を呼ぶ。

---

### Topic 4: spaCy モデルの永続キャッシュ

- **Context**: 要件 6 は spaCy モデルをアプリ起動時に一度だけロードすることを求める。
- **Sources Consulted**:
  - [Expensive Notebooks Guide](https://docs.marimo.io/guides/expensive_notebooks/)
  - [Caching API](https://docs.marimo.io/api/caching/)
- **Findings**:
  - `@mo.persistent_cache` デコレータでディスクキャッシュが生成され、再起動後もモデルロードをスキップ
  - `@mo.cache`（インメモリ）はセッション内でのみ有効
  - autorun 無効化はセルの実行設定で可能だが、`@mo.persistent_cache` が推奨
  - `EnUdL1CombinedTrfParser()` のインスタンス化は副作用（`spacy.load()`）を含むため、関数でラップしてキャッシュする
- **Implications**: `imports` セルで `load_pipeline()` 関数を定義し `@mo.persistent_cache` を適用。

---

### Topic 5: `mo.ui.dataframe()` と MultiIndex

- **Context**: `BasicVSFFrequencyTableSummarizer` の返り値は `(verb, construction, verb_construction)` の MultiIndex を持つ。
- **Sources Consulted**:
  - [DataFrame API](https://docs.marimo.io/api/inputs/dataframe/)
  - [GitHub Issue #5085](https://github.com/marimo-team/marimo/issues/5085)
- **Findings**:
  - 無名 MultiIndex 列の表示に既知バグあり（Issue #5085）
  - `reset_index()` を事前に呼ぶことで確実に回避可能
  - `reset_index()` 後は `verb`, `construction`, `verb_construction` が通常の列として追加される
- **Implications**: `freq_table_view` セルでは `mo.ui.dataframe(freq_table.reset_index())` を使用。

---

### Topic 6: CSV 保存

- **Context**: 要件 4 はファイル保存ダイアログ + CSV 書き出しを求める。
- **Sources Consulted**:
  - [mo.download API](https://docs.marimo.io/api/outputs/#marimo.download)
- **Findings**:
  - `mo.download(data, filename="...", mimetype="text/csv")` でブラウザダウンロード相当の保存が可能
  - ローカル実行時にはダウンロードリンクとして機能し、デスクトップに保存される
  - ファイルパスを直接指定して `df.to_csv(path)` で書き出すことも可能（ローカル実行前提）
- **Implications**: `save_button` セルでは `mo.download()` を使用してブラウザUIで保存パスを決定させる。pandas の `to_csv(index=True)` で MultiIndex を保持した形式で出力。

---

## Architecture Pattern Evaluation

| Option | Description | Strengths | Risks / Limitations | Notes |
|--------|-------------|-----------|---------------------|-------|
| Option B: 新規 `notebook.py` | marimo セルで構成された単一ファイルの reactive notebook | 既存コードへの変更ゼロ、リアクティブDAGで依存管理が自動 | marimo の学習コスト | 採用 |
| Option A: `app.py` 拡張 | Flet アプリに marimo ロジックを追加 | ファイル数増加なし | Flet と marimo は UI ランタイムが競合、non-starter | 却下 |
| Option C: 段階実装 | Phase 1 基本機能 → Phase 2 コンコーダンス | リスク分散 | 現 issue #27 のスコープで Phase 1+2 を一括実装できる | 参考程度 |

---

## Design Decisions

### Decision: tkinter を `mo.ui.file_browser()` で置き換え

- **Context**: plan.md と要件 1 は tkinter ダイアログを想定していたが、marimo の web ランタイムと競合することが判明。
- **Alternatives Considered**:
  1. tkinter `filedialog` — web ランタイムとのウィンドウ競合リスクあり
  2. `mo.ui.text()` でパスを手入力のみ — UX が劣る
  3. `mo.ui.file_browser(selection_mode="directory")` — marimo ネイティブ、UX・安全性ともに優位
- **Selected Approach**: `mo.ui.file_browser(selection_mode="directory")`
- **Rationale**: marimo の設計思想に沿った API を使用することで、OS 間の互換性問題を回避しつつ、ディレクトリ選択 UX を提供できる。
- **Trade-offs**: 要件 1.2 の「Browse ボタン + tkinter ダイアログ」という記述から乖離するが、機能的に同等以上を実現する。
- **Follow-up**: 要件 1 の受け入れ基準は `mo.ui.file_browser()` の動作で満たされることを実装時に確認。

### Decision: `@mo.persistent_cache` による spaCy モデルキャッシュ

- **Context**: spaCy モデルのロードは数十秒を要する。marimo のリアクティブ再実行でモデルが繰り返しロードされると UX が著しく低下する。
- **Alternatives Considered**:
  1. セル autorun 無効化 — 設定依存で再現性が低い
  2. `@mo.cache`（インメモリ） — セッション内のみ有効、再起動で失う
  3. `@mo.persistent_cache` — ディスクキャッシュ、再起動後も有効
- **Selected Approach**: `@mo.persistent_cache` で `load_pipeline()` 関数をラップ
- **Rationale**: 研究者がアプリを頻繁に再起動する使用パターンにおいて、初回以降のロード時間を排除できる。
- **Trade-offs**: キャッシュディレクトリ（`.marimo_cache/`）がプロジェクトルートに生成される。

### Decision: `mo.Thread` + `mo.status.progress_bar()` で長時間処理

- **Context**: `process_folder()` は大規模コーパスで数分を要する可能性がある。UI ブロッキングを避ける必要がある。
- **Selected Approach**: `mo.Thread` でバックグラウンド実行し、`mo.status.progress_bar()` を thread 関数内部で生成して進捗を表示。
- **Rationale**: 標準 `threading.Thread` では marimo フロントエンドへの通知ができない（Issue #8402 より）。
- **Trade-offs**: スレッドの例外ハンドリングを明示的に実装する必要がある。

---

## Risks & Mitigations

- `mo.ui.file_browser` のディレクトリ選択 UX は OS 環境により異なる可能性 — 受け入れ基準をパス取得の正確性に絞る
- `mo.Thread` の例外がフロントエンドに伝播しない場合、処理失敗がサイレントになるリスク — thread 関数内で try/except し、`mo.callout()` でエラー表示するステート変数を用意
- spaCy モデルキャッシュが古くなった際の無効化 — モデル更新時は `.marimo_cache/` を手動削除するドキュメントを追加

---

## References

- [marimo File Browser API](https://docs.marimo.io/api/inputs/file_browser/)
- [marimo Status API - progress_bar](https://docs.marimo.io/api/status/)
- [marimo run_button API](https://docs.marimo.io/api/inputs/run_button/)
- [marimo Control Flow - mo.stop](https://docs.marimo.io/api/control_flow/)
- [marimo Caching API](https://docs.marimo.io/api/caching/)
- [marimo Expensive Notebooks Guide](https://docs.marimo.io/guides/expensive_notebooks/)
- [marimo mo.download](https://docs.marimo.io/api/outputs/#marimo.download)
- [GitHub Issue #5085 - Unnamed MultiIndex](https://github.com/marimo-team/marimo/issues/5085)
- [GitHub Issue #8402 - Progress bar threading](https://github.com/marimo-team/marimo/issues/8402)

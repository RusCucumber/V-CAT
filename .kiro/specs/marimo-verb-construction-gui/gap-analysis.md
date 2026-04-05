# ギャップ分析: marimo-verb-construction-gui

**分析日**: 2026-04-04  
**対象ブランチ**: `feat/notebookpy-marimo-app-implementation-#27`  
**参照 Issue**: #25（親）、#27（当該）

---

## 1. 要件-資産マッピング

| 要件 | 対応する既存資産 | ギャップ区分 |
|------|----------------|-------------|
| フォルダ選択 UI（テキスト入力 + Browse ボタン） | なし | **Missing** — `notebook.py` 未作成 |
| Browse ダイアログ（tkinter） | Python stdlib に `tkinter` 組み込み | ✅ 利用可能（追加依存なし） |
| Run ボタンで `process_folder()` を起動 | `BasicMultiFileVSFProcessor.process_folder()` 実装済み（進捗コールバック対応） | **Missing** — `notebook.py` 未作成 |
| 進捗表示（ファイル数 / 処理中ファイル名） | `process_folder(progress_callback)` の `Callable[[int, int, str], None]` インターフェース実装済み | **Missing** — marimo 側の表示セルが未作成 |
| 頻度表インタラクティブビュー | `BasicVSFFrequencyTableSummarizer` が `freq_table` を返す（MultiIndex: `verb/construction/verb_construction`、列: `*_frequency`, `normalized_*_frequency`） | **Missing** — `mo.ui.dataframe()` ラッパー未作成 |
| 頻度表 CSV 保存 | なし（pandas `DataFrame.to_csv()` は利用可能） | **Missing** — tkinter 保存ダイアログ + 保存ロジック未作成 |
| `verb_construction` ドロップダウン | `freq_table` の MultiIndex から `verb_construction` 取得可能 | **Missing** — `mo.ui.dropdown()` セル未作成 |
| コンコーダンス ハイライト表示 | `BasicVerbConstructionTokenTableBuilder` が `sentence_tokens`, `token_ids`, `sentence_token_ids` 列を生成済み | **Missing** — ハイライトロジック・`mo.Html()` セル未作成 |
| `marimo` 依存関係 | `flet>=0.80.1` は `pyproject.toml` に存在するが `marimo` は**未追加** | **Missing** — `pyproject.toml` 更新必要 |
| spaCy モデルの一回ロード | `EnUdL1CombinedTrfParser.__init__()` でモデルロード（`spacy.prefer_gpu()`） | **Constraint** — marimo の `imports` セルを正しく配置しないと起動ごとに再ロードされる |

---

## 2. 既存コードベースの主要コンポーネント

### 2-1. 完全実装済み・再利用可能

| クラス | ファイル | ポイント |
|--------|---------|---------|
| `BasicMultiFileVSFProcessor` | `pipeline/multi_file_vsf_processor.py` | `process_folder(folder_path, progress_callback)` → `(token_table, freq_table)` を返す。フォルダ不在・txt なし・動詞なし の3エラーを raise |
| `TxtFileDocumentLoader` | `pipeline/document_loader.py` | `.txt` → `list[str]`（max_length チャンク分割） |
| `VerbTypeTaggedVSFConstructor` | `pipeline/vsf_constructor.py` | `EnUdL1CombinedTrfParser` 初期化時にモデルロード |
| `BasicVerbConstructionTokenTableBuilder` | `pipeline/verb_construction_token_table_builder.py` | 列: `verb`, `construction`, `tokens`, `token_ids`, `sentence`, `sentence_tokens`, `sentence_token_ids` |
| `BasicVSFFrequencyTableMaker` | `pipeline/vsf_frequency_table_maker.py` | `min_frequency=None` 推奨（全件保持）で `MultiFileVSFProcessor` と使用 |
| `BasicVSFFrequencyTableSummarizer` | `pipeline/vsf_frequency_table_summarizer.py` | MultiIndex 付き `freq_table` を返す |

### 2-2. 既存だが置き換え対象

| ファイル | 現状 | 対処 |
|---------|------|------|
| `src/app.py` | Flet カウンターデモのみ | 変更不要（marimo は別ファイル `notebook.py` で追加） |

---

## 3. 技術的ギャップと制約

### Gap 1: `marimo` 未インストール
- `pyproject.toml` に `marimo >= 0.10.0` を追加する必要がある。
- `flet` は `pyproject.toml` に残留するが、本 GUI の動作には不要（削除は別 issue で検討）。

### Gap 2: `notebook.py` が存在しない
- `src/notebook.py` を新規作成する必要がある。
- 既存の `src/app.py`（Flet）とは独立したファイルとして追加。

### Gap 3: marimo リアクティブモデルと長時間処理の整合
- **制約**: marimo はセルの依存グラフを自動追跡し、依存値が変化すると再実行する。
- spaCy モデルロード（数十秒〜数分）が `imports` セル外で再実行されると UX が破綻する。
- **対処**: `imports` セルで `EnUdL1CombinedTrfParser` インスタンスを生成しキャッシュ。`mo.ui.run_button()` により `processing` セルは明示的クリック時のみ実行される設計。

### Gap 4: freq_table の MultiIndex と `mo.ui.dataframe()` の互換性
- `BasicVSFFrequencyTableSummarizer` の返り値は MultiIndex（`verb`, `construction`, `verb_construction`）付き。
- `mo.ui.dataframe()` は通常の RangeIndex を前提とする場合があるため、`reset_index()` が必要な可能性がある。
- **Research Needed**: marimo の `mo.ui.dataframe()` が MultiIndex DataFrameを適切に表示できるか確認。

### Gap 5: tkinter と marimo の共存
- marimo はブラウザベース（ローカルサーバー）で動作するが、Python バックエンドは通常の CPython プロセス。
- tkinter の `filedialog` はバックエンド側（Python プロセス）で呼び出せるため、技術的な競合は低い。
- ただし macOS では tkinter ウィンドウが前面に出ない場合がある（`root.lift()` / `root.attributes('-topmost', True)` で対処可能）。
- **Research Needed**: `uv run marimo run` 環境での tkinter ダイアログの動作確認。

### Gap 6: ハイライトロジックの実装
- `token_table` の `sentence_tokens`（文字列表現の list）と `token_ids`（文字列表現の list）を parse して `<mark>` 包みHTMLを生成する関数が未実装。
- `ast.literal_eval()` または正規表現で文字列からリストを復元する処理が必要。

---

## 4. 実装アプローチの評価

### Option A: 既存コンポーネントを拡張
- `src/app.py`（Flet）に marimo セルを追加
- **却下**: 責務が混在し、Flet と marimo は UI フレームワークとして競合する。

### Option B: 新規ファイルを作成（推奨）
- `src/notebook.py` を新規作成し、`BasicMultiFileVSFProcessor` を依存として呼び出す。
- `pyproject.toml` に `marimo >= 0.10.0` を追加。
- 既存コードへの変更なし → 既存テストへの影響ゼロ。

**Trade-offs**:
- ✅ 既存パイプラインへの変更なし（リグレッションリスクなし）
- ✅ `process_folder()` の進捗コールバックをそのまま利用可能
- ✅ marimo リアクティブモデルに最適化した設計が可能
- ❌ `src/` に新ファイルが増加（ただし issue #27 の明示的な要求）

### Option C: ハイブリッド（段階的実装）
- Phase 1: `notebook.py` で基本機能（フォルダ選択・処理・頻度表表示）
- Phase 2: コンコーダンス閲覧・ハイライト表示
- Phase 3: PyInstaller バンドル（`launcher.py` + `notebook.spec`）
- Issue #27 のスコープは Phase 1 + 2。Phase 3 は別 issue（plan.md 参照）。

---

## 5. 実装複雑度とリスク評価

| 区分 | 評価 | 根拠 |
|------|------|------|
| **工数** | **M（3〜7日）** | marimo の学習コスト + ハイライトロジック実装 + tkinter 統合確認 |
| **リスク** | **Medium** | marimo × tkinter の共存・MultiIndex 表示の未確認点あり。コアパイプラインは安定 |

---

## 6. デザインフェーズへの推奨事項

1. **採用アプローチ**: Option B（新規 `src/notebook.py` 作成）
2. **優先確認事項（Design フェーズで深掘り）**:
   - `mo.ui.dataframe()` に MultiIndex DataFrame を渡した際の表示挙動（`reset_index()` 要否）
   - `uv run marimo run` 環境での tkinter ダイアログの動作（macOS / Linux / Windows）
   - marimo の `mo.state()` または `mo.ui.run_button()` を用いた長時間処理の状態管理パターン
3. **スコープ外（別 issue）**: `launcher.py` / `notebook.spec`（PyInstaller バンドル）は issue #27 の範囲外

---

## 7. Research Needed リスト

| # | 調査項目 | 優先度 |
|---|---------|--------|
| R1 | `mo.ui.dataframe()` と MultiIndex pandas DataFrame の互換性 | 高 |
| R2 | marimo バックエンドから tkinter `filedialog` を呼び出す際の OS 別動作 | 中 |
| R3 | marimo `imports` セルの再実行防止メカニズム（キャッシュ戦略） | 高 |
| R4 | `mo.ui.run_button()` を使った非同期/スレッド処理との統合パターン | 中 |

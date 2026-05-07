# Technology Stack

## Architecture

NLPパイプラインを中心としたレイヤードアーキテクチャ。文書ロード → 構文解析 → VSF構築 → 頻度集計の順で処理が流れる。デスクトップGUIはmarimoノートブックとして実装される。加えて、抽出データの品質保証を目的としたLLMベースのデータ品質パイプラインが`scripts/`に独立して存在する（Anthropic API でアノテーション → Ollama でローカル評価）。

## Core Technologies

- **Language**: Python 3.11.9（`.python-version`でピン留め）
- **NLP Framework**: spaCy 3.5.x（カスタムモデル `en_ud_L1_combined_trf` + `en_core_web_sm`）
- **GUI Framework**: marimo >= 0.22.4（`src/notebook.py` をインタラクティブノートブックGUIとして使用
- **Data Processing**: pandas 2.3+
- **Package Manager**: uv（`uv.lock`でロック）
- **Build Tool**: PyInstaller >= 6.19.0（実行可能バイナリのバンドル。Nuitka および Flet は廃止済み）

## Key Libraries

- **spaCy**: 構文解析・依存関係解析（`spacy.prefer_gpu()`でGPU対応）
- **pandas**: VSF頻度テーブルの生成・操作
- **marimo**: インタラクティブノートブックGUI
- **anthropic >= 0.52.0**: Claude API（`claude-haiku-4-5`）によるVSF抽出ラベルの自動アノテーション
- **httpx**: OllamaローカルAPIへのHTTPアクセス（`/api/chat`エンドポイント）
- **scikit-learn**: LLM評価スクリプトでのaccuracy・precision/recall/F1算出
- **python-dotenv**: `.env`ファイルによるAPIキー管理

## Development Standards

### Type Safety
- mypy 1.16+（`ignore_missing_imports = true`）
- 型ヒントを全関数・メソッドに明示

### Code Quality
- Ruff（linting + formatting、line-length=119、`py311`ターゲット）
- 選択ルール: `E, W, F, I, C90`（`E203`は除外）

### Testing
- pytest + pytest-mock
- テストファイルは`tests/`に配置、`test_*.py`命名

## Development Environment

### Required Tools
- uv（パッケージ管理）
- Python 3.11.9

### Common Commands
```bash
# 依存関係インストール
uv sync

# テスト実行
uv run pytest

# Lint & Format
uv run ruff check src/
uv run ruff format src/

# 型チェック
uv run mypy src/

# ノートブックアプリ起動
uv run marimo run src/notebook.py
```

## Key Technical Decisions

- **カスタムspaCyモデル**: `en_ud_L1_combined_trf`はHugging Faceからwhlで直接インストール。第二言語学習者コーパスに最適化されたUDタグセット使用
- **lemmatizer分離**: カスタムモデルにlemmatizer未実装のため、`en_core_web_sm`からパイプ追加
- **GPU優先**: `spacy.prefer_gpu()`によりGPU利用可能時に自動切替
- **marimoノートブック**: Flet/Nuitkaを廃止しmarimoへ移行。`src/notebook.py`がGUIエントリーポイントとして機能
- **二段階LLMアノテーション**: Claude APIでグランドトゥルース生成 → Ollamaローカルモデルで同タスクを評価。外部APIとローカル推論を役割分担
- **3段階エラー訂正**: メインパッケージ内の`VerbConstructionCorrector`がRuleBasedDetector → LLMErrorDetector → LLMErrorCorrectorを順次呼び出す。各コンポーネントは同一抽象クラスパターンで実装され、テスト可能な単位に分離されている

---
_Document standards and patterns, not every dependency_

# Technology Stack

## Architecture

NLPパイプラインを中心としたレイヤードアーキテクチャ。文書ロード → 構文解析 → VSF構築 → 頻度集計の順で処理が流れる。デスクトップGUIはFletによりPythonコードのまま実装される。

## Core Technologies

- **Language**: Python 3.11.9（`.python-version`でピン留め）
- **NLP Framework**: spaCy 3.5.x（カスタムモデル `en_ud_L1_combined_trf` + `en_core_web_sm`）
- **GUI Framework**: Flet 0.80+（クロスプラットフォームデスクトップアプリ）; marimo >= 0.10.0（`src/notebook.py` を追加 GUI エントリーポイントとして併存）
- **Data Processing**: pandas 2.3+
- **Package Manager**: uv（`uv.lock`でロック）
- **Build Tool**: Nuitka（実行可能バイナリのコンパイル）

## Key Libraries

- **spaCy**: 構文解析・依存関係解析（`spacy.prefer_gpu()`でGPU対応）
- **pandas**: VSF頻度テーブルの生成・操作
- **flet**: デスクトップGUIコンポーネント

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

# アプリ起動
uv run flet run src/app.py

# バイナリビルド
bash nuitka_build.sh
```

## Key Technical Decisions

- **カスタムspaCyモデル**: `en_ud_L1_combined_trf`はHugging Faceからwhlで直接インストール。第二言語学習者コーパスに最適化されたUDタグセット使用
- **lemmatizer分離**: カスタムモデルにlemmatizer未実装のため、`en_core_web_sm`からパイプ追加
- **GPU優先**: `spacy.prefer_gpu()`によりGPU利用可能時に自動切替
- **Nuitkaビルド**: 配布用にPythonコードを実行可能バイナリへコンパイル

---
_Document standards and patterns, not every dependency_

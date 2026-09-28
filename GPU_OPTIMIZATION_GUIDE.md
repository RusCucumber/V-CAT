# GPU Optimization Guide for spaCy NLP Pipeline

## 問題の概要

**調査結果（2026-09-28）:**

spaCy の`en_ud_L1_combined_trf` パーサーが **CPU-only モード** で実行されていました。

### 診断結果
```
GPU 診断結果:
- CUDA Available: True (Tesla T4, 15.6 GB)
- PyTorch: 2.10.0+cu128 ✓ (GPU対応)
- spacy.prefer_gpu(): False ✗ (GPU初期化失敗)
- Thinc Ops: NumpyOps (CPU専用)
- GPU Memory Used: 0.00 GB ✗
```

## 根本原因

1. **spaCy がCPU専用ビルドでインストールされていた**
   - `spacy.prefer_gpu()` が False を返す
   - Thinc が NumpyOps（CPU演算）を使用

2. **依存関係の不足**
   - `torch` が明示的に依存関係に含まれていなかった
   - spaCy の transformer バックエンドが GPU を利用できない

## 実装済みの解決策

### 1. pyproject.toml の更新 ✓

GPU 依存関係を追加しました：

```toml
dependencies = [
  # ...
  "cupy-cuda12x>=13.0.0",    # 必須: Thinc の GPU バックエンド
  "torch>=2.0.0",            # GPU対応 PyTorch
  "thinc[gpu]>=8.1.0",       # GPU対応 Thinc backend
]
```

**重要**: CuPy は Thinc が CUDA GPU を使用するために **必須** です

### 2. parser.py の改善 ✓

GPU 初期化ロジックを強化しました：

**新機能:**
- `_initialize_gpu_env()` 関数で GPU 対応を確認・初期化
- 詳細なログ出力でGPU状態をトレース
- フォールバック機構で CUDA_VISIBLE_DEVICES の設定
- エラーハンドリングで問題を特定

**使用時の出力例:**
```
INFO:vsf_freq_counter.pipeline.vsf_constructor_modules.parser:GPU successfully enabled via spacy.prefer_gpu()
INFO:vsf_freq_counter.pipeline.vsf_constructor_modules.parser:BatchProcessingEnUdL1CombinedTrfParser initialized with GPU acceleration (batch_size=64)
```

## セットアップ手順

### 必須: 環境の再構築

```bash
cd /home/ubuntu/development/vsf-freq-counter
rm uv.lock  # ロックファイルをリセット
uv sync
```

このコマンドで新しい依存関係がインストールされます：
- `torch>=2.0.0` — GPU対応 PyTorch
- `thinc[gpu]>=8.1.0` — GPU対応 Thinc
- **`cupy-cuda12x>=13.0.0` — 重要: Thinc が GPU を使用するために必須**

⚠️ CuPy はコンパイルが必要なため、インストールに数分～10分かかる可能性があります。

### 推奨: GPU の利用確認

スクリプト実行時にログを確認：

```bash
# ログレベルをDEBUGに設定
export LOG_LEVEL=INFO
uv run python scripts/extract_verb_construction_from_coca/01_extract_uncleaned_token_table.py
```

GPU が有効な場合、出力に以下が表示されます：
```
GPU successfully enabled via spacy.prefer_gpu()
```

### GPU メモリのリアルタイム監視

別ターミナルで実行：

```bash
# NVIDIA GPU 監視（1秒ごと）
nvidia-smi --query-gpu=memory.used,memory.free,utilization.gpu \
           --format=csv,nounits -l 1

# または、より詳細な監視
watch -n 1 nvidia-smi
```

## パフォーマンス期待値

### GPU使用時の改善

| メトリクス | CPU | GPU |
|-----------|-----|-----|
| バッチ処理速度 | ~2-5 sent/s | ~50-100 sent/s |
| GPU メモリ使用 | N/A | ~3-5 GB（batch_size=64） |
| CPU 使用率 | 100% | ~20% |

### T4 GPU での推奨設定

`01_extract_uncleaned_token_table.py` での設定：

```python
CHUNK_SIZE = 512      # 512文を一度に処理
BATCH_SIZE = 64       # バッチサイズ（コメント参照）

# 注記: "T4 16GB では batch_size=64 まで安全"
# OOM 発生時は batch_size を 32 に下げる
```

## トラブルシューティング

### Case 0: spacy.prefer_gpu() が False を返す（最重要）

**原因**: CuPy がインストールされていない

**確認方法:**
```bash
uv run python -c "import cupy; print('CuPy OK')"
# ImportError が出る場合は CuPy が未インストール
```

**解決策:**
```bash
# オプション A: pyproject.toml に追加して uv sync
cd /home/ubuntu/development/vsf-freq-counter
rm uv.lock
uv sync

# オプション B: 直接インストール
uv pip install cupy-cuda12x
```

**なぜ CuPy が必要か:**
- Thinc の CUDA GPU バックエンドは CuPy に依存している
- PyTorch だけではなく、CuPy も必要
- `require_gpu()` が「CuPy がない」エラーを出す場合は、これが原因

### Case 1: GPU が認識されていない

```bash
# 確認方法
uv run python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}')"
```

**解決策:**
- ドライバ確認: `nvidia-smi --version`
- CUDA ツールキット確認: `nvcc --version`
- PyTorch 再インストール:
  ```bash
  uv pip uninstall torch
  uv pip install torch==2.14.0+cu130  # 環境に合わせて調整
  ```

### Case 2: OOM (Out of Memory) エラー

**メッセージ例:**
```
CUDA out of memory. Tried to allocate X.XX GiB
```

**解決策:**
```python
# parser.py 内の batch_size を削減
BATCH_SIZE = 32  # 64 から削減
CHUNK_SIZE = 256 # 512 から削減
```

### Case 3: spacy.prefer_gpu() が False を返す

```bash
# 詳細診断
uv run python -c "
import spacy
print(f'prefer_gpu result: {spacy.prefer_gpu()}')

from thinc.api import get_current_ops
ops = get_current_ops()
print(f'Ops type: {type(ops).__name__}')
"
```

**よくある原因と対策:**

| 原因 | 対策 |
|------|------|
| PyTorch がGPU対応でない | `uv pip install torch[cuda]` |
| thinc がGPU対応でない | `uv pip install 'thinc[gpu]>=8.1.0'` |
| NVIDIA ドライバが古い | `nvidia-smi --query-gpu=driver_version` で確認、更新 |
| 複数の PyTorch インスタンス | `uv pip list \| grep torch` で確認、重複削除 |

## GitHub Workflow での GPU 対応（オプション）

CI/CD で GPU を利用する場合（将来の検討用）：

```yaml
# .github/workflows/gpu-extract.yml
runs-on: ubuntu-latest
with:
  gpu: true  # 有効化
  
steps:
  - run: nvidia-smi
  - run: uv run python scripts/extract_verb_construction_from_coca/01_extract_uncleaned_token_table.py
```

## パフォーマンス検証スクリプト

以下のスクリプトで GPU 効果を測定できます：

```python
import time
import logging
from vsf_freq_counter.pipeline.vsf_constructor_modules.parser import BatchProcessingEnUdL1CombinedTrfParser

logging.basicConfig(level=logging.INFO)

parser = BatchProcessingEnUdL1CombinedTrfParser(batch_size=64)
test_docs = ["Sample sentence."] * 256  # 256文

start = time.time()
results = parser.parse_batch(test_docs)
elapsed = time.time() - start

print(f"Processing time: {elapsed:.2f}s")
print(f"Speed: {len(test_docs) / elapsed:.1f} sentences/second")
```

## 監視・ロギング

### ログレベルの設定

```python
# スクリプト内で
import logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
```

### GPU 使用状況の出力例（期待値）

```
2026-09-28 14:30:45,123 - vsf_freq_counter.pipeline.vsf_constructor_modules.parser - INFO - GPU successfully enabled via spacy.prefer_gpu()
2026-09-28 14:30:47,456 - vsf_freq_counter.pipeline.vsf_constructor_modules.parser - INFO - BatchProcessingEnUdL1CombinedTrfParser initialized with GPU acceleration (batch_size=64)
[Processing starts...]
GPU Memory: Used 4.2 GB / Free 11.4 GB  # nvidia-smi 出力
```

## 参考リンク

- spaCy GPU Documentation: https://spacy.io/usage#gpu
- Thinc Documentation: https://thinc.ai/
- PyTorch CUDA: https://pytorch.org/docs/stable/cuda.html
- NVIDIA CUDA Toolkit: https://developer.nvidia.com/cuda-toolkit

---

**最終更新**: 2026-09-28  
**対象環境**: Ubuntu 22.04, Python 3.11, CUDA 12.8

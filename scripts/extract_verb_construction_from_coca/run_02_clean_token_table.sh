#!/usr/bin/env bash
# 02_clean_token_table.py を nohup でバックグラウンド実行する。
#
# 使い方:
#   bash scripts/extract_verb_construction_from_coca/run_02_clean_token_table.sh [--chunksize N --num-workers N ...]
#   中断後に同じコマンドで再実行すると、チェックポイントから再開する。
# 進捗確認 (tqdm の進捗バーと残り時間の推定、chunk ごとのログ):
#   tail -f scripts/extract_verb_construction_from_coca/02_clean_token_table.log
# 停止 (SIGTERM を受けるとワーカーを止めて終了する。途中の chunk は再開時にやり直す):
#   kill "$(cat scripts/extract_verb_construction_from_coca/02_clean_token_table.pid)"
#   kill -9 はワーカーが残るため使わない。どうしても止まらない場合はプロセスグループごと止める:
#   kill -- -"$(cat scripts/extract_verb_construction_from_coca/02_clean_token_table.pid)"
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
LOG_FILE="${SCRIPT_DIR}/02_clean_token_table.log"
PID_FILE="${SCRIPT_DIR}/02_clean_token_table.pid"
# 02_clean_token_table.py のデフォルトの入出力 (--input / --output を渡した場合は容量チェックを省く)
DEFAULT_INPUT="${REPO_ROOT}/data/processed/extract_verb_construction_from_coca_full/coca_full_uncleaned_token_table.csv"
DEFAULT_OUTPUT="${REPO_ROOT}/data/processed/extract_verb_construction_from_coca_full/coca_full_cleaned_token_table.csv"

cd "${REPO_ROOT}"

if [[ -f "${PID_FILE}" ]] && kill -0 "$(cat "${PID_FILE}")" 2>/dev/null; then
    echo "Already running (PID $(cat "${PID_FILE}")). Stop it first." >&2
    exit 1
fi

# 出力は入力とほぼ同じサイズになるため、残りの書き込みに必要な空き容量があるかを確認する (警告のみ)
if [[ " $* " != *" --input"* && " $* " != *" --output"* && -f "${DEFAULT_INPUT}" ]]; then
    input_bytes=$(stat -c %s "${DEFAULT_INPUT}")
    output_bytes=0
    [[ -f "${DEFAULT_OUTPUT}" ]] && output_bytes=$(stat -c %s "${DEFAULT_OUTPUT}")
    needed_bytes=$((input_bytes - output_bytes))
    avail_bytes=$(($(df --output=avail -B1 "$(dirname "${DEFAULT_OUTPUT}")" | tail -1)))
    if ((avail_bytes < needed_bytes)); then
        echo "WARNING: free disk space ($((avail_bytes / 1024 ** 3)) GiB) is less than the estimated" \
            "remaining output size ($((needed_bytes / 1024 ** 3)) GiB)." >&2
    fi
fi

# ジョブ制御を有効にし、独立したプロセスグループで起動する (プロセスグループごとの停止を可能にする)。
set -m

echo "===== $(date '+%F %T') start: $* =====" >> "${LOG_FILE}"
nohup uv run python -u scripts/extract_verb_construction_from_coca/02_clean_token_table.py "$@" \
    >> "${LOG_FILE}" 2>&1 &
echo $! > "${PID_FILE}"

echo "Started (PID $!). Log: ${LOG_FILE}"

#!/usr/bin/env bash
# 01_extract_uncleaned_token_table.py を nohup でバックグラウンド実行する。
#
# 使い方:
#   bash scripts/extract_verb_construction_from_coca/run_01_extract_uncleaned_token_table.sh [--num-workers N ...]
# 進捗確認:
#   tail -f scripts/extract_verb_construction_from_coca/01_extract_uncleaned_token_table.log
# 停止 (各ワーカーが処理中のファイルを書き終えてから終了する):
#   kill -INT "$(cat scripts/extract_verb_construction_from_coca/01_extract_uncleaned_token_table.pid)"
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
LOG_FILE="${SCRIPT_DIR}/01_extract_uncleaned_token_table.log"
PID_FILE="${SCRIPT_DIR}/01_extract_uncleaned_token_table.pid"

cd "${REPO_ROOT}"

if [[ -f "${PID_FILE}" ]] && kill -0 "$(cat "${PID_FILE}")" 2>/dev/null; then
    echo "Already running (PID $(cat "${PID_FILE}")). Stop it first." >&2
    exit 1
fi

# ジョブ制御を有効にし、独立したプロセスグループで起動する。
# 無効のままだと非対話シェルのバックグラウンドジョブは SIGINT を無視した状態で起動され、
# kill -INT による安全な停止ができない。
set -m

echo "===== $(date '+%F %T') start: $* =====" >> "${LOG_FILE}"
nohup uv run python -u scripts/extract_verb_construction_from_coca/01_extract_uncleaned_token_table.py "$@" \
    >> "${LOG_FILE}" 2>&1 &
echo $! > "${PID_FILE}"

echo "Started (PID $!). Log: ${LOG_FILE}"

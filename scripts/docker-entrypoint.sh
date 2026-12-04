#!/bin/sh
# 容器入口：确保内置样例 PNG 已生成（幂等），然后执行原命令（uvicorn）。
set -e

DATA_DIR="${SEAL_QC_DATA_DIR:-/data}"
mkdir -p "$DATA_DIR"
echo "[entrypoint] preparing built-in samples into $DATA_DIR ..."
python /app/scripts/prepare_samples.py --data-dir "$DATA_DIR"

exec "$@"

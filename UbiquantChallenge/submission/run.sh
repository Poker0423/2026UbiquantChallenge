#!/bin/bash
# run.sh — 启动脚本
# 平台每次评测时执行，必须在 60 秒内在 CONTESTANT_PORT 上提供 HTTP 服务。
#
# 启动顺序：
#   1. 激活虚拟环境
#   2. 启动 main.py（含 FastAPI + vLLM + 调度器）
#      - FastAPI 立即响应 /health（满足 60s 限制）
#      - vLLM 在后台异步加载（约 30-90s）
#      - vLLM 就绪后自动开始拉任务
#
# 环境变量（由平台注入）：
#   CONTESTANT_PORT   选手 HTTP 服务端口（默认 9000）
#   MODEL_PATH        模型权重目录（默认 /mnt/model/Qwen3-32B）
#   CONFIG_PATH       比赛配置 JSON 路径
#   PLATFORM_URL      评测平台地址

set -e

VENV=/tmp/contestant_env
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# 激活虚拟环境
source "${VENV}/bin/activate"

# 导出默认值（平台会覆盖这些变量）
export CONTESTANT_PORT="${CONTESTANT_PORT:-9000}"
export MODEL_PATH="${MODEL_PATH:-/mnt/model/Qwen3-32B}"
export CONFIG_PATH="${CONFIG_PATH:-/mnt/config/contest.json}"
export PLATFORM_URL="${PLATFORM_URL:-}"

# 张量并行度：4 卡 RTX5090 使用 TP=4
export TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-4}"

# 最大并发任务数
export MAX_CONCURRENT_TASKS="${MAX_CONCURRENT_TASKS:-8}"

echo "==> Starting NJU三剑客 Contest Service"
echo "    PORT=${CONTESTANT_PORT}"
echo "    MODEL=${MODEL_PATH}"
echo "    CONFIG=${CONFIG_PATH}"
echo "    PLATFORM=${PLATFORM_URL}"
echo "    TP=${TENSOR_PARALLEL_SIZE}"

exec python3.12 "${SCRIPT_DIR}/main.py"

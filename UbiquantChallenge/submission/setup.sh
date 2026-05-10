#!/bin/bash
# setup.sh — 环境安装脚本
# 平台在首次运行时执行，结果会被缓存，后续运行不再重复执行。
#
# 注意：vllm 安装时会编译 CUDA kernel，首次可能耗时 5-10 分钟。
# 编译结果也会被缓存，之后启动速度会大幅提升。

set -e

python3.12 --version || { echo "ERROR: python3.12 not found on this machine"; exit 1; }

VENV=/tmp/contestant_env
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "==> Creating virtual environment at ${VENV}"
python3.12 -m venv "${VENV}"
source "${VENV}/bin/activate"

echo "==> Upgrading pip"
pip install --upgrade pip --quiet

echo "==> Installing dependencies from requirements.txt"
pip install -r "${SCRIPT_DIR}/requirements.txt"

echo "==> Verifying key packages"
python3.12 -c "import vllm; print(f'vllm version: {vllm.__version__}')"
python3.12 -c "import fastapi; print(f'fastapi version: {fastapi.__version__}')"
python3.12 -c "import httpx; print(f'httpx version: {httpx.__version__}')"

echo "==> Verifying CUDA and SM120+ (Blackwell) support"
python3.12 -c "
import torch
assert torch.cuda.is_available(), 'CUDA not available!'
cap = torch.cuda.get_device_capability()
print(f'CUDA capability: {cap[0]}.{cap[1]}')
assert cap >= (12, 0), f'SM{cap[0]}{cap[1]} < SM120, not Blackwell-compatible!'
print('SM120+ confirmed.')
"
python3.12 -c "
from vllm import AsyncLLMEngine, AsyncEngineArgs
print('vLLM import OK')
"

echo "==> Setup complete."

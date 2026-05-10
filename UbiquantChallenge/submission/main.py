"""
main.py — 参赛服务入口

启动顺序：
  1. 立即在 CONTESTANT_PORT 上启动 FastAPI（提供 /health 端点）
     → 平台会检查端口是否可达，必须在 60s 内响应
  2. 后台异步加载 vLLM 引擎（Qwen3-32B，TP=4，约需 30-90s）
  3. vLLM 就绪后，/ready 返回 200，开始调度循环

环境变量：
  CONTESTANT_PORT        选手服务端口（默认 9000）
  MODEL_PATH             模型权重目录（默认 /mnt/model/Qwen3-32B）
  CONFIG_PATH            比赛配置 JSON 路径
  PLATFORM_URL           评测平台地址（覆盖配置文件中的值）
  TENSOR_PARALLEL_SIZE   张量并行度（默认 4，对应 4×RTX5090）
  MAX_CONCURRENT_TASKS   最大并发任务数（默认 8）
"""
import asyncio
import logging
import os
import sys

import uvicorn
from fastapi import FastAPI
from fastapi.responses import JSONResponse

from config import load_config
from inference_engine import InferenceEngine
from scheduler import Scheduler

# ─── 日志配置 ─────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ─── FastAPI App ───────────────────────────────────────────────────────────────
app = FastAPI(title="NJU三剑客 Contest Service", version="1.0.0")

# 全局状态（由 main() 赋值）
_engine: InferenceEngine = None
_scheduler: Scheduler = None


@app.get("/health")
async def health():
    """健康检查端点。服务启动后立即可用，平台依赖此端点确认服务存活。"""
    return {
        "status": "ok",
        "engine_ready": _engine.ready if _engine else False,
    }


@app.get("/ready")
async def ready():
    """就绪检查端点。vLLM 加载完成后返回 200。"""
    if _engine and _engine.ready:
        return {"status": "ready"}
    return JSONResponse({"status": "loading", "message": "vLLM engine is still initializing"}, status_code=503)


@app.get("/status")
async def status():
    """详细状态（供调试用）。"""
    return {
        "engine_ready": _engine.ready if _engine else False,
        "scheduler_running": _scheduler.running if _scheduler else False,
        "active_tasks": len(_scheduler._active_tasks) if _scheduler else 0,
    }


# ─── 主函数 ───────────────────────────────────────────────────────────────────

async def _load_engine_and_start_scheduler(config):
    """后台任务：立即注册 → 加载引擎 → 启动调度器。"""
    global _engine, _scheduler

    _engine = InferenceEngine(
        model_path=config.model_path,
        model_name=config.model_name,
        tensor_parallel_size=int(os.environ.get("TENSOR_PARALLEL_SIZE", "4")),
    )

    max_concurrent = int(os.environ.get("MAX_CONCURRENT_TASKS", "8"))

    # 第一步：立即向平台注册，不等待 vLLM 加载（满足"启动后第一步调用 /register"规范）
    if config.platform_url:
        _scheduler = Scheduler(
            platform_url=config.platform_url,
            engine=_engine,
            max_concurrent=max_concurrent,
        )
        for attempt in range(5):
            if await _scheduler.register():
                logger.info("Early /register OK.")
                break
            logger.warning(f"Early register attempt {attempt + 1}/5 failed, retrying...")
            await asyncio.sleep(2.0)
        else:
            logger.warning("All early register attempts failed; scheduler will retry later.")

    # 第二步：加载 vLLM（30-90s）
    try:
        await _engine.initialize()
    except Exception as e:
        logger.error(f"Failed to initialize vLLM engine: {e}", exc_info=True)
        sys.exit(1)

    if not config.platform_url:
        logger.warning(
            "PLATFORM_URL is not set. Running in server-only mode (no scheduler). "
            "Set PLATFORM_URL to enable the contest scheduler."
        )
        return

    logger.info(f"Starting scheduler → platform={config.platform_url}, max_concurrent={max_concurrent}")
    await _scheduler.run(skip_register=True)  # 已提前注册，跳过重复注册


async def main():
    config = load_config()
    logger.info(
        f"Starting NJU三剑客 Contest Service | "
        f"port={config.contestant_port} | "
        f"model={config.model_name} | "
        f"platform={config.platform_url or '(not set)'}"
    )

    global _engine
    _engine = None  # health 端点已有 `if _engine else False` 守护

    # uvicorn 服务器（立即响应 /health）
    server_config = uvicorn.Config(
        app,
        host="0.0.0.0",
        port=config.contestant_port,
        log_level="warning",
        loop="asyncio",
        access_log=False,
    )
    server = uvicorn.Server(server_config)

    # 并行启动 HTTP 服务 和 引擎加载+调度
    await asyncio.gather(
        server.serve(),
        _load_engine_and_start_scheduler(config),
    )


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("Shutting down...")
        if _scheduler:
            asyncio.run(_scheduler.stop())

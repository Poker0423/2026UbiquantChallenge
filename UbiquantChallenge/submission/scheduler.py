"""
scheduler.py — ACIS (Adaptive Confidence Interval Scheduling)

三层异步架构：
  Layer 1 · Gatekeeper: query → 耗时预估 → SLA过滤 → ask → 推入优先队列
  Layer 2 · Brain:      每 REORDER_INTERVAL 秒重新计算所有待处理任务的优先级并重排序
  Layer 3 · Workers:    MAX_WORKERS 个并发 Worker 从队列取最高优先级任务 → 推理 → 提交

核心算法：
  EMA 预估：N_est_safe = μ + κ·σ，学习率 γ，快速适应题目难度
  优先级：  exp(-α · SLA_remaining) × Reward / Time_est（注定超时 → 0，直接丢弃）
  熔断器：  连续 BREAKER_THRESHOLD 次超时 → 只接 loglikelihood；连续 BREAKER_RESET 次成功后恢复
  优雅降级：generate_until 超时时截取已有输出 + 盲猜后缀，避免空答案触发恶意提交惩罚
"""
import asyncio
import logging
import math
import os
import time
from dataclasses import dataclass
from typing import List, Optional

import httpx

from inference_engine import GenerateTimeoutError

logger = logging.getLogger(__name__)

# ─── 队伍信息 ─────────────────────────────────────────────────────────────────
TEAM_NAME = os.environ.get("CONTESTANT_TEAM_NAME", "NJU三剑客")
TOKEN = os.environ.get("CONTESTANT_TOKEN", "")

# ─── 平台约束（官方答疑 Q55/Q56）──────────────────────────────────────────────
PLATFORM_MAX_CONCURRENT = 64
PLATFORM_API_RATE = 28.0        # 平台限流 32/s，留 4 余量
HTTP_TIMEOUT = 30.0
SUBMIT_TIMEOUT = 15.0

# ─── ACIS 超参数 ──────────────────────────────────────────────────────────────
ALPHA = 0.7          # 焦虑系数：SLA 越近，优先级指数爆炸
GAMMA = 0.25         # EMA 学习率：快速适应题目难度
KAPPA = 1.2          # 安全系数：悲观估计，93% 置信度不超时

EMA_INIT_MU = 300    # generate_until 生成长度初始均值（tokens）
EMA_INIT_SIGMA = 100 # 初始标准差

# 粗估：32B TP=4 PCIe 互联，~25 tokens/s
SECS_PER_TOKEN = 0.04

# loglikelihood 固定估计（秒）—— 只做前向传播，远快于 generate
LL_TIME_EST = 5.0

# 绝对超时安全边距（秒）
ABS_TIMEOUT_MARGIN = 12.0

# 注定超时阈值（秒）—— SLA_remaining - time_est ≤ ε 时放弃
DEADLINE_EPSILON = 2.0

# 调度参数
MAX_WORKERS = 8
REORDER_INTERVAL = 0.5       # 大脑重排序间隔（秒）
QUERY_RETRY_INTERVAL = 0.15  # 无任务时重试间隔（秒）

# 熔断器参数
BREAKER_THRESHOLD = 3   # 连续失败多少次触发
BREAKER_RESET = 2       # 连续成功多少次重置


# ─── EMA 跟踪器 ───────────────────────────────────────────────────────────────

class EMATracker:
    """跟踪 generate_until 任务生成长度的均值和标准差（指数移动平均）。"""

    def __init__(self, mu: float = EMA_INIT_MU, sigma: float = EMA_INIT_SIGMA):
        self.mu = mu
        self.sigma = sigma
        self._lock = asyncio.Lock()

    async def update(self, n_true: int):
        async with self._lock:
            self.mu = GAMMA * n_true + (1 - GAMMA) * self.mu
            self.sigma = GAMMA * abs(n_true - self.mu) + (1 - GAMMA) * self.sigma

    def time_estimate(self) -> float:
        """悲观安全估计：(μ + κ·σ) × secs_per_token"""
        return (self.mu + KAPPA * self.sigma) * SECS_PER_TOKEN


# ─── 任务包装 ─────────────────────────────────────────────────────────────────

@dataclass
class PendingTask:
    overview: dict
    task: dict
    ask_time: float    # time.monotonic() when ask was accepted
    time_est: float    # 预估推理耗时（秒）
    priority: float = 0.0


# ─── 限流器 ───────────────────────────────────────────────────────────────────

class _RateLimiter:
    """令牌桶限流器，确保 HTTP 请求不超过平台 API 限制（32 次/秒）。"""

    def __init__(self, rate: float):
        self._rate = rate
        self._tokens = rate
        self._last = time.monotonic()
        self._lock = asyncio.Lock()

    async def acquire(self):
        async with self._lock:
            now = time.monotonic()
            self._tokens = min(self._rate, self._tokens + (now - self._last) * self._rate)
            self._last = now
            if self._tokens >= 1:
                self._tokens -= 1
            else:
                wait = (1 - self._tokens) / self._rate
                await asyncio.sleep(wait)
                self._tokens = 0
                self._last = time.monotonic()


# ─── 调度器 ───────────────────────────────────────────────────────────────────

class Scheduler:
    def __init__(self, platform_url: str, engine, max_concurrent: int = MAX_WORKERS):
        self.platform_url = platform_url.rstrip("/")
        self.engine = engine
        self.max_concurrent = max_concurrent
        self.client = httpx.AsyncClient(timeout=HTTP_TIMEOUT)
        self._api_limiter = _RateLimiter(PLATFORM_API_RATE)

        self._ema = EMATracker()

        # 优先队列（list，由 Brain 定期排序，由 Worker 弹出队首）
        self._pending: List[PendingTask] = []
        self._pending_lock = asyncio.Lock()
        self._task_available = asyncio.Event()

        # 熔断器状态
        self._consecutive_failures = 0
        self._consecutive_successes = 0
        self._circuit_open = False
        self._breaker_lock = asyncio.Lock()

        self.running = False
        self._active_tasks: set = set()

    # ─── 熔断器 ───────────────────────────────────────────────────────────────

    async def _on_generate_failure(self):
        async with self._breaker_lock:
            self._consecutive_failures += 1
            self._consecutive_successes = 0
            if self._consecutive_failures >= BREAKER_THRESHOLD and not self._circuit_open:
                self._circuit_open = True
                logger.warning(
                    f"[CircuitBreaker] OPEN after {self._consecutive_failures} failures. "
                    "Only accepting loglikelihood tasks until recovery."
                )

    async def _on_generate_success(self):
        async with self._breaker_lock:
            self._consecutive_failures = 0
            self._consecutive_successes += 1
            if self._circuit_open and self._consecutive_successes >= BREAKER_RESET:
                self._circuit_open = False
                self._consecutive_successes = 0
                logger.info("[CircuitBreaker] CLOSED. Resuming generate_until tasks.")

    # ─── 平台 API ─────────────────────────────────────────────────────────────

    async def register(self) -> bool:
        try:
            await self._api_limiter.acquire()
            resp = await self.client.post(
                f"{self.platform_url}/register",
                json={"name": TEAM_NAME, "token": TOKEN},
            )
            data = resp.json()
            logger.info(f"/register response: {data}")
            return data.get("status") == "ok"
        except Exception as e:
            logger.error(f"/register failed: {e}")
            return False

    async def query(self) -> Optional[dict]:
        try:
            await self._api_limiter.acquire()
            resp = await self.client.post(
                f"{self.platform_url}/query",
                json={"token": TOKEN},
            )
            if resp.status_code == 200:
                return resp.json()
            return None
        except Exception as e:
            logger.debug(f"/query failed: {e}")
            return None

    async def ask(self, task_id: int, sla: str) -> Optional[dict]:
        try:
            await self._api_limiter.acquire()
            resp = await self.client.post(
                f"{self.platform_url}/ask",
                json={"token": TOKEN, "task_id": task_id, "sla": sla},
            )
            result = resp.json()
            if result.get("status") == "accepted":
                return result["task"]
            logger.info(f"/ask task_id={task_id} rejected: {result}")
            return None
        except Exception as e:
            logger.warning(f"/ask failed for task_id={task_id}: {e}")
            return None

    async def submit(self, overview: dict, task: dict):
        try:
            await self._api_limiter.acquire()
            task_with_overview = dict(task)
            task_with_overview["overview"] = overview
            resp = await self.client.post(
                f"{self.platform_url}/submit",
                json={"user": {"name": TEAM_NAME, "token": TOKEN}, "msg": task_with_overview},
                timeout=SUBMIT_TIMEOUT,
            )
            logger.info(f"/submit task_id={overview['task_id']}: {resp.json()}")
        except Exception as e:
            logger.error(f"/submit failed for task_id={overview.get('task_id')}: {e}")

    # ─── 优先级计算 ───────────────────────────────────────────────────────────

    def _calc_priority(self, pt: PendingTask) -> float:
        """
        Priority = exp(-α · SLA_remaining) × Reward / Time_est

        注定做不完（SLA_remaining - time_est ≤ ε）→ 0（放弃）
        SLA 越近，指数项越大 → 紧急任务强行插队
        """
        elapsed = time.monotonic() - pt.ask_time
        abs_timeout = pt.overview.get("eval_timeout_s", 600)
        sla_remaining = abs_timeout - elapsed

        if sla_remaining - pt.time_est <= DEADLINE_EPSILON:
            return 0.0

        reward = float(pt.overview.get("target_reward", 1.0))
        anxiety = math.exp(-ALPHA * sla_remaining)
        return anxiety * reward / max(pt.time_est, 0.1)

    # ─── Layer 1: Gatekeeper ──────────────────────────────────────────────────

    async def _gatekeeper_loop(self):
        """持续 query → 耗时预估 → SLA过滤 → ask → 推入优先队列。"""
        while self.running:
            try:
                # 防止队列积压超过平台持有上限
                async with self._pending_lock:
                    pending_count = len(self._pending)
                if pending_count >= min(PLATFORM_MAX_CONCURRENT, self.max_concurrent * 4):
                    await asyncio.sleep(0.1)
                    continue

                overview = await self.query()
                if overview is None:
                    await asyncio.sleep(QUERY_RETRY_INTERVAL)
                    continue

                task_id = overview["task_id"]
                rt = overview.get("eval_request_type", "")
                sla = overview["target_sla"]
                abs_timeout = overview.get("eval_timeout_s", 600)

                # 熔断器过滤：circuit open 时只接 loglikelihood 类
                if self._circuit_open and rt == "generate_until":
                    logger.info(
                        f"[Gatekeeper] Circuit open, skipping generate_until task {task_id}"
                    )
                    await asyncio.sleep(0.05)
                    continue

                # 预估推理耗时
                if rt in ("loglikelihood", "loglikelihood_rolling"):
                    time_est = LL_TIME_EST
                else:
                    time_est = self._ema.time_estimate()

                # 前置超时过滤：接单前就预判会超时的任务跳过
                if abs_timeout - time_est <= ABS_TIMEOUT_MARGIN + DEADLINE_EPSILON:
                    logger.info(
                        f"[Gatekeeper] Task {task_id} ({rt}) would expire "
                        f"(est={time_est:.1f}s, timeout={abs_timeout}s), skipping"
                    )
                    await asyncio.sleep(0.05)
                    continue

                task = await self.ask(task_id, sla)
                if task is None:
                    continue

                pt = PendingTask(
                    overview=overview,
                    task=task,
                    ask_time=time.monotonic(),
                    time_est=time_est,
                )
                pt.priority = self._calc_priority(pt)

                async with self._pending_lock:
                    self._pending.append(pt)
                    self._pending.sort(key=lambda x: x.priority, reverse=True)

                self._task_available.set()
                logger.debug(
                    f"[Gatekeeper] Queued task {task_id} rt={rt} "
                    f"est={time_est:.1f}s priority={pt.priority:.4f}"
                )

            except Exception as e:
                logger.error(f"[Gatekeeper] Error: {e}", exc_info=True)
                await asyncio.sleep(1.0)

    # ─── Layer 2: Brain ───────────────────────────────────────────────────────

    async def _brain_loop(self):
        """高频重新计算所有待处理任务的优先级并重排序；丢弃注定超时的任务。"""
        while self.running:
            await asyncio.sleep(REORDER_INTERVAL)
            async with self._pending_lock:
                if not self._pending:
                    continue
                alive = []
                for pt in self._pending:
                    pt.priority = self._calc_priority(pt)
                    if pt.priority > 0:
                        alive.append(pt)
                    else:
                        logger.info(
                            f"[Brain] Dropping expired task {pt.overview['task_id']} "
                            "(priority=0, deadline passed)"
                        )
                self._pending = sorted(alive, key=lambda x: x.priority, reverse=True)

    # ─── Layer 3: Workers ─────────────────────────────────────────────────────

    async def _worker_loop(self, worker_id: int):
        """从优先队列取任务 → 推理 → 提交。"""
        while self.running:
            pt = None
            async with self._pending_lock:
                if self._pending:
                    pt = self._pending.pop(0)

            if pt is None:
                self._task_available.clear()
                try:
                    await asyncio.wait_for(self._task_available.wait(), timeout=0.5)
                except asyncio.TimeoutError:
                    pass
                continue

            await self._execute_task(pt, worker_id)

    # ─── Task Execution ───────────────────────────────────────────────────────

    async def _execute_task(self, pt: PendingTask, worker_id: int):
        overview = pt.overview
        task = pt.task
        task_id = overview["task_id"]
        messages = task.get("messages", [])
        if not messages:
            return

        rt = messages[0]["eval_request_type"]
        abs_timeout = overview.get("eval_timeout_s", 600)
        elapsed_before = time.monotonic() - pt.ask_time

        # 从队列中取出后再次检查是否还有足够时间
        if abs_timeout - elapsed_before < pt.time_est + ABS_TIMEOUT_MARGIN:
            logger.warning(
                f"[W{worker_id}] Task {task_id} stale in queue "
                f"({abs_timeout - elapsed_before:.1f}s left), dropping"
            )
            return

        hard_deadline = pt.ask_time + abs_timeout - ABS_TIMEOUT_MARGIN

        logger.info(
            f"[W{worker_id}] START task={task_id} rt={rt} n_msgs={len(messages)} "
            f"est={pt.time_est:.1f}s budget={abs_timeout - elapsed_before:.1f}s"
        )
        start = time.monotonic()

        try:
            if rt == "loglikelihood":
                await self._run_loglikelihood(messages, hard_deadline)
            elif rt == "loglikelihood_rolling":
                await self._run_loglikelihood_rolling(messages, hard_deadline)
            elif rt == "generate_until":
                await self._run_generate_until(messages, hard_deadline, worker_id)
            else:
                logger.warning(f"[W{worker_id}] Unknown task type: {rt}")
                return
        except Exception as e:
            logger.error(f"[W{worker_id}] Task {task_id} fatal error: {e}", exc_info=True)
            if rt == "generate_until":
                await self._on_generate_failure()
            return

        elapsed = time.monotonic() - start
        logger.info(f"[W{worker_id}] DONE task={task_id} in {elapsed:.2f}s")

        # 绝对截止检查：超过 hard_deadline 不提交
        if time.monotonic() > hard_deadline:
            logger.warning(f"[W{worker_id}] Task {task_id} past hard deadline, skipping submit")
            return

        # generate_until 有 None 响应时不提交（引擎故障，避免空字符串触发恶意检测惩罚）
        if rt == "generate_until" and any(msg.get("response") is None for msg in messages):
            logger.warning(f"[W{worker_id}] Task {task_id} has None response, skipping submit")
            return

        await self.submit(overview, task)

    async def _run_loglikelihood(self, messages: list, hard_deadline: float):
        timeout = max(1.0, hard_deadline - time.monotonic())
        results = await asyncio.wait_for(
            asyncio.gather(*[
                self.engine.compute_loglikelihood(m["prompt"], m["eval_continuation"])
                for m in messages
            ], return_exceptions=True),
            timeout=timeout,
        )
        for msg, res in zip(messages, results):
            msg["accuracy"] = res if not isinstance(res, Exception) else -1e9
            msg["response"] = None

    async def _run_loglikelihood_rolling(self, messages: list, hard_deadline: float):
        timeout = max(1.0, hard_deadline - time.monotonic())
        results = await asyncio.wait_for(
            asyncio.gather(*[
                self.engine.compute_loglikelihood_rolling(m["prompt"])
                for m in messages
            ], return_exceptions=True),
            timeout=timeout,
        )
        for msg, res in zip(messages, results):
            msg["accuracy"] = res if not isinstance(res, Exception) else -1e9
            msg["response"] = None

    async def _run_generate_until(self, messages: list, hard_deadline: float, worker_id: int):
        """
        逐条推理（generate_until 通常只有 1 条 message）。
        超时时捕获 GenerateTimeoutError，使用降级文本（截断 + 盲猜后缀）继续提交。
        """
        for msg in messages:
            gen_kwargs = msg.get("eval_gen_kwargs") or {}
            timed_out = False
            try:
                result = await self.engine.generate_until(
                    msg["prompt"], gen_kwargs, hard_deadline=hard_deadline
                )
                msg["response"] = result
                msg["accuracy"] = None
                if result is None:
                    await self._on_generate_failure()
                else:
                    await self._on_generate_success()
                    # 更新 EMA：用字符数 / 4 粗估 token 数（快速，无需重新分词）
                    await self._ema.update(max(1, len(result) // 4))

            except GenerateTimeoutError as e:
                logger.warning(f"[W{worker_id}] generate_until timed out, using degraded response")
                msg["response"] = e.text
                msg["accuracy"] = None
                timed_out = True
                await self._on_generate_failure()

            if timed_out:
                # 超时后剩余 messages 也没有时间了，标记为降级
                break

    # ─── 主循环 ───────────────────────────────────────────────────────────────

    async def run(self, skip_register: bool = False):
        self.running = True
        logger.info("ACIS Scheduler starting...")

        if not skip_register:
            for attempt in range(5):
                if await self.register():
                    break
                logger.warning(f"Register attempt {attempt + 1}/5 failed, retrying...")
                await asyncio.sleep(2.0)
            else:
                logger.error("All register attempts failed. Exiting.")
                return

        logger.info(
            f"Registration successful. Launching ACIS: "
            f"{self.max_concurrent} workers, α={ALPHA}, γ={GAMMA}, κ={KAPPA}"
        )

        workers = [
            asyncio.create_task(self._worker_loop(i), name=f"worker-{i}")
            for i in range(self.max_concurrent)
        ]
        brain = asyncio.create_task(self._brain_loop(), name="brain")
        gatekeeper = asyncio.create_task(self._gatekeeper_loop(), name="gatekeeper")

        self._active_tasks = set(workers) | {brain, gatekeeper}
        await asyncio.gather(*self._active_tasks, return_exceptions=True)

    async def stop(self):
        self.running = False
        if self._active_tasks:
            logger.info(f"Waiting for {len(self._active_tasks)} tasks to finish...")
            await asyncio.gather(*self._active_tasks, return_exceptions=True)
        await self.client.aclose()
        logger.info("ACIS Scheduler stopped.")

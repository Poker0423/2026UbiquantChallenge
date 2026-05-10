# Ubiquant AI Inference Challenge — NJU三剑客

> 2026年九坤AI推理挑战赛（初赛）参赛项目
>
> 参赛队伍：**NJU三剑客**（南京大学）| 队伍编号：84

---

## 项目简介

本项目是一套面向**实时 LLM 推理服务**的高性能调度框架，专为以下场景设计：

- 严格 SLA 约束下的多任务并发推理（TTFT 0.5s ~ 10s）
- 三种评测任务类型：选择题对数概率（`loglikelihood`）、语言建模（`loglikelihood_rolling`）、文本生成（`generate_until`）
- 目标模型：**Qwen3-32B**，运行于 4× RTX 5090（Tensor Parallel = 4）

核心亮点：
- **ACIS 自适应调度算法**：指数优先级衰减 + EMA 耗时预估 + 熔断器
- **vLLM 前缀缓存**：选择题 N 路并发共享 KV Cache
- **优雅降级**：generate_until 超时时截取已有输出，避免空答案触发 2× 惩罚

---

## 项目结构

```
submission/
├── main.py             # 服务入口（FastAPI + vLLM + 调度器）
├── inference_engine.py # vLLM 推理封装（三种任务类型）
├── scheduler.py        # ACIS 调度客户端
├── config.py           # 配置加载（环境变量 / JSON）
├── setup.sh            # 环境安装脚本（首次运行）
├── run.sh              # 服务启动脚本
└── requirements.txt    # Python 依赖
```

---

## 系统架构

```
run.sh
  └─ python main.py
        ├─ FastAPI（立即启动，响应 /health，端口 CONTESTANT_PORT）
        │
        ├─ vLLM AsyncLLMEngine（后台异步加载，约 30–90s）
        │    模型: Qwen3-32B  |  TP=4  |  prefix_caching=True
        │
        └─ Scheduler（vLLM 就绪后启动）
             ├─ Layer 1 · Gatekeeper: /query → 耗时预估 → SLA 过滤 → /ask → 优先队列
             ├─ Layer 2 · Brain:      每 0.5s 重新计算全局优先级
             └─ Layer 3 · Workers:    MAX_WORKERS 个并发 Worker → 推理 → /submit
```

### 优先级公式

```
priority = exp(-α · SLA_remaining) × Reward / Time_est
```

超时概率过高的任务优先级归零，直接丢弃，避免触发绝对超时惩罚。

---

## 快速开始

### 环境要求

- Python 3.12
- NVIDIA GPU（RTX 5090 × 4，SM12.0+ Blackwell 架构）
- CUDA 驱动已安装

### 安装依赖

```bash
cd submission/
bash setup.sh
source /tmp/contestant_env/bin/activate
```

### 配置环境变量

| 变量 | 默认值 | 说明 |
|---|---|---|
| `CONTESTANT_PORT` | `9000` | 选手 HTTP 服务端口 |
| `MODEL_PATH` | `/mnt/model/Qwen3-32B` | 模型权重目录 |
| `CONFIG_PATH` | `/mnt/config/contest.json` | 比赛配置 JSON 路径 |
| `PLATFORM_URL` | *(空)* | 评测平台地址，空则只启动服务不调度 |
| `TENSOR_PARALLEL_SIZE` | `4` | 张量并行度 |
| `MAX_CONCURRENT_TASKS` | `8` | 最大并发任务数 |
| `CONTESTANT_TOKEN` | *(空)* | 队伍鉴权 Token（评测环境由平台注入） |
| `CONTESTANT_TEAM_NAME` | `NJU三剑客` | 队伍名称 |

### 本地启动（无调度，仅测试 HTTP 服务）

```bash
export MODEL_PATH=/path/to/Qwen3-32B
export CONTESTANT_PORT=9000
export TENSOR_PARALLEL_SIZE=1   # 单卡测试用 TP=1
# 不设置 PLATFORM_URL → 只启动推理服务，不连接调度平台

source /tmp/contestant_env/bin/activate
python3.12 main.py
```

健康检查：
```bash
curl http://localhost:9000/health
# {"status": "ok", "engine_ready": false}  ← vLLM 加载中
# {"status": "ok", "engine_ready": true}   ← 就绪
```

---

## 任务类型

### `loglikelihood`（选择题）

计算 `log P(eval_continuation | prompt)`，平台对所有候选取 argmax 判断答案。N 路并发共享前缀 KV Cache，显著降低计算开销。

### `loglikelihood_rolling`（语言建模）

计算整段文本的 rolling log-likelihood：

```
sum(log P(token_i | token_0 .. token_{i-1}))  for i = 1..N
```

### `generate_until`（文本生成，收益最高）

按 `eval_gen_kwargs` 透传所有采样参数（temperature / top_p / top_k / repetition_penalty），遇到 `until` 停止符或达到 `max_gen_toks` 时停止。

---

## 评分公式

```
R_i = w_task × w_sla × w_sp × C_i
```

| 参数 | 说明 |
|---|---|
| `w_task` | 任务类型权重（generate_until > loglikelihood） |
| `w_sla` | SLA 难度乘数（Bronze 1.0 → Supreme 2.5） |
| `w_sp` | 采样参数乘数（Deterministic 1.0，ExtremePenalty 1.3） |
| `C_i` | 正确性得分 0~1.0 |

**未完成惩罚**：`-2 × w_task × w_sla × w_sp`。接了不提交与超绝对超时等价，代价极高。

### SLA 等级

| 等级 | TTFT 上限 |
|---|---|
| Bronze | 10.0s |
| Silver | 8.0s |
| Gold | 6.0s |
| Platinum | 4.0s |
| Diamond | 2.0s |
| Stellar | 1.5s |
| Glorious | 0.8s |
| Supreme | 0.5s |

> TTFT = 从 `/ask` 完成到平台收到 `/submit` 的时间

---

## 核心算法：ACIS

**Adaptive Confidence Interval Scheduling** 综合以下机制：

- **EMA 耗时预估**：`N_est_safe = μ + κ·σ`，滑动平均快速适应题目难度变化
- **指数优先级**：`exp(-α · SLA_remaining)`，即将超时的任务优先级指数爆炸
- **熔断器**：连续 3 次 generate_until 超时后只接 loglikelihood 任务，连续 2 次成功后恢复
- **优雅降级**：generate_until 超时时截取已有输出 + 随机后缀，避免空答案

超参数：`α=0.7`（焦虑系数），`γ=0.25`（EMA 学习率），`κ=1.2`（安全余量）

---

## 依赖

```
torch >= 2.6.0
vllm >= 0.8.0, < 1.0.0
fastapi >= 0.111.0
uvicorn[standard] >= 0.30.0
httpx >= 0.27.0
transformers >= 4.40.0
```

---

## 安全说明

鉴权 Token 通过环境变量 `CONTESTANT_TOKEN` 注入，**请勿将真实 Token 提交至代码仓库**。

---

## License

MIT

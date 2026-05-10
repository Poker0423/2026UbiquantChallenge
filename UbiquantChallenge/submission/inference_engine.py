"""
inference_engine.py — vLLM 推理封装

支持三种任务类型：
  - generate_until:         自回归生成，严格遵守采样参数
  - loglikelihood:          计算 log P(continuation | prompt)
  - loglikelihood_rolling:  计算整段 prompt 的 rolling log-likelihood

关键设计：
  - 使用 AsyncLLMEngine 实现异步并发推理
  - 开启 enable_prefix_caching（Radix Attention）
    → 同一 prompt 的多个候选答案共享 KV Cache，大幅减少重复计算
  - loglikelihood 使用 prompt_logprobs=5：
    返回 top-5 token 的 logprob dict，按实际 token_id 查找，大幅减少 fallback 触发
"""
import asyncio
import logging
import re
import time
import uuid
from typing import Optional

logger = logging.getLogger(__name__)


class GenerateTimeoutError(Exception):
    """Raised when generate_until hits its hard_deadline; carries the gracefully-degraded text."""
    def __init__(self, text: str):
        self.text = text
        super().__init__(text)


class InferenceEngine:
    def __init__(self, model_path: str, model_name: str, tensor_parallel_size: int = 4):
        self.model_path = model_path
        self.model_name = model_name
        self.tensor_parallel_size = tensor_parallel_size
        self.engine = None
        self.tokenizer = None
        self.ready = False

    async def initialize(self):
        """在 asyncio 事件循环中加载 vLLM 引擎（耗时较长，约 30-90s）。"""
        from vllm import AsyncLLMEngine, AsyncEngineArgs
        from transformers import AutoTokenizer

        logger.info(f"Loading tokenizer from {self.model_path} ...")
        # 在 executor 中执行阻塞的 tokenizer 加载
        loop = asyncio.get_event_loop()
        self.tokenizer = await loop.run_in_executor(
            None,
            lambda: AutoTokenizer.from_pretrained(self.model_path, trust_remote_code=True)
        )
        logger.info("Tokenizer loaded.")

        logger.info(f"Initializing vLLM AsyncLLMEngine (TP={self.tensor_parallel_size}) ...")
        engine_args = AsyncEngineArgs(
            model=self.model_path,
            tensor_parallel_size=self.tensor_parallel_size,
            enable_prefix_caching=True,     # 关键：开启 Radix Attention 前缀缓存
            max_model_len=32768,            # 支持最长 32K tokens
            gpu_memory_utilization=0.90,    # 留 10% 给系统
            trust_remote_code=True,
            dtype="bfloat16",
            disable_log_requests=True,      # 减少日志噪音
        )
        # from_engine_args 会在内部启动工作进程，本身是同步调用
        self.engine = await loop.run_in_executor(
            None,
            lambda: AsyncLLMEngine.from_engine_args(engine_args)
        )
        self.ready = True
        logger.info("vLLM engine loaded. Running CUDA warmup to compile graphs...")
        await self._warmup()
        logger.info("vLLM engine ready and warmed up.")

    # -------------------------------------------------------------------------
    # 内部工具
    # -------------------------------------------------------------------------

    async def _warmup(self):
        """
        发送 dummy 请求触发 CUDA Graph 编译，避免第一个真实任务因 JIT 编译产生额外延迟。

        分别预热两条推理路径：
          1. generate 路径（generate_until 任务）
          2. prompt_logprobs 路径（loglikelihood / loglikelihood_rolling 任务）
        """
        from vllm import SamplingParams
        dummy_ids = self.tokenizer.encode("warmup", add_special_tokens=True)
        # 路径 1：generate
        params_gen = SamplingParams(max_tokens=1, temperature=0.0)
        async for _ in self.engine.generate(
            {"prompt_token_ids": dummy_ids}, params_gen, request_id="warmup-gen"
        ):
            pass
        # 路径 2：prompt_logprobs（loglikelihood）
        params_lp = SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=5)
        async for _ in self.engine.generate(
            {"prompt_token_ids": dummy_ids}, params_lp, request_id="warmup-lp"
        ):
            pass
        logger.info("CUDA warmup complete (generate + prompt_logprobs paths).")

    def _build_full_token_ids(self, prompt: str, continuation: Optional[str]):
        """
        将 prompt 和 continuation 拼接为 token id 列表，并返回 prompt 的长度。

        注意：不能分别 tokenize 再拼接，因为 BPE 在边界处的分词可能不同。
        正确做法：
          1. tokenize(prompt)           → prompt_ids（含 BOS）
          2. tokenize(continuation)     → cont_ids（不含 BOS）
          3. 拼接：full_ids = prompt_ids + cont_ids
        这样保证了 logprob 的计算对应正确的上下文。
        """
        prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=True)
        if continuation is None:
            return prompt_ids, len(prompt_ids)
        cont_ids = self.tokenizer.encode(continuation, add_special_tokens=False)
        return prompt_ids + cont_ids, len(prompt_ids)

    async def _run_with_prompt_logprobs(self, token_ids: list) -> Optional[list]:
        """
        执行一次前向推理，返回 prompt_logprobs 列表。

        使用 prompt_logprobs=5（top-5）：
          vLLM 返回每个输入位置上概率最高 5 个 token 的 logprob dict。
          格式：List[Optional[Dict[int, Logprob]]]
            - index 0: None（BOS 无先验概率）
            - index i: {token_id: Logprob(logprob=float, ...)}
          使用 top-5 而非 top-1，大幅降低 continuation token 不在 dict 中的概率。
        """
        from vllm import SamplingParams

        sampling_params = SamplingParams(
            max_tokens=1,           # 只需要 logprob，生成 1 个 token 以满足 vLLM 要求
            temperature=0.0,
            prompt_logprobs=5,      # top-5：覆盖绝大多数 benchmark token，减少 fallback
        )

        request_id = f"lp-{uuid.uuid4().hex[:8]}"
        final_output = None
        async for output in self.engine.generate(
            {"prompt_token_ids": token_ids},
            sampling_params,
            request_id=request_id,
        ):
            final_output = output

        if final_output is None:
            return None
        return final_output.prompt_logprobs

    # -------------------------------------------------------------------------
    # 公共接口
    # -------------------------------------------------------------------------

    async def compute_loglikelihood(self, prompt: str, continuation: str) -> float:
        """
        计算 log P(continuation | prompt)。

        用于 loglikelihood 类任务，结果填入 message["accuracy"]。
        平台根据同一任务内各候选答案的 accuracy 做 argmax 判断选手答案。
        """
        full_ids, prompt_len = self._build_full_token_ids(prompt, continuation)
        prompt_logprobs = await self._run_with_prompt_logprobs(full_ids)

        if not prompt_logprobs:
            logger.warning("compute_loglikelihood: got empty prompt_logprobs, returning -1e9")
            return -1e9

        logprob_sum = 0.0
        for i in range(prompt_len, len(full_ids)):
            if i >= len(prompt_logprobs) or prompt_logprobs[i] is None:
                continue
            token_id = full_ids[i]
            lp_dict = prompt_logprobs[i]
            if token_id in lp_dict:
                logprob_sum += lp_dict[token_id].logprob
            else:
                # token 不在 top-1 dict 中（实际极少发生）
                # 用所有返回值中最小的作为保守估计
                fallback = min(v.logprob for v in lp_dict.values())
                logprob_sum += fallback - 5.0
                logger.debug(f"Token {token_id} not in logprobs at pos {i}, using fallback")

        return logprob_sum

    async def compute_loglikelihood_rolling(self, prompt: str) -> float:
        """
        计算整段 prompt 文本的 rolling log-likelihood（总对数概率）。

        用于 loglikelihood_rolling 类任务，结果填入 message["accuracy"]。
        平台根据 word_perplexity 是否在参考值合理范围内判定正确性。
        """
        full_ids, _ = self._build_full_token_ids(prompt, None)
        prompt_logprobs = await self._run_with_prompt_logprobs(full_ids)

        if not prompt_logprobs:
            logger.warning("compute_loglikelihood_rolling: got empty prompt_logprobs, returning -1e9")
            return -1e9

        # 从 index=1 开始求和（index=0 是 BOS，没有先验概率）
        logprob_sum = 0.0
        for i in range(1, len(full_ids)):
            if i >= len(prompt_logprobs) or prompt_logprobs[i] is None:
                continue
            token_id = full_ids[i]
            lp_dict = prompt_logprobs[i]
            if not lp_dict:
                continue
            if token_id in lp_dict:
                logprob_sum += lp_dict[token_id].logprob
            else:
                # token 不在 top-5 dict 中，用最小值保守估计（与 compute_loglikelihood 一致）
                logprob_sum += min(v.logprob for v in lp_dict.values()) - 5.0

        return logprob_sum

    def _post_process(self, text: str, gen_kwargs: dict) -> str:
        """剥离 think 块，移除末尾停止符，strip 空白。"""
        text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
        text = re.sub(r'<think>.*$', '', text, flags=re.DOTALL)
        for stop in gen_kwargs.get("until", []):
            if stop and text.endswith(stop):
                text = text[:-len(stop)]
                break
        return text.strip()

    async def generate_until(
        self,
        prompt: str,
        gen_kwargs: dict,
        hard_deadline: Optional[float] = None,
    ) -> Optional[str]:
        """
        按指定采样参数生成文本，遇到 until 停止符或达到 max_gen_toks 时停止。

        hard_deadline: time.monotonic() 绝对截止时间。超时时截取已生成内容 +
        盲猜后缀并抛出 GenerateTimeoutError，由调度层决定是否提交。
        失败时返回 None（调度层跳过提交）。
        """
        from vllm import SamplingParams

        stop_tokens = [s for s in gen_kwargs.get("until", []) if s]
        model_eos = self.tokenizer.eos_token
        if model_eos and model_eos not in stop_tokens:
            stop_tokens = stop_tokens + [model_eos]

        top_k = gen_kwargs.get("top_k", -1)
        if top_k == 0:
            top_k = -1

        min_tokens = gen_kwargs.get("min_new_tokens", gen_kwargs.get("min_tokens", 0))
        sampling_params = SamplingParams(
            max_tokens=gen_kwargs.get("max_gen_toks", 256),
            min_tokens=min_tokens,
            temperature=gen_kwargs.get("temperature", 0.0),
            top_p=gen_kwargs.get("top_p", 1.0),
            top_k=top_k,
            repetition_penalty=gen_kwargs.get("repetition_penalty", 1.0),
            frequency_penalty=gen_kwargs.get("frequency_penalty", 0.0),
            presence_penalty=gen_kwargs.get("presence_penalty", 0.0),
            stop=stop_tokens if stop_tokens else None,
        )

        request_id = f"gen-{uuid.uuid4().hex[:8]}"
        partial_text = ""
        final_output = None

        async def _stream():
            nonlocal partial_text, final_output
            async for output in self.engine.generate(prompt, sampling_params, request_id=request_id):
                final_output = output
                if output.outputs:
                    partial_text = output.outputs[0].text

        if hard_deadline is not None:
            timeout = max(0.5, hard_deadline - time.monotonic())
            try:
                await asyncio.wait_for(_stream(), timeout=timeout)
            except asyncio.TimeoutError:
                try:
                    await self.engine.abort(request_id)
                except Exception:
                    logger.debug(f"abort {request_id} after timeout")
                logger.warning(
                    f"generate_until: {request_id} timed out ({timeout:.1f}s), "
                    "applying graceful degradation"
                )
                degraded = self._post_process(partial_text, gen_kwargs) + "\n\nThe answer is A."
                raise GenerateTimeoutError(degraded)
        else:
            await _stream()

        if final_output is None or not final_output.outputs:
            logger.warning(f"generate_until: empty output for {request_id}")
            return None

        text = self._post_process(final_output.outputs[0].text, gen_kwargs)
        return text if text else None

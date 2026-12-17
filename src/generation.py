"""One vLLM generation path for every domain.

Model weights are loaded for inference only. Nothing in this module updates
parameters. Each sample gets SamplingParams.seed = base_seed + sample_index,
so the K draws are reproducible and not a single multinomial group.
"""

from __future__ import annotations

import time
from typing import Any


class StudentGenerator:
    def __init__(self, model_config: dict, sampling_config: dict):
        self.model_config = model_config
        self.sampling_config = sampling_config
        self.tokenizer = None
        self.llm = None

    def load_tokenizer(self):
        if self.tokenizer is None:
            from transformers import AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_config["path"],
                trust_remote_code=True,
            )
        return self.tokenizer

    def load_model(self):
        if self.llm is not None:
            return self.llm
        from transformers import PreTrainedTokenizerBase
        from vllm import LLM

        # vLLM 0.8.4 caches tokenizer.all_special_tokens_extended.
        # transformers 5 renamed that view into all_special_tokens.
        if not hasattr(PreTrainedTokenizerBase, "all_special_tokens_extended"):
            PreTrainedTokenizerBase.all_special_tokens_extended = property(
                lambda self: self.all_special_tokens
            )
        self.load_tokenizer()
        self.llm = LLM(
            model=self.model_config["path"],
            dtype=self.model_config.get("dtype", "bfloat16"),
            tensor_parallel_size=int(self.model_config.get("tensor_parallel_size", 1)),
            gpu_memory_utilization=float(self.model_config.get("gpu_memory_utilization", 0.85)),
            max_model_len=int(self.model_config.get("max_model_len", 16384)),
            seed=int(self.model_config.get("seed", 42)),
            trust_remote_code=True,
        )
        return self.llm

    def render(self, messages: list[dict]) -> str:
        tokenizer = self.load_tokenizer()
        kwargs = dict(self.model_config.get("chat_template_kwargs") or {})
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            **kwargs,
        )

    def count_tokens(self, text: str) -> int:
        tokenizer = self.load_tokenizer()
        return len(tokenizer(text, add_special_tokens=False)["input_ids"])

    def sample_seed(self, sample_index: int) -> int:
        return int(self.sampling_config["seed"]) + int(sample_index)

    def effective_max_tokens(self, prompt_tokens: int) -> int | None:
        """Leave room for the prompt inside max_model_len. None means it does not fit."""
        max_model_len = int(self.model_config.get("max_model_len", 16384))
        requested = int(self.sampling_config["max_tokens"])
        room = max_model_len - prompt_tokens - 8
        if room < 256:
            return None
        return min(requested, room)

    def generate(self, prompts: list[str], seeds: list[int], max_tokens: list[int]) -> list[dict[str, Any]]:
        if not prompts:
            return []
        from vllm import SamplingParams

        self.load_model()
        requested_logprobs = self.sampling_config.get("logprobs")
        params = []
        for seed, limit in zip(seeds, max_tokens):
            kwargs = {}
            if requested_logprobs:
                kwargs["logprobs"] = int(requested_logprobs)
            params.append(
                SamplingParams(
                    temperature=float(self.sampling_config["temperature"]),
                    top_p=float(self.sampling_config["top_p"]),
                    top_k=int(self.sampling_config["top_k"]),
                    max_tokens=int(limit),
                    seed=int(seed),
                    n=1,
                    **kwargs,
                )
            )
        started = time.perf_counter()
        outputs = self.llm.generate(prompts, params, use_tqdm=True)
        wall = time.perf_counter() - started
        records = []
        for output in outputs:
            completion = output.outputs[0]
            token_ids = [int(token) for token in completion.token_ids]
            metrics = output.metrics
            latency = None
            if metrics is not None and metrics.finished_time and metrics.arrival_time:
                latency = float(metrics.finished_time - metrics.arrival_time)
            elif metrics is not None and metrics.last_token_time and metrics.arrival_time:
                latency = float(metrics.last_token_time - metrics.arrival_time)
            record = {
                "text": completion.text,
                "token_ids": token_ids,
                "output_tokens": len(token_ids),
                "latency": latency,
                "finish_reason": completion.finish_reason,
                "prompt_tokens": int(len(output.prompt_token_ids)) if output.prompt_token_ids is not None else None,
            }
            if requested_logprobs:
                from src.boundary.logprobs import summarize_token_logprobs

                record["logprob_summary"] = summarize_token_logprobs(
                    token_ids,
                    getattr(completion, "logprobs", None),
                    int(requested_logprobs),
                )
            records.append(record)
        # vLLM 0.8.4's V1 engine does not attach RequestOutput.metrics.
        # Split the measured batch wall clock in proportion to output length.
        total_tokens = sum(record["output_tokens"] for record in records) or 1
        for record in records:
            record["batch_wall_seconds"] = wall
            if record["latency"] is None:
                record["latency"] = wall * record["output_tokens"] / total_tokens
                record["latency_source"] = "token_proportional_batch_wall"
            else:
                record["latency_source"] = "vllm_request_metrics"
        return records

    def close(self) -> None:
        """Release the vLLM engine. Deleting the object does not free its GPU process."""
        llm = self.llm
        self.llm = None
        if llm is None:
            return
        engine = getattr(llm, "llm_engine", None)
        core = getattr(engine, "engine_core", None)
        shutdown = getattr(core, "shutdown", None)
        if shutdown is not None:
            shutdown()
        del llm

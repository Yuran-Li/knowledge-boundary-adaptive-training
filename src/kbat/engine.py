def compatibility():
    from transformers import PreTrainedTokenizerBase
    import cachetools

    if not hasattr(PreTrainedTokenizerBase, "all_special_tokens_extended"):
        PreTrainedTokenizerBase.all_special_tokens_extended = property(
            lambda self: self.all_special_tokens
        )
    if not hasattr(cachetools.LRUCache, "_LRUCache__update"):
        cachetools.LRUCache._LRUCache__update = cachetools.LRUCache._LRUCache__touch


def create(model, maxlen, training=False, *, gemma=False):
    import os

    os.environ["KBAT_ENGINE_CHILD"] = "1"
    compatibility()
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    llm = LLM(
        model=str(model),
        tokenizer=str(model),
        trust_remote_code=False,
        dtype="bfloat16",
        enable_lora=True,
        max_lora_rank=64,
        max_loras=1,
        max_cpu_loras=1,
        max_model_len=maxlen,
        seed=42,
        gpu_memory_utilization=0.8,
        **(
            dict(
                enable_prefix_caching=False,
                generation_config="vllm",
                enforce_eager=True,
                max_num_batched_tokens=16384,
                max_num_seqs=int(os.getenv("KBAT_WAVE", "8")),
            )
            if gemma
            else (
                {"max_num_seqs": int(os.getenv("KBAT_WAVE", "16"))}
                if training and maxlen == 10240
                else {} if training else {"max_num_seqs": 32}
            )
        )
    )
    return llm, SamplingParams, LoRARequest

"""Phase fence for eight dedicated V1 engines sharing cards with eight trainers.

Keep both frozen models resident. Only the disposable KV pages change mappings.
This adapter relies on the pinned vLLM 0.8.4 allocator ABI, never on tensor copies.
"""

import os

from ..common import check
from . import telemetry as tm


def create(model, maxlen, *, training):
    from ..engine import compatibility

    check(training and maxlen == 10240, "hybrid training engine only")
    os.environ.update(KBAT_ENGINE_CHILD="1", VLLM_USE_V1="1")
    compatibility()
    import vllm
    from vllm.lora.request import LoRARequest

    check(vllm.__version__ == "0.8.4", "hybrid KV allocator requires vLLM 0.8.4")
    # Match frozen engine.create(training=True). Reserve room for the resident
    # PEFT replica, AdamW, optional EMA, CUDA contexts and publication scratch.
    llm = vllm.LLM(
        model=str(model),
        tokenizer=str(model),
        trust_remote_code=False,
        dtype="bfloat16",
        enable_lora=True,
        max_lora_rank=64,
        max_loras=1,
        max_cpu_loras=1,
        max_model_len=maxlen,
        max_num_seqs=int(os.getenv("KBAT_WAVE", "16")),
        seed=42,
        gpu_memory_utilization=0.64,
        enable_sleep_mode=True,
    )
    return llm, vllm.SamplingParams, LoRARequest


def kv_pages(worker, action):
    """Run on the owning V1 worker, after the request queue and streams drain."""
    import torch
    from vllm.compilation.counter import compilation_counter
    from vllm.device_allocator import cumem

    torch.cuda.synchronize()
    alloc = cumem.CuMemAllocator.get_instance()
    pages = [v.handle for v in alloc.pointer_to_data.values() if v.tag == "kv_cache"]
    model = worker.model_runner.model
    stamp = dict(
        owner=os.getpid(),
        model=id(model),
        ptr=next(model.parameters()).data_ptr(),
        graphs=compilation_counter.num_cudagraph_caputured,
        kv_bytes=sum(h[1] for h in pages),
        addresses=tuple(h[2] for h in pages),
    )
    check(stamp["graphs"] > 0 and pages, "missing CUDA graphs or KV pool")
    if action == "sleep":
        # Allocator.sleep(offload_tags=...) releases *every* pool, including
        # the weights. Use its exact unmap primitive on the KV handles alone.
        for handle in pages:
            cumem.unmap_and_release(handle)
    elif action == "wake":
        alloc.wake_up(tags=["kv_cache"])
    else:
        check(action == "inspect", "unknown KV transition")
    torch.cuda.synchronize()
    return stamp


class Cache:
    def __init__(self, engine):
        self.engine = engine
        self.awake = True
        self.initial = self.observe("inspect")

    def observe(self, action):
        (stamp,) = self.engine.collective_rpc(kv_pages, args=(action,))
        tm.event("kv_pool", action=action, **stamp)
        return stamp

    def switch(self, action):
        check(
            action == ("sleep" if self.awake else "wake")
            and not self.engine.has_unfinished_requests(),
            "busy engine or invalid KV transition",
        )
        if self.awake:
            # No block retained by the scheduler may refer to discarded data.
            self.engine.reset_prefix_cache()
        stamp = self.observe(action)
        self.awake = action == "wake"
        check(stamp == self.initial, "engine, graph count or pool changed")


def transition(children, action, step, fp):
    """Do not expose the next phase until every child acknowledges this actor."""
    check(len(children) == 8, "hybrid rank coverage")
    with tm.span("hybrid_" + action):
        for child in children:
            child.pipe.send((action, step, fp, None, None))
        for child in children:
            child.result(action, step, fp)


def release(net):
    """Release training scratch in this process before the KV remap barrier."""
    import torch

    net.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()

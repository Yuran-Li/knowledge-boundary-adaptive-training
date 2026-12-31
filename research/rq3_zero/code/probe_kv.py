"""G0 and Zero training share this transient, batched teacher decode."""

import inspect

import torch

from objective import EOS, finite
from tools import check


@torch.no_grad()
def cached(net, u, y, jobs, stats):
    """Called inside the frozen teacher context. No state survives this group."""
    check(not net.training and jobs, "KV requires an eval teacher and active jobs")
    dev = next(net.parameters()).device
    base = net.get_base_model().model
    # The locked Qwen3 DynamicCache tracks physical positions internally.
    # Some backbones instead explicitly request this 1-D tensor.
    forward = getattr(base, "forward", base)
    explicit = "cache_position" in inspect.signature(forward).parameters
    live = list(jobs)
    check(
        all(0 <= t < len(y) and a not in EOS and not z for t, a, _, z in live),
        "invalid KV prefix",
    )
    prefixes = [u + y[:t] + [a] for t, a, _, _ in live]
    width = max(map(len, prefixes))
    limit = getattr(getattr(base, "config", None), "max_position_embeddings", None)
    sizes = torch.tensor(list(map(len, prefixes)), device=dev)
    ids = torch.tensor([p + [0] * (width - len(p)) for p in prefixes], device=dev)
    physical = torch.arange(width, device=dev)
    # Reference prefill is causal and right padded. Only incremental
    # queries need the mask to exclude the gap after each shorter prefix.
    mask = (physical[None, :] < sizes[:, None]).long()
    last = torch.tensor([(i, len(p) - 1) for i, p in enumerate(prefixes)], device=dev)
    positions = None
    kv = out = None
    try:
        for step in range(7):
            check(limit is None or width + step <= limit, "KV context overflow")
            if step == 0:
                # Match objective.logits exactly except for requesting the cache.
                out = base(input_ids=ids, use_cache=True)
            else:
                extra = {"cache_position": physical} if explicit else {}
                out = base(
                    input_ids=ids,
                    attention_mask=mask,
                    position_ids=positions,
                    use_cache=True,
                    past_key_values=kv,
                    **extra
                )
            kv = out.past_key_values
            check(kv is not None, "KV requested but missing")
            if hasattr(kv, "get_seq_length"):
                check(kv.get_seq_length() == width + step, "KV length drift")
            h = out.last_hidden_state
            hidden = h[:, -1] if step else h[last[:, 0], last[:, 1]]
            logits = finite(net.get_output_embeddings()(hidden).float())
            del h, hidden
            nxt = logits.argmax(-1).tolist()
            del logits
            out = None
            count = len(live)
            useful = count if step else sum(map(len, prefixes))
            stats.update(
                greedy_forwards=1,
                decoded=count,
                teacher_tokens=useful,
                teacher_padded=ids.numel(),
                kv_prefills=0 if step else count,
                kv_incremental=count if step else 0,
            )
            keep = []
            for i, (job, tok) in enumerate(zip(live, nxt, strict=True)):
                if tok in EOS:
                    stats["stop_token"] += 1
                    if not job[3]:
                        stats["empty_first_eos"] += 1
                else:
                    job[3].append(tok)
                    keep.append(i)
            if not keep or step == 6:
                break
            if len(keep) != count:
                # Remove stopped examples from every layer and the logical batch.
                index = torch.tensor(keep, device=dev)
                kv.batch_select_indices(index)
                mask = mask.index_select(0, index)
                sizes = sizes.index_select(0, index)
                live = [live[i] for i in keep]
            ids = torch.tensor([[nxt[i]] for i in keep], device=dev)
            mask = torch.cat((mask, mask.new_ones((len(live), 1))), dim=1)
            positions = (sizes + step)[:, None]
            if explicit:
                physical = torch.tensor([width + step], device=dev)
    finally:
        # Never retain the model output (which also owns the cache) on the probe.
        out = kv = None
    return jobs

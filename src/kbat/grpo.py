"""The only policy-gradient operator. B/1 owns group masks and advantages."""

import torch

STANDARD = "kbat-grpo-v1"
ORIGINAL = "isdpo-original-v1"


def policy(recipe, lp, old, ref, advantage):
    """Return per-position total, ratio, surrogate and unweighted KL."""
    a = torch.as_tensor(advantage, device=lp.device).detach()
    delta = lp - old.detach()
    if recipe == ORIGINAL:
        if ref is not None:
            raise ValueError("original I-SDPO forbids reference logits")
        r = delta.exp()
        pg = -torch.minimum(r * a, r.clamp(0.8, 1.2) * a)
        return pg, r, pg, None
    if recipe != STANDARD or ref is None or ref.shape != lp.shape:
        raise ValueError("expected kbat-grpo-v1 with aligned frozen B0")
    r = delta.clamp(-20, 20).exp()
    pg = torch.maximum(-a * r, -a * r.clamp(0.8, 1.2))
    pg = torch.where(a < 0, torch.minimum(pg, -a * 3), pg)
    d = (ref.detach() - lp).clamp(-20, 20)
    kl = (d.exp() - d - 1).clamp(-10, 10)
    return pg + 0.001 * kl, r, pg, kl


def reference_hidden(net, hidden_fn, prompt, response):
    net.eval()
    with torch.no_grad(), net.disable_adapter():
        return hidden_fn(net, prompt, response).detach()

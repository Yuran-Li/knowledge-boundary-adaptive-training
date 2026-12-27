"""Side-effect-free production excerpts only. See configs/kbat1024/data.lock.json.
Qwen Phase2 790bdd86 and Gemma 326d221f. CPU synthetic regression only.
"""
import torch
from torch.nn import functional as F

def bounded_reverse_kl(student, teacher, k=128, cap=0.06, stats=None):
    """Per-position, one-sided cap on each signed vocabulary contribution."""
    t, idx = teacher.detach().float().topk(k, dim=-1)
    s = student.gather(-1, idx).float()
    a = F.log_softmax(s, dim=-1)
    b = F.log_softmax(t, dim=-1)
    raw = a.exp() * (a - b)
    if stats is not None:
        with torch.no_grad():
            hit = raw > cap
            mass = (s.logsumexp(-1) - student.float().logsumexp(-1)).exp()
            stats.append(
                torch.stack((raw.sum(), hit.sum(), hit.any(-1).sum(), mass.sum()))
            )
    return (raw if cap is None else raw.clamp_max(cap)).sum(-1)

def bounded_forward_kl(student, teacher, k=128, cap=0.06, stats=None):
    """Teacher-weighted signed contributions on the frozen teacher support."""
    t, idx = teacher.detach().float().topk(k, dim=-1)
    s = student.gather(-1, idx).float()
    a = F.log_softmax(s, dim=-1)
    b = F.log_softmax(t, dim=-1)
    raw = b.exp() * (b - a)
    clipped = raw if cap is None else raw.clamp_max(cap)
    if stats is not None:
        with torch.no_grad():
            hit = raw > clipped
            mass = (s.logsumexp(-1) - student.float().logsumexp(-1)).exp()
            stats.append(
                torch.stack(
                    (
                        raw.sum(),
                        hit.sum(),
                        hit.any(-1).sum(),
                        mass.sum(),
                        (a.exp() * (a - b)).sum(),
                        raw.clamp_min(0).sum(),
                        raw.clamp_max(0).sum(),
                        (raw - clipped).sum(),
                    )
                )
            )
    return clipped.sum(-1)

def grpo(lp,old,ref,adv):
    ratio=(lp-old.detach()).clamp(-20,20).exp()
    pg=torch.maximum(-adv*ratio,-adv*ratio.clamp(.8,1.2))
    pg=torch.where(adv<0,torch.minimum(pg,-adv*3),pg)
    d=(ref.detach()-lp).clamp(-20,20)
    return pg,(d.exp()-d-1).clamp(-10,10)

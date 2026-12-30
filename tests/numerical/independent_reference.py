"""Independent float64 formulas, autograd and central differences. No golden inputs."""

import json, os, sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
D = torch.float64


def probabilities(x):
    weights = (x - x.amax(1, keepdim=True)).exp()
    return weights / weights.sum(1, keepdim=True)


def reference(theta, inputs):
    # Only elementary operations. Hold behavior log probabilities fixed for
    # both sides of the difference, even when the anchor is the current student.
    t, bias, design, old, rollout, anchor, b0 = inputs
    z = bias + design @ theta
    indices = t.argsort(descending=True)[:, :128]
    teacher = probabilities(t)
    h = -(teacher * teacher.log()).sum(1)
    q = probabilities(t.gather(1, indices))
    p = probabilities(z[:5].gather(1, indices))
    f = q * (q / p).log()
    r = p * (p / q).log()
    symmetric = ((q - p) * (q / p).log()).sum(1) / 2
    importance = (old.exp() / rollout.exp()).clamp_max(2)
    u = 1 / h.exp()
    cost = symmetric * u * importance
    # Two unequal SDPO responses and a GRPO response with a different divisor.
    sd = (cost[:2].mean() + cost[2:].mean()) / (16 * u.mean())
    current = probabilities(z[5:])[:, 7]
    ratio = current / anchor.exp()
    adv = torch.tensor([0.7, -1.1, -0.3], dtype=D)
    original = -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv)
    rel = b0.exp() / current
    standard = torch.where(adv < 0, original.minimum(-3 * adv), original)
    standard = standard + 0.001 * (rel - rel.log() - 1).clamp(-10, 10)
    scalars = dict(
        forward=f.sum(1).mean(),
        reverse=r.sum(1).mean(),
        bikl=symmetric.mean(),
        opsd_f=f.clamp_max(0.06).sum(1).mean(),
        opsd_r=r.clamp_max(0.06).sum(1).mean(),
        sd=sd,
        original=original.mean() / 6,
        standard=standard.mean() / 6,
        combined=sd + standard.mean() / 6,
    )
    return scalars, (indices, h, u, importance, cost, f.sum(1), r.sum(1), symmetric)


def fixture():
    g = torch.Generator().manual_seed(7261)

    def draw(*shape):
        return torch.randn(*shape, generator=g, dtype=D)

    t, bias, design = draw(5, 193), draw(8, 193), draw(8, 193, 7) * 0.22
    t[0, 32] = 5
    bias[3, int(t[3].argmax())] = 5
    x = draw(7) * 0.17
    logp = probabilities(bias + design @ x)[:, 7].log()
    old = logp[:5]
    rollout = old - torch.tensor([1.2, 0.35, -0.2, -1.0, 0.9], dtype=D)
    anchor = logp[5:] - torch.tensor([0.0, -0.4, 1.37], dtype=D)
    return x, (t, bias, design, old, rollout, anchor, logp[5:] + 0.3)


def verify():
    # This is the only function that imports or calls the tested code.
    from src.kbat.science import operators as op

    x, values = fixture()
    x.requires_grad_()
    expected, (idx, h, u, w, cost, f, r, bi) = reference(x, values)
    assert (w == 2).sum() == 2 and (f - r).abs().max() > 0.1
    assert abs(u.mean() - (u[:2].mean() + u[2:].mean()) / 2) > 1e-5
    for a, b in (("forward", "opsd_f"), ("reverse", "opsd_r")):
        assert expected[a] - expected[b] > 1e-3
    t, bias, design, old, roll, anchor, b0 = [v.float() for v in values]
    theta = x.detach().float().requires_grad_()
    z = bias + design @ theta
    support = op.target(t.requires_grad_())
    assert torch.equal(support[0], idx) and not torch.equal(
        z[:5].topk(128).indices, idx
    )
    assert all(not v.requires_grad for v in support)
    raw, trace = op.terms(support, z[:5], old, roll)
    forward, reverse, bikl, _ = op.directions(
        support[1].log_softmax(1), z[:5].gather(1, idx).log_softmax(1)
    )
    actual = dict(
        forward=forward.mean(),
        reverse=reverse.mean(),
        bikl=bikl.mean(),
        opsd_f=op.bounded_kl(z[:5], t, True).mean(),
        opsd_r=op.bounded_kl(z[:5], t, False).mean(),
    )
    lp = z[5:].log_softmax(1)[:, 7]
    for name, key, ref in (
        ("original", "isdpo-original-v1", None),
        ("standard", "kbat-grpo-v1", b0),
    ):
        actual[name] = op.policy(key, lp, anchor, ref, [0.7, -1.1, -0.3])[0].mean() / 6

    errors = {}

    def compare(label, a, b, atol=2e-6):
        delta = (torch.as_tensor(a, dtype=D).detach() - b.detach()).abs().max().item()
        assert delta <= atol, (label, delta, atol)
        errors[label] = delta

    for name, col, goal in (
        ("F", 0, f),
        ("R", 1, r),
        ("BiKL", 2, bi),
        ("entropy", 4, h),
        ("weight", 5, u),
        ("IS", 10, w),
        ("cost", 13, cost),
    ):
        compare(name, trace[:, col], goal)

    def gradient(value, parameter):
        return torch.autograd.grad(value, parameter, retain_graph=True)[0]

    slots = [raw[:2].mean() / 16, raw[2:].mean() / 16, actual["standard"]]
    grads = torch.stack([gradient(v, theta) for v in slots])
    rows = [
        dict(j=j, branch="SDPO", trace=part.detach().numpy(), loss=loss.item() * 16)
        for j, (part, loss) in enumerate(
            zip((trace[:2], trace[2:]), slots[:2], strict=True)
        )
    ]
    rows.append(dict(j=2, branch="GRPO"))
    branches, _, mean = op.combine([theta], grads, [(0,), (1,), (2,)], rows)
    compare("global_mean", mean, u.mean())
    compare("sd_gradient", branches[0], gradient(expected["sd"], x))
    compare("rl_gradient", branches[1], gradient(expected["standard"], x))
    compare("combined_gradient", theta.grad, gradient(expected["combined"], x))
    actual["sd"] = (slots[0] + slots[1]) / mean
    actual["combined"] = actual["sd"] + slots[2]
    assert (
        torch.autograd.grad(
            actual["combined"], t, allow_unused=True, retain_graph=True
        )[0]
        is None
    )

    eps = 1e-5
    with torch.no_grad():
        pairs = [
            (reference(x + v, values)[0], reference(x - v, values)[0])
            for v in torch.eye(len(x), dtype=D) * eps
        ]
    for name, ref in expected.items():
        compare(name, actual[name], ref)
        analytical = gradient(ref, x)
        compare("grad_" + name, gradient(actual[name], theta), analytical)
        fd = torch.stack([(a[name] - b[name]) / (2 * eps) for a, b in pairs])
        compare("fd_" + name, fd, analytical, 1e-8)
    return errors


if __name__ == "__main__":
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    torch.set_num_threads(1)
    print(json.dumps(verify(), sort_keys=True))
    assert not torch.cuda.is_initialized()

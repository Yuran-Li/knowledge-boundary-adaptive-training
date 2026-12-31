"""RQ3 paired expert supervision, with no dependency on the historical Q&A files."""

# ruff: noqa: E402  -- select the sealed runtime and offline environment first
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ZERO = HERE.parent / "rq3_zero/code"
sys.path[:0] = [str(ZERO), str(REPO)]
import entry

entry.offline()
from portable import checked, load
from tools import check, dig, sha, hidden
import torch
import torch.nn.functional as F

SPEC = load(HERE / "protocol.json")
ARMS = tuple(SPEC["arms"])


def pin():
    return dig(
        {
            p.name: sha(p)
            for p in [
                HERE / "protocol.json",
                HERE / "expert.py",
                HERE / "train.py",
                HERE / "worker.py",
            ]
        }
    )


def inspect(data, model):
    import importlib.metadata as md
    import platform

    check(__debug__ and sys.flags.isolated, "use python -IB without optimization")
    checked(ZERO / "protocol.json", SPEC["zero_runtime"])
    base = load(ZERO / "protocol.json")
    for name, h in base["source"].items():
        checked(ZERO / name, h)
    for name, expected in load(ZERO / "dependencies.json").items():
        value = platform.python_version() if name == "python" else md.version(name)
        check(value == expected, "dependency mismatch: " + name)
    # The original archive may store tokenizer.json as a content-addressed symlink.
    check(
        sha(model / "tokenizer.json")
        == load(ZERO / "model.json")["files"]["tokenizer.json"],
        "tokenizer",
    )
    checked(data / "plan.json", base["data"])
    return load(data / "plan.json")


def examples(data, model):
    from tokenizers import Tokenizer

    plan = inspect(data, model)
    tok = Tokenizer.from_file(str(model / "tokenizer.json"))
    tok.no_padding()
    tok.no_truncation()
    cfg = plan["config"]
    order = [q for pair in plan["batches"] for q in pair]
    check(
        len(order) == len(set(order)) == SPEC["examples"]
        and set(order) == set(plan["files"])
        and len(plan["batches"]) == 92
        and all(len(batch) == 2 for batch in plan["batches"]),
        "184 once",
    )
    start = "<|im_start|>system\n" + cfg["system"] + "<|im_end|>\n<|im_start|>user\n"
    end = "<|im_end|>\n<|im_start|>assistant\n"

    def enc(s):
        return tok.encode(s, add_special_tokens=False).ids

    result = {}
    for q in order:
        path = data / "inputs" / q
        checked(path, plan["files"][q])
        packet = load(path)
        x = packet["x"]
        prompt, teacher = (
            tok.decode(packet[k], skip_special_tokens=False) for k in ["x", "h"]
        )
        check(
            q == packet["qid"]
            and prompt.startswith(start)
            and prompt.endswith(end)
            and enc(prompt) == x,
            "native x",
        )
        prefix = prompt[: -len(end)] + cfg["wrapper"]
        check(
            teacher.startswith(prefix)
            and teacher.endswith(end)
            and enc(teacher) == packet["h"],
            "F0 teacher",
        )
        solution = teacher[len(prefix) : -len(end)]
        check(solution.strip() and "<|" not in solution, "empty or control marker")
        y = enc(solution) + [SPEC["eos"]]
        check(
            not set(y[:-1]) & {151643, 151644, 151645}
            and x + y == enc(prompt + solution + "<|im_end|>")
            and len(x) + len(y) <= plan["limit"],
            "expert alignment",
        )
        result[q] = dict(
            qid=q, x=x, y=y, N=len(y), boxed="\\boxed" in solution, key=dig([q, x, y])
        )
    n = [v["N"] for v in result.values()]
    check(
        sum(n) == SPEC["targets"]
        and len({dig(r["y"]) for r in result.values()}) == 184,
        "target inventory",
    )
    meta = dict(
        examples=len(n),
        tokens=sum(n),
        shortest=min(n),
        longest=max(n),
        max_context=max(len(r["x"]) + r["N"] for r in result.values()),
        boxed=sum(r["boxed"] for r in result.values()),
        order=dig(order),
        targets=dig([r["key"] for r in result.values()]),
        data=sha(data / "plan.json"),
    )
    check(
        meta["targets"] == SPEC["target_digest"]
        and meta["order"] == SPEC["order_digest"],
        "expert fingerprint",
    )
    return plan, result, meta


class Data:
    def __init__(self, items, arm, *, synthetic=False):
        self.lock, self.rows, self.meta = items
        self.synthetic = synthetic
        self.validated_real = not synthetic
        self.arm = arm
        self.spec = dict(arm=arm, **SPEC["arms"][arm])
        keep = "adamw_betas batch clip_norm epochs eps initial logits_chunk lora lr microbatch optimizer order order_seed precision schedule seed steps stream_seeds warmup weight_decay".split()
        self.cfg = {k: self.lock["config"][k] for k in keep}
        self.cfg.update(objective=SPEC["objective"], target=SPEC["target"], **self.spec)
        self.pin = dig([pin(), self.cfg, self.meta])

    def batch(self, n):
        check(
            1 <= n <= 92
            and self.pin == dig([pin(), self.cfg, self.meta])
            and self.spec == dict(arm=self.arm, **SPEC["arms"][self.arm]),
            "policy",
        )
        return [
            dict(self.rows[q], rank=i, arm=self.arm)
            for i, q in enumerate(self.lock["batches"][n - 1])
        ]


def token_losses(logits, y, theta, tau):
    # Eq. 11. Softmax(-tau*z) = normalize(p**-tau), stable even for very small p.
    z = logits if logits.dtype == torch.float64 else logits.float()
    if theta == 0:
        return F.cross_entropy(z, y, reduction="none")
    logp = F.log_softmax(z, dim=-1)
    ce = -logp.gather(-1, y[:, None]).squeeze(-1)
    adversary = F.softmax(-tau * z, dim=-1)
    return (1 - theta) * ce - theta * (adversary * logp).sum(-1)


def backward(net, row, spec, chunk, denom):
    check(
        row["arm"] == spec["arm"]
        and spec == dict(arm=row["arm"], **SPEC["arms"][row["arm"]])
        and row["key"] == dig([row["qid"], row["x"], row["y"]])
        and 0 < len(row["y"]) == row["N"] < denom,
        "invalid expert",
    )
    h = hidden(net, row["x"], row["y"])
    target = torch.tensor(row["y"], device=h.device)
    # Only the frozen output head is chunked. Both paths through z remain live.
    leaf = h.detach().requires_grad_()
    total = 0.0
    for j in range(0, len(target), chunk):
        z = net.get_output_embeddings()(leaf[j : j + chunk])
        loss = (
            token_losses(z, target[j : j + chunk], spec["theta"], spec["tau"]).sum()
            / denom
        )
        check(bool(torch.isfinite(loss)), "nonfinite objective")
        loss.backward()
        total += float(loss.detach())
        del z, loss
    h.backward(leaf.grad)
    return dict(loss=total, valid=len(target))

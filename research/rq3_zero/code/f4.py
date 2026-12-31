"""Decision-Aware Selective Distillation. All bindings are local to one invocation."""

from types import FunctionType
import math
import torch
from tools import check
import objective as op

VERSION = "zero_f4_v1"
RULE = dict(
    g_max=-2.0,
    qa_min=0.5,
    pa_max=0.2,
    py_gt_pa=True,
    L_min=0.0,
    L_lt=2.5,
    n=[1, 7],
    different=True,
    temperature=1,
    full_vocab=True,
)
STAGES = (
    "negative",
    "nonempty",
    "different",
    "teacher_high",
    "student_low",
    "prefers_y",
    "easy_suffix",
)


def bind(fn, **inject):
    """Keep the sealed code object, defaults and closure. No global or module writes."""
    check(inject.keys() <= fn.__globals__.keys(), "unexpected parent dependency")
    f = FunctionType(
        fn.__code__,
        fn.__globals__ | inject,
        fn.__name__,
        fn.__defaults__,
        fn.__closure__,
    )
    f.__kwdefaults__ = fn.__kwdefaults__
    return f


@torch.no_grad()
def choose(valid, g, n, a, y, qa, pa, py, L, w3):
    # log probabilities stay in the precision of the corresponding full-vocabulary rows.
    check(
        valid.dtype == torch.bool
        and valid.ndim == 1
        and all(
            v.shape == valid.shape and v.device == valid.device
            for v in (g, n, a, y, qa, pa, py, L, w3)
        ),
        "field alignment",
    )
    check(
        g.dtype == qa.dtype == pa.dtype == py.dtype
        and g.dtype in (torch.float32, torch.float64)
        and n.dtype == a.dtype == y.dtype == torch.long
        and L.dtype == torch.float64,
        "field precision",
    )
    check(
        bool(
            (
                torch.isfinite(g[valid])
                & (n[valid] >= 0)
                & (n[valid] <= 7)
                & (w3[valid] >= 0)
                & (w3[valid] <= 1)
            ).all()
        ),
        "bad gate or weight",
    )
    check(
        bool((w3[valid & (n == 0)] == 1).all())
        and not bool((valid & (g.abs() < 2) & (n > 0)).any()),
        "illegal empty or untriggered probe",
    )
    scored = valid & (n > 0)
    check(
        bool((torch.isfinite(L[scored]) & (L[scored] >= 0)).all()),
        "missing or negative scored NLL",
    )
    negative = valid & (g <= RULE["g_max"])
    active = negative & (n > 0)
    ids = active.nonzero().flatten()
    flags = {"negative": negative, "nonempty": active}
    if ids.numel():
        check(
            all(bool(torch.isfinite(v[ids]).all()) for v in (qa, pa, py, L))
            and bool((L[ids] >= 0).all()),
            "invalid negative nonempty",
        )
        tests = [
            a[ids] != y[ids],
            qa[ids] >= qa.new_tensor(math.log(RULE["qa_min"])),
            pa[ids] <= pa.new_tensor(math.log(RULE["pa_max"])),
            py[ids] > pa[ids],
            (L[ids] >= 0) & (L[ids] < RULE["L_lt"]),
        ]
    else:
        tests = [active[ids]] * 5
    for k, v in zip(STAGES[2:], tests, strict=True):
        flags[k] = torch.zeros_like(active)
        flags[k][ids] = v
    B = active.clone()
    for k in STAGES[2:]:
        B &= flags[k]
    return B, torch.where(B, torch.ones_like(w3), w3), flags


class Probe:
    """One response, ephemeral scalar measurements only. Never accept a saved probe."""

    def __init__(self, row, chunk, *, decoder=op.decode):
        self.decoder = decoder
        check(
            row["arm"] == "F4"
            and len(row["mask"]) == len(row["y"])
            and row["N"] == sum(row["mask"]) > 0
            and chunk > 0,
            "wrong arm/mask",
        )
        check(
            not set(row).intersection(
                (
                    "cache",
                    "cached_weights",
                    "cached_logits",
                    "gaps",
                    "weights",
                    "w3",
                    "w4",
                    "w3_shadow",
                    "nll",
                    "probe_cache",
                    "signals",
                    "prefix_offset",
                    "B",
                )
            ),
            "cached or shifted input",
        )
        self.row = row
        self.blocks = [
            [i for i in range(j, min(j + chunk, len(row["y"]))) if row["mask"][i]]
            for j in range(0, len(row["y"]), chunk)
        ]
        self.blocks = [b for b in self.blocks if b]
        self.i = 0
        self.pending = None
        self.signals = {}
        self.scores = {}
        self.steps = {}
        self.suffixes = {}

    def full(self, z, ids):
        # Same FP32 order as objective.full. Share each normalizer between y and a.
        ts = self.blocks[self.i]
        check(ids.tolist() == [self.row["y"][t] for t in ts], "shifted original tokens")
        z = op.finite(z.float())
        normal = z.logsumexp(1)
        logy = op.finite(z.gather(1, ids[:, None]).flatten() - normal)
        if self.pending is None:
            a = z.argmax(1)
            self.pending = (
                a,
                logy,
                op.finite(z.gather(1, a[:, None]).flatten() - normal),
            )
        else:
            a, qy, qa = self.pending
            pa = op.finite(z.gather(1, a[:, None]).flatten() - normal)
            gap = qy - logy
            obs = torch.stack((qy, logy, qa, pa, gap), 1).tolist()
            for t, k, v in zip(ts, a.tolist(), obs, strict=True):
                self.signals[t] = (k, *v)
            self.pending = None
            self.i += 1
        return logy

    def decode(self, net, u, y, jobs, stats):
        self.decoder(net, u, y, jobs, stats)
        for t, anchor, beta, z in jobs:
            check(
                t not in self.steps and len(z) <= 7 and not op.EOS.intersection(z),
                "invalid decoded job",
            )
            self.steps[t] = (anchor, beta, len(z))
            self.suffixes[t] = tuple(z)

    def score(self, net, x, y, jobs, w, stats):
        # Capture the original double mean before strength. Never recover L from w.
        means = []

        def record(L, b):
            means.append((L, b))
            return op.strength(L, b)

        bind(op.score, strength=record)(net, x, y, jobs, w, stats)
        for (t, a, b, z), (L, beta) in zip(jobs, means, strict=True):
            check(
                t not in self.scores
                and self.steps[t] == (a, b, len(z))
                and b == beta
                and 1 <= len(z) <= 7,
                "score mismatch",
            )
            self.scores[t] = L

    @torch.no_grad()
    def prepare(self, net, row, chunk, batch_size):
        check(row is self.row, "foreign response")
        parent = bind(
            op.prepare.__wrapped__, full=self.full, score=self.score, decode=self.decode
        )
        teach, w3, stats = parent(net, dict(row, arm="F3"), chunk, batch_size)
        check(
            self.i == len(self.blocks)
            and self.pending is None
            and len(self.signals) == row["N"],
            "probe alignment",
        )
        self.w3 = w3
        self.w4 = w3.clone()
        self.meta = {}
        stats["shadow_effective"] = stats["effective"]
        for ts in self.blocks:
            fields = list(zip(*(self.signals[t] for t in ts)))
            a, qy, py, qa, pa, g = [
                torch.tensor(v, dtype=torch.long if j == 0 else torch.float32)
                for j, v in enumerate(fields)
            ]
            y = torch.tensor([row["y"][t] for t in ts])
            ns = []
            ls = []
            for t in ts:
                k, _, _, _, _, gap = self.signals[t]
                gate = op.gate(gap, row["y"][t], k)
                if gate and gate[0] not in op.EOS:
                    check(
                        t in self.steps and self.steps[t][:2] == gate, "missing decode"
                    )
                else:
                    check(t not in self.steps, "spurious decode")
                n = self.steps.get(t, (None, None, 0))[2]
                check((n > 0) == (t in self.scores), "missing score")
                ns.append(n)
                ls.append(self.scores.get(t, float("nan")))
            n = torch.tensor(ns)
            L = torch.tensor(ls, dtype=torch.float64)
            shadow = w3[ts].cpu()
            B, new, flags = choose(
                torch.ones_like(g, dtype=torch.bool), g, n, a, y, qa, pa, py, L, shadow
            )
            self.w4[ts] = new.to(w3.device)
            cohort = torch.ones_like(B)
            for k in STAGES:
                cohort &= flags[k]
                stats["stage_" + k] += int(cohort.sum())
            check(
                torch.equal(cohort, B) and bool((new >= shadow).all()),
                "candidate accounting",
            )
            stats["B"] += int(B.sum())
            stats["restored_sum"] += float((new.double() - shadow.double()).sum())
            for j, t in enumerate(ts):
                if abs(self.signals[t][-1]) >= 2:
                    self.meta[t] = (
                        ns[j],
                        self.scores.get(t),
                        bool(B[j]),
                        {k: bool(flags[k][j]) for k in STAGES},
                    )
        check(
            len(self.meta) == stats["positive"] + stats["negative"]
            and sum(x[2] for x in self.steps.values()) == stats["scored"]
            and stats["stop_token"] == sum(x[2] < 7 for x in self.steps.values()),
            "incomplete probe",
        )
        stats["B_base"] = stats["B"] / (16 * row["N"])
        stats["restored_base"] = stats["restored_sum"] / (16 * row["N"])
        stats["shadow_weight_sum"] = stats["weight_sum"]
        stats["weight_sum"] = float(self.w4.double().sum()) - (len(row["y"]) - row["N"])
        stats["effective"] = stats["weight_sum"] / (16 * row["N"])
        for key in tuple(stats):
            if key.startswith("weight_bin_"):
                stats["shadow_" + key] = stats.pop(key)
        for value, valid in zip(self.w4.tolist(), row["mask"], strict=True):
            if valid:
                stats["weight_bin_" + str(min(10, int(value * 10)))] += 1
        self.stats = stats
        self.j = 0
        return teach, self.w4, stats


def ratios(stats):
    def div(x, y):
        return stats[x] / stats[y] if stats[y] else None

    return dict(
        B_base_fraction=(
            stats["B_base"] / (stats["valid_responses"] / 16)
            if stats["valid_responses"]
            else None
        ),
        saturated_term_fraction=(
            stats["saturated_terms"] / (128 * stats["valid"])
            if stats["valid"]
            else None
        ),
        B_saturated_fraction=div("B_sat_a", "B"),
    )
